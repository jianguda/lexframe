"""Compute calibrated readings, true gradients and interventions."""

from __future__ import annotations

import warnings

import torch

from ._model import final, label_id, logprobs, times_head
from ._model import logits as logits_of
from ._transport import Prefix, geometric_logits, step


@torch.no_grad()
def expected(f, xs, LS, P, vs=None):
    """Return the geometric logits at the requested states."""
    m, L = f._m, f._m.n_layers
    if vs is not None and len(vs) == 0:
        return torch.empty(len(LS), len(P), 0, device=m.device, dtype=torch.float32)
    cal = f.calibration
    xi = f._points() if any(P) and any(l < L for l in LS) else None
    samples = f._settings["samples"]
    Pt = torch.as_tensor(P, device=m.device)
    inner = [l for l in LS if l < L]
    n = max(1, f._rows // max(1, samples * len(inner)))
    parts = {l: [] for l in LS}
    for rows in Pt.split(n):
        readings = geometric_logits(m, cal, {l: xs[l][0][rows] for l in LS}, rows, xi, vs)
        for layer, c in readings.items():
            parts[layer].append(c)
    return torch.stack([torch.cat(parts[layer]) for layer in sorted(parts)])


OUT_ROWS = 1 << 24  # floats of the cotangent rows of one batched backward pass to a layer


def _columns(f, xs, l, P, moves=None, *, prefix=None):
    """Fixed-prefix suffix including final normalization and existing moves."""
    m = f._m
    L = int(m.n_layers)
    pre = (Prefix(m, xs) if prefix is None else prefix) if l < L else None
    moves = moves or {}

    def to_output(h):
        for k in range(l, L):
            h = step(m, k, h, pre, P)
            if k + 1 in moves:  # a move is a fixed change: it shifts the column and passes its gradient unchanged
                h = h + moves[k + 1][:, P].to(h.device, h.dtype)
        return final(m, h)

    return to_output


def _pull(f, xs, l, P, rows, moves=None, *, prefix=None):
    """Pull cotangent rows back to [row, position, hidden]."""
    m = f._m
    to_output = _columns(f, xs, l, P, moves, prefix=prefix)
    X = xs[l][:, P].detach().clone()
    # Keep endpoint derivatives in float32.
    if l == m.n_layers:
        X = X.float()
    X.requires_grad_(True)
    differentiable_rows = torch.is_grad_enabled()
    with torch.enable_grad():
        nu = to_output(X)
        chunk = max(1, OUT_ROWS // (len(P) * rows.shape[-1]))
        out = torch.cat([torch.autograd.grad(nu, X, rows[a : a + chunk, None].to(device=nu.device, dtype=nu.dtype), retain_graph=True, create_graph=differentiable_rows and rows.requires_grad, is_grads_batched=True)[0][:, 0]
                         for a in range(0, rows.shape[0], chunk)])  # fmt: skip
    return out.float()


def gradients(f, xs, LS, P, vs, moves=None):
    """True centred-output-logit gradients with fixed context: [layer, position, label, hidden]."""
    m = f._m
    if not len(vs):
        return torch.empty(len(LS), len(P), 0, m.hidden_dim, device=m.device, dtype=torch.float32)
    W = m.lm_head.weight
    s = float(m.output_scale)

    rows = (s * (W[vs].float() - f._head_mean()))[:, None].expand(-1, len(P), -1)  # [label, position, out]
    prefix = Prefix(m, xs) if min(LS) < m.n_layers else None
    return torch.stack([_pull(f, xs, l, P, rows, moves, prefix=prefix).permute(1, 0, 2) for l in LS])


def jacobians(f, xs, l, P, moves=None, *, prefix=None):
    """Return fixed-context final-norm Jacobians [position, out, in]."""
    d = xs[0].shape[-1]
    rows = torch.eye(d, device=xs[l].device)[:, None].expand(-1, len(P), -1)
    return _pull(f, xs, l, P, rows, moves, prefix=prefix).permute(1, 0, 2)


@torch.no_grad()
def propagate(m, xs, deltas, moves=None):
    """Recompute the run after new deltas while retaining existing moves."""
    L = m.n_layers
    l0 = min(deltas)
    every = combine(moves, deltas)

    def add(h, l, d):
        return (h.float() + d[l].to(h.device).float()).to(h.dtype) if l in d else h

    out = list(xs[:l0])
    h = add(xs[l0], l0, deltas)  # xs[l0] holds the earlier moves at l0 already
    out.append(h)
    for k in range(l0, L):
        h = add(step(m, k, h), k + 1, every)
        out.append(h)
    return out


def combine(moves, deltas):
    """The moves of a run after new ones: the changes at each layer added up."""
    out = dict(moves or {})
    for l, d in deltas.items():
        d = d.float()
        out[l] = out[l] + d.to(out[l].device) if l in out else d
    return out


EPS = torch.finfo(torch.float32).eps  # the working precision: the smallest curvature, decrease and step it tells apart
TOLERANCE = 0.02  # the relative error of the labels' changes at which steering stops, and D's relative predicted decrease
ZETA = 0.8  # the normal step's share of the radius (Byrd-Omojokun)
VROWS = 1 << 14  # head rows per block of the Fisher metric
LOW, HIGH = 0.25, 0.75  # the ratios of actual to predicted decrease that shrink and widen the radius (Nocedal-Wright, alg. 4.1)


def steer(state, weights, tol):
    """Target output-logit changes at fixed Euclidean norm while minimizing other-label KL."""
    f = state._frame
    m = f._m
    if len(state._layers) != 1:
        raise ValueError("steer one layer at a time; steer the moved State again to move another layer")
    l = state._layers[0]
    labels = list(weights)
    vs = torch.tensor([label_id(m, t) for t in labels], device=m.device, dtype=torch.long)
    w = torch.tensor([float(weights[t]) for t in labels], dtype=torch.float32)
    if not bool(torch.isfinite(w).all()):
        raise ValueError('steer changes must be finite')
    if not bool(w.any()):
        return state._run(state._xs, state._moves)
    xs = state._xs
    X0 = xs[l][0].float()
    X = X0.clone()
    P = list(state._positions)
    err = torch.zeros(len(P))
    for i in sorted(range(len(P)), key=lambda i: P[i]):  # left to right: a position's move changes no earlier position's output,
        X[P[i]], err[i] = _steer_one(f, xs, state._moves, X, l, P[i], vs, w, tol)  # so each solves exactly given those before it
    if float(err.max()) > tol:
        warnings.warn(f"steer reached the change within the tolerance {tol} at {int((err <= tol).sum())} of {len(P)} positions; "
                      f"the largest relative error is {float(err.max()):.3g}: a change beyond the reach of a rotation stops short")
    new = {l: X[None] - xs[l].float()}
    return state._run(propagate(m, xs, new, state._moves), combine(state._moves, new))


def _fisher(f, z, others):
    """Fisher metric of the other-label distribution in final-norm coordinates."""
    m = f._m
    W = m.lm_head.weight
    V, s = W.shape[0], float(m.output_scale)
    q = torch.where(others, z, torch.full_like(z, -torch.inf)).softmax(-1)
    K = torch.zeros(W.shape[1], W.shape[1], device=z.device)
    a = torch.zeros(W.shape[1], device=z.device)
    for b in range(0, V, VROWS):
        Wb = W[b : b + VROWS].float()
        wb = q[b : b + VROWS]
        K += (Wb * wb[:, None]).T @ Wb
        a += wb @ Wb
    return s * s * (K - torch.outer(a, a))


def _tangential(lam, gv, Cv, radius):
    """Solve the constrained quadratic trust-region step in the Hessian eigenbasis."""
    if radius <= 0 or float(gv.norm()) == 0:
        return torch.zeros_like(gv)

    def step(mu):
        wt = 1 / (lam + mu)
        CW = Cv * wt
        # CPU SVD avoids gelsy's pivot-state bug in older PyTorch versions.
        kappa = torch.linalg.lstsq(CW @ Cv.T, -(CW @ gv)[:, None],
                                  driver="gelsd" if Cv.device.type == "cpu" else None).solution[:, 0]
        return -wt * (gv + Cv.T @ kappa)

    lo = EPS * lam.max().clamp_min(torch.finfo(lam.dtype).tiny)
    t = step(lo)
    if float(t.norm()) <= radius:
        return t
    a_, b_ = lo.log(), (gv.norm() / radius).clamp_min(lo).log()  # |t(mu)| <= |g| / mu
    for _ in range(int(torch.ceil(torch.log2((b_ - a_).abs().clamp_min(EPS) / EPS)).item())):
        mid = (a_ + b_) / 2
        if float(step(mid.exp()).norm()) > radius:
            a_ = mid
        else:
            b_ = mid
    return step(b_.exp())


def _steer_model(f, xs, layer, position, unit, moves, scores, others, prefix):
    """Build the quadratic model of the KL change for this steering step."""
    jacobian = jacobians(f, xs, layer, [position], moves, prefix=prefix)[0]
    tangent = jacobian - (jacobian @ unit)[:, None] * unit
    metric = tangent.T @ _fisher(f, scores, others) @ tangent
    values, vectors = torch.linalg.eigh((metric + metric.T) / 2)
    values = values.clamp_min(0)

    def solve(normal, gradient, constraints, radius):
        projected_normal = vectors.T @ normal
        projected_gradient = vectors.T @ gradient
        tangent = _tangential(values, projected_gradient + values * projected_normal, constraints @ vectors, radius)
        step = projected_normal + tangent
        predicted = float(-(projected_gradient @ step) - 0.5 * (values * step * step).sum())
        return vectors @ step, predicted

    return solve


def _steer_one(f, xs, moves, X, l, t, vs, w, tol):
    """Steer one state; return the moved state and relative target error."""
    m = f._m
    L = int(m.n_layers)
    s = float(m.output_scale)
    W = m.lm_head.weight
    X0 = xs[l][0].float()
    V = W.shape[0]
    others = torch.ones(V, dtype=torch.bool, device=W.device)
    others[vs] = False

    def run_with(Xl):  # the run with the states Xl of layer l, carried forward
        return xs if bool((Xl == X0).all()) else propagate(m, xs, {l: (Xl - X0)[None]}, moves)

    def logits(run_):  # the output logits at t
        with torch.no_grad():
            return logits_of(m, run_[L][0, t][None])[0]

    def dist(z):  # the others' log-distribution, 0 at the labels
        lq = torch.where(others, z, torch.full_like(z, -torch.inf)).log_softmax(-1)
        return torch.where(others, lq, torch.zeros_like(lq))

    z0 = logits(xs)
    lab0 = z0[vs] - z0.mean()
    lq0 = dist(z0)
    q0 = lq0.exp() * others
    wn = w.norm().clamp_min(1e-30)

    def state_of(z):  # D = KL(q0 || q), q - q0 (D's gradient in the others' logits), the change still to make, the relative error
        lq = dist(z)
        rem = (w.to(z.device) - ((z[vs] - z.mean()) - lab0)).cpu()
        return float((q0 * (lq0 - lq)).sum()), lq.exp() * others - q0, rem, float(rem.norm() / wn)

    x = X.clone()
    r = float(x[t].norm())
    run_ = run_with(x)
    z = logits(run_)
    D, e, rem, err = state_of(z)
    radius, solve, fresh = None, None, False
    prefix = None
    while True:
        # separate prefix caches for the original trace and replayed trials
        if l < L and (prefix is None or (prefix.xs is xs) != (run_ is xs)):
            prefix = Prefix(m, run_)
        u = x[t] / r
        if solve is None:
            solve = _steer_model(f, run_, l, t, u, moves, z, others, prefix)
            fresh = True
        # joint backward pass for target logits and untargeted KL
        lab_rows = s * (W[vs].float() - f._head_mean())  # the labels' centred logits
        d_row = s * times_head(m, e)  # sum over the others of (q - q0)_v times their logits' covectors
        rows = torch.cat([lab_rows, d_row[None]])[:, None]
        G = _pull(f, run_, l, [t], rows, moves, prefix=prefix)[:, 0]
        G = G - (G @ u)[:, None] * u
        k = len(vs)
        R, g = G[:k], G[k]
        rj = rem.to(G.device)
        n_ = R.T @ torch.linalg.lstsq(R @ R.T, rj[:, None],
                                     driver="gelsd" if R.device.type == "cpu" else None).solution[:, 0]  # the shortest rotation towards the change
        if radius is None:
            radius = min(float(n_.norm()), r)  # the scale of the problem: the shortest rotation's length
        if float(n_.norm()) > ZETA * radius:
            n_ = n_ * (ZETA * radius / float(n_.norm()))
        limit = max(radius * radius - float(n_ @ n_), 0.0) ** 0.5
        d, pred_D = solve(n_, g, torch.cat([u[None], R]), limit)
        pred_c = float(rj.norm() - (rj - R @ d).norm())
        if err <= tol and pred_D <= tol * D:
            break  # the change made, and the others as still as the model can tell
        if radius <= EPS * r:
            break  # the steps fell below the working precision
        y = x.clone()
        step_ = x[t] + d
        y[t] = r * step_ / step_.norm()
        run1 = run_with(y)
        z1 = logits(run1)
        D1, e1, rem1, err1 = state_of(z1)
        if err > tol:  # the change first: the step is judged by the change still to make
            ared, pred = float(rem.norm() - rem1.norm()), pred_c
        else:  # then the others: by D, the change kept within the tolerance
            ared, pred = (D - D1 if err1 <= tol else -float("inf")), pred_D
        ratio = ared / pred if pred > 0 else 0.0
        if ratio < LOW:
            if fresh:
                radius /= 4
            else:
                solve = None  # fresh linearization before shrinking the trial radius
        elif ratio > HIGH and float(d.norm()) >= radius * (1 - EPS**0.5):
            radius = min(2 * radius, r)
        if ared > 0 and pred > 0:  # taken
            x, run_, z, D, e, rem, err = y, run1, z1, D1, e1, rem1, err1
            fresh = False
    return x[t], err
