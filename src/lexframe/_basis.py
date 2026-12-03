"""Native label bases, composition and projection in the fixed output geometry."""
from __future__ import annotations

from collections.abc import Mapping

import torch

from . import _state as S
from ._model import _tensor_key, label_id


class HeadGeometry:
    """Centered head A and its Cholesky factor R, with R.T R=A.T A."""

    def __init__(self, a, *, chunk_size=4096, mean=None, scale=1.):
        if chunk_size < 1:
            raise ValueError('chunk_size must be positive')
        if a.ndim != 2 or not a.is_floating_point():
            raise ValueError('head must be a finite floating-point matrix')
        self._head = a.detach()
        self._mean = None if mean is None else mean.detach().double()
        self._scale = float(scale)
        self.chunk_size = int(chunk_size)
        self.vocabulary, self.hidden = a.shape
        gram = torch.zeros(self.hidden, self.hidden, device=a.device, dtype=torch.float64)
        for start in range(0, self.vocabulary, self.chunk_size):
            block = self.rows(slice(start, start + self.chunk_size))
            gram += block.T @ block
        if not bool(torch.isfinite(gram).all()):
            raise ValueError('finite head geometry required')
        self.r = torch.linalg.cholesky(gram).T

    @property
    def a(self):
        return self._head if self._mean is None else self.rows(slice(None))

    def rows(self, labels):
        value = self._head[labels].double()
        return value if self._mean is None else self._scale * (value - self._mean)

    def read(self, value, labels=None):
        """A value, optionally only requested rows; value may have batch axes."""
        value = value.double()
        if value.shape[-1] != self.hidden:
            raise ValueError('head input has wrong final dimension')
        if labels is not None:
            return value @ self.rows(labels).T
        reading = torch.cat([value @ block.double().T for block in self._head.split(self.chunk_size)], dim=-1)
        if self._mean is not None:
            reading = self._scale * (reading - (value @ self._mean)[..., None])
        return reading

    def transpose(self, logits):
        """A.T logits, without casting all of A to a second dense copy."""
        logits = logits.double()
        if logits.shape[-1] != self.vocabulary:
            raise ValueError('logits have wrong vocabulary dimension')
        out = torch.zeros(*logits.shape[:-1], self.hidden, device=logits.device, dtype=torch.float64)
        for start in range(0, self.vocabulary, self.chunk_size):
            block = self._head[start:start+self.chunk_size].double()
            out += logits[..., start:start+self.chunk_size] @ block
        if self._mean is not None:
            out = self._scale * (out - logits.sum(dim=-1, keepdim=True) * self._mean)
        return out


def _head_geometry(frame):
    """Cache a head snapshot and its factorization until parameters change."""
    model = frame._m
    weight = model.lm_head.weight
    scale = float(model.output_scale)
    key = (_tensor_key(weight), scale)
    cached = getattr(frame, '_head_cache', None)
    if cached is not None and cached[0] == key:
        return cached[1]
    mean = frame._head_mean()
    if weight.dtype in (torch.bfloat16, torch.float16):
        geometry = HeadGeometry(weight.detach().clone(), mean=mean, scale=scale)
    else:
        a = torch.empty(weight.shape, device=weight.device, dtype=torch.float32)
        for start in range(0, len(weight), 4096):
            a[start:start + 4096] = scale * (weight[start:start + 4096].float() - mean)
        geometry = HeadGeometry(a)
    frame._head_cache = (key, geometry)
    return geometry


def norm_reference_chol(head_chol, norm_gain):
    """Cholesky factor of Gamma (A.T A) Gamma, without another vocabulary pass."""
    gain = norm_gain.detach().double()
    if gain.shape != (head_chol.shape[0],) or not bool(torch.isfinite(gain).all()):
        raise ValueError('one finite normalization gain per native coordinate is required')
    if bool((gain == 0).any()):
        raise ValueError('a zero norm gain destroys the full-rank endpoint contract')
    # Column signs preserve L L.T and make the diagonal positive.
    return gain[:, None] * head_chol.double() * gain.sign()[None, :]


class NativeValueGeometry:
    """Value algebra shared by direct VJP and explicit-transport evaluation."""

    def __init__(self, x, c, metric_chol):
        self.x = x.detach().double()
        c = c.detach().double()
        self.c = c - c.mean()
        self.chol = metric_chol
        d = self.x.numel()
        if self.x.ndim != 1 or self.c.ndim != 1 or self.chol.shape != (d, d):
            raise ValueError('incompatible native frame dimensions')
        if any(not bool(torch.isfinite(t).all()) for t in (self.x, self.c)):
            raise ValueError('finite frame inputs required')
        hx = self.chol @ (self.chol.T @ self.x)
        self.n = self.x @ hx
        self.C = self.c @ self.c
        if not bool(self.n > 0) or not bool(self.C > 0):
            raise ValueError('nonzero state and reading are required')
        self.scale = self.n / self.C
        if any(not bool(torch.isfinite(t)) for t in (self.n, self.C, self.scale)) or not bool(self.scale > 0):
            raise ValueError('state and reading norms must give a finite positive scale')
        self.radius = self.n.sqrt()
        self.reading_norm = self.C.sqrt()
        self.u = self.x / self.radius
        self.hu = hx / self.radius
        self.v = self.c / self.reading_norm

    def _synthesize(self, radial, projected_pullback):
        """Evaluate rho*x + (n/C) Q H^-1 projected_pullback."""
        jr = projected_pullback.double()
        shape = jr.shape
        g = torch.cholesky_solve(jr.reshape(-1, shape[-1]).T, self.chol).T.reshape(shape)
        tangent = g - (jr @ self.u)[..., None] * self.u
        return radial[..., None] * self.x + self.scale * tangent


def _write_basis(out, geometry, head, transport, labels=None):
    """Fill basis rows in vocabulary blocks with one hidden-size solve."""
    g = geometry
    transport = transport.detach().double()
    f = g.scale * (torch.cholesky_solve(transport.T, g.chol)
        - torch.outer(g.u, transport @ g.u))
    head_direction = head.transpose(g.v)
    radial = g.x / g.reading_norm
    for start in range(0, len(out), head.chunk_size):
        stop = min(start + head.chunk_size, len(out))
        rows = slice(start, stop) if labels is None else labels[start:stop]
        direction = g.v[rows]
        # independent head rows for the in-place projection
        projected_head = head.rows(rows).clone()
        projected_head.addcmul_(direction[:, None], head_direction, value=-1)
        block = projected_head @ f.T
        block.addcmul_(direction[:, None], radial)
        out[start:stop].copy_(block)
    return out


def native_metric_chol(frame, head):
    """Factor the fixed output metric using the final normalization gain."""
    norm = frame._m.final_norm
    name = type(norm).__name__
    if isinstance(norm, torch.nn.Identity):
        return head.r.T
    if isinstance(norm, torch.nn.LayerNorm):
        if tuple(norm.normalized_shape) != (head.hidden,):
            raise ValueError('final LayerNorm must normalize the hidden dimension only')
    elif "RMSNorm" not in name or getattr(norm, "bias", None) is not None:
        raise NotImplementedError('native value basis supports RMSNorm, torch.nn.LayerNorm or Identity')
    if norm.weight is None:
        return head.r.T
    gain = norm.weight.float()
    # implicit unit offset in zero-centered RMSNorm gains
    if name in ("GemmaRMSNorm", "Gemma2RMSNorm", "Gemma3RMSNorm",
                "Qwen3_5RMSNorm", "Qwen3_5MoeRMSNorm", "Qwen3NextRMSNorm"):
        gain = 1 + gain
    return norm_reference_chol(head.r.T, gain)


@torch.no_grad()
def _head_and_metric(frame):
    try:
        head = _head_geometry(frame)
    except torch.linalg.LinAlgError as error:
        raise ValueError('fixed output geometry requires a full-column-rank centred head') from error
    return head, native_metric_chol(frame, head)


def _prepare(state):
    f = state._frame
    f._ready(calibrated=min(state._layers) < f.num_layers)
    head, chol = _head_and_metric(f)
    # reading batch shared with the logits path
    readings = S.expected(f, state._xs, state._layers, state._positions)
    return head, chol, readings


def _labels(state, labels):
    if labels is None:
        return None
    ids = [label_id(state._frame._m, value) for value in labels]
    return ids


def bases(state, labels):
    """One native value basis, with k projected VJPs or d transport directions."""
    f = state._frame
    head, metric_chol, readings = _prepare(state)
    ids = _labels(state, labels)
    count = head.vocabulary if ids is None else len(ids)
    out = torch.empty(len(state._layers), len(state._positions), count, head.hidden,
                      device=head.r.device, dtype=torch.float32)
    selected = ids is not None and count < head.hidden
    prefix = S.Prefix(f._m, state._xs)
    for li, layer in enumerate(state._layers):
        for pi, pos in enumerate(state._positions):
            geometry = NativeValueGeometry(state._xs[layer][0, pos].detach().float(),
                                           readings[li, pi], metric_chol)
            if not count:
                continue
            if selected:
                radial = geometry.c[ids] / geometry.C
                cotangents = head.rows(ids) - radial[:, None] * head.transpose(geometry.c)
                pulled = S._pull(f, state._xs, layer, [pos], cotangents[:, None],
                                 state._moves, prefix=prefix)
                out[li, pi] = geometry._synthesize(radial, pulled[:, 0])
            else:
                transport = S.jacobians(f, state._xs, layer, [pos], state._moves, prefix=prefix)
                _write_basis(out[li, pi], geometry, head, transport[0], ids)
    return state._shape(out)


def _anchor(state):
    if len(state._layers) != 1 or len(state._positions) != 1:
        raise ValueError('compose/project require exactly one layer and one position')
    head, chol, c = _prepare(state)
    x = state._xs[state._layers[0]][0, state._positions[0]].detach().float()
    return head, NativeValueGeometry(x, c[0, 0], chol)


def _tensor(value, reference, width, name):
    value = torch.as_tensor(value, device=reference.device, dtype=torch.float64)
    if value.ndim < 1 or value.shape[-1] != width:
        raise ValueError(f'{name} must have final dimension {width}')
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f'finite {name} required')
    return value


def compose(state, coefficients):
    """Sa, aggregating coefficients before a single VJP per combination."""
    head, g = _anchor(state)
    if isinstance(coefficients, Mapping):
        ids = _labels(state, list(coefficients))
        weights = [torch.as_tensor(v, device=g.x.device, dtype=torch.float64) for v in coefficients.values()]
        if any(v.ndim != 0 for v in weights):
            raise ValueError('sparse coefficients must be finite scalar weights')
        a = torch.stack(weights) if weights else g.x.new_empty(0)
        if not bool(torch.isfinite(a).all()):
            raise ValueError('sparse coefficients must be finite scalar weights')
        radial = (a @ g.c[ids]) / g.C
        rows = g.x.new_zeros(head.hidden)
        for start in range(0, len(ids), head.chunk_size):
            stop = start + head.chunk_size
            rows = rows + a[start:stop] @ head.rows(ids[start:stop])
        rows = rows - radial * head.transpose(g.c)
    else:
        a = _tensor(coefficients, g.x, head.vocabulary, 'coefficients')
        radial = (a @ g.c) / g.C
        rows = head.transpose(a - radial[..., None] * g.c)
    if not rows.numel():
        return rows.float()
    pulled = S._pull(state._frame, state._xs, state._layers[0], state._positions,
                     rows.reshape(-1, head.hidden)[:, None], state._moves)
    return g._synthesize(radial, pulled[:, 0].reshape(rows.shape)).float()


def _fixed_jvp(state, directions):
    layer = state._layers[0]
    x = state._xs[layer][:, state._positions].detach()
    if layer == state._frame.num_layers:
        x = x.float()
    suffix = S._columns(state._frame, state._xs, layer, state._positions, state._moves)
    create_graph = torch.is_grad_enabled() and directions.requires_grad
    rows = directions.reshape(-1, *x.shape).to(x.dtype)
    if len(rows) == 1:
        _, tangent = torch.autograd.functional.jvp(suffix, x, rows[0], create_graph=create_graph)
        return tangent.reshape(directions.shape).double()
    with torch.enable_grad():
        x.requires_grad_(True)
        y = suffix(x)
        cotangent = torch.zeros_like(y, requires_grad=True)
        pulled, = torch.autograd.grad(y, x, cotangent, create_graph=True)
        # one backward graph for all projection directions
        tangents = [torch.autograd.grad(pulled, cotangent, h, retain_graph=True, create_graph=create_graph)[0][0, 0]
                    for h in rows]
    return torch.stack(tangents).reshape(directions.shape).double()


def project(state, hidden, labels=None):
    """Lh in this state's fixed frame, using J Qh without constructing J."""
    head, g = _anchor(state)
    ids = _labels(state, labels)
    h = _tensor(hidden, g.x, head.hidden, 'hidden vectors')
    radial = h @ g.hu
    qh = h - radial[..., None] * g.u
    c = g.c if ids is None else g.c[ids]
    if not h.numel() or (ids is not None and not ids):
        return (h.sum(-1, keepdim=True) * c).float()
    radial_reading = (radial / g.radius)[..., None] * c
    if ids is not None and len(ids) < qh.numel() // head.hidden:
        rows = head.rows(ids) - g.v[ids, None] * head.transpose(g.v)
        pulled = S._pull(state._frame, state._xs, state._layers[0], state._positions,
                         rows[:, None], state._moves)[:, 0]
        return (radial_reading + qh @ pulled.double().T).float()
    t = _fixed_jvp(state, qh)
    response = head.read(t, ids)
    along_c = t @ head.transpose(g.v)
    direction = g.v if ids is None else g.v[ids]
    return (radial_reading + response - along_c[..., None] * direction).float()


def _covector_parts(x, covectors, chol):
    """Log-radius and unit-sphere covectors in whitened hidden coordinates."""
    radial = (covectors * x.unsqueeze(-2)).sum(-1)
    y = x @ chol
    radius = torch.linalg.vector_norm(y, dim=-1, keepdim=True)
    unit = y / radius
    whitened = torch.linalg.solve_triangular(chol, covectors.mT, upper=False).mT
    angle = radius.unsqueeze(-1) * whitened - radial.unsqueeze(-1) * unit.unsqueeze(-2)
    return radial, angle, radius, unit


def _gradient_anchor(state):
    if len(state._layers) != 1 or len(state._positions) != 1:
        raise ValueError('gradient coordinates require exactly one layer and one position')
    state._frame._ready(calibrated=False)
    head, chol = _head_and_metric(state._frame)
    x = state._xs[state._layers[0]][0, state._positions[0]].detach().double()
    if not bool(torch.isfinite(x).all() and (x != 0).any()):
        raise ValueError('gradient coordinates require a nonzero state')
    return head, chol, x


def gradient_responses(state, covectors, labels=None):
    """Read a covector by its log-radius response and native lexical angular responses."""
    head, chol, x = _gradient_anchor(state)
    ids = _labels(state, labels)
    g = _tensor(covectors, x, head.hidden, 'covectors')
    radial, angle, radius, _ = _covector_parts(x, g.reshape(-1, head.hidden), chol)
    shape = g.shape[:-1]
    if not g.numel() or (ids is not None and not ids):
        angular = g.new_empty((*shape, head.vocabulary if ids is None else len(ids)))
    else:
        directions = radius * torch.linalg.solve_triangular(chol.T, angle.T, upper=True).T
        angular = head.read(_fixed_jvp(state, directions), ids).reshape(*shape, -1)
    return radial.reshape(shape), angular


def _angular_transport(state, head, chol, radius, unit):
    """The native angular operator in the output head's orthonormal coordinates."""
    layer = state._layers[0]
    transport = S.jacobians(state._frame, state._xs, layer, state._positions, state._moves)[0]
    reduced = torch.linalg.solve_triangular(chol, (head.r @ transport.double()).T, upper=False).T
    return radius * (reduced - (reduced @ unit)[:, None] * unit)


def _angular_isometry(state, head, chol, radius, unit):
    reduced = _angular_transport(state, head, chol, radius, unit)
    left, singular, right = torch.linalg.svd(reduced, full_matrices=False)
    keep = singular > singular[0] * (head.hidden * torch.finfo(torch.float32).eps)
    return left[:, keep] @ right[keep]


def gradient_coordinates(state, covectors):
    """Decompose covectors into log-radius and isometric lexical coordinates."""
    head, chol, x = _gradient_anchor(state)
    g = _tensor(covectors, x, head.hidden, 'covectors')
    radial, angular, radius, unit = _covector_parts(x, g.reshape(-1, head.hidden), chol)
    rotation = _angular_isometry(state, head, chol, radius, unit)
    coefficients = torch.linalg.solve_triangular(head.r, (angular @ rotation.T).T, upper=True).T
    coordinates = head.read(coefficients).reshape(*g.shape[:-1], head.vocabulary)
    return radial.reshape(g.shape[:-1]), coordinates


def gradient_from_coordinates(state, radial, angular):
    """Synthesize a covector with the adjoint of the native angular isometry."""
    head, chol, x = _gradient_anchor(state)
    a = _tensor(angular, x, head.vocabulary, 'angular coordinates')
    d = torch.as_tensor(radial, device=x.device, dtype=x.dtype)
    if d.shape != a.shape[:-1] or not bool(torch.isfinite(d).all()):
        raise ValueError('one finite radial coordinate is required per angular vector')
    y = x @ chol
    radius = torch.linalg.vector_norm(y)
    unit = y / radius
    rotation = _angular_isometry(state, head, chol, radius, unit)
    lexical = torch.linalg.solve_triangular(head.r.T, head.transpose(a).reshape(-1, head.hidden).T, upper=False)
    tangent = (lexical.T @ rotation).reshape(*a.shape[:-1], head.hidden)
    return ((tangent + d[..., None] * unit) @ chol.T) / radius
