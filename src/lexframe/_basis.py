"""Native label bases, composition and projection in the fixed output geometry."""
from __future__ import annotations

from collections.abc import Mapping

import torch

from . import _state as S
from ._model import _tensor_key, label_id


class HeadGeometry:
    """Centered head A and its Cholesky factor R, with R.T R=A.T A."""

    def __init__(self, a, *, chunk_size=4096):
        if chunk_size < 1:
            raise ValueError('chunk_size must be positive')
        if a.ndim != 2 or not a.is_floating_point():
            raise ValueError('head must be a finite floating-point matrix')
        self.a = a.detach()
        self.chunk_size = int(chunk_size)
        self.vocabulary, self.hidden = a.shape
        gram = torch.zeros(self.hidden, self.hidden, device=a.device, dtype=torch.float64)
        for block in self.a.split(self.chunk_size):
            bd = block.double()
            gram += bd.T @ bd
        if not bool(torch.isfinite(gram).all()):
            raise ValueError('finite head geometry required')
        self.r = torch.linalg.cholesky(gram).T

    def read(self, value, labels=None):
        """A value, optionally only requested rows; value may have batch axes."""
        value = value.double()
        if value.shape[-1] != self.hidden:
            raise ValueError('head input has wrong final dimension')
        if labels is not None:
            return value @ self.a[labels].double().T
        return torch.cat([value @ block.double().T for block in self.a.split(self.chunk_size)], dim=-1)

    def transpose(self, logits):
        """A.T logits, without casting all of A to a second dense copy."""
        logits = logits.double()
        if logits.shape[-1] != self.vocabulary:
            raise ValueError('logits have wrong vocabulary dimension')
        out = torch.zeros(*logits.shape[:-1], self.hidden, device=logits.device, dtype=torch.float64)
        for start in range(0, self.vocabulary, self.chunk_size):
            block = self.a[start:start+self.chunk_size].double()
            out += logits[..., start:start+self.chunk_size] @ block
        return out


def _head_geometry(frame):
    """Cache the centred/scaled float32 head and its factorization until parameters change."""
    model = frame._m
    weight = model.lm_head.weight
    scale = float(model.output_scale)
    key = (_tensor_key(weight), scale)
    cached = getattr(frame, '_head_cache', None)
    if cached is not None and cached[0] == key:
        return cached[1]
    mean = frame._head_mean()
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
        self.mx = self.chol @ (self.chol.T @ self.x)
        self.n = self.x @ self.mx
        self.C = self.c @ self.c
        if not bool(self.n > 0) or not bool(self.C > 0):
            raise ValueError('nonzero state and reading are required')
        self.scale = self.n / self.C
        if any(not bool(torch.isfinite(t)) for t in (self.n, self.C, self.scale)) or not bool(self.scale > 0):
            raise ValueError('state and reading norms must give a finite positive scale')

    def _synthesize(self, radial, projected_pullback):
        """Evaluate rho*x + (n/C) Q H^-1 projected_pullback."""
        jr = projected_pullback.double()
        shape = jr.shape
        g = torch.cholesky_solve(jr.reshape(-1, shape[-1]).T, self.chol).T.reshape(shape)
        tangent = g - ((jr @ self.x) / self.n)[..., None] * self.x
        return radial[..., None] * self.x + self.scale * tangent


def _write_basis(out, geometry, head, transport, labels=None):
    """Fill basis rows in vocabulary blocks with one hidden-size solve."""
    g = geometry
    transport = transport.detach().double()
    f = g.scale * (torch.cholesky_solve(transport.T, g.chol)
        - torch.outer(g.x, transport @ g.x) / g.n)
    radius = g.C.sqrt()
    head_direction = head.transpose(g.c) / radius
    radial = g.x / radius
    for start in range(0, len(out), head.chunk_size):
        stop = min(start + head.chunk_size, len(out))
        rows = slice(start, stop) if labels is None else labels[start:stop]
        direction = g.c[rows] / radius
        # Explicit copy: the supplied head may already be float64.
        projected_head = head.a[rows].to(dtype=torch.float64, copy=True)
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
    # Add Gemma's unit gain in float32 to avoid bfloat16 rounding.
    if name in ("GemmaRMSNorm", "Gemma2RMSNorm", "Gemma3RMSNorm"):
        gain = 1 + gain
    return norm_reference_chol(head.r.T, gain)


def _prepare(state):
    f = state._frame
    f._ready(calibrated=min(state._layers) < f.num_layers)
    with torch.no_grad():
        try:
            head = _head_geometry(f)
        except torch.linalg.LinAlgError as error:
            raise ValueError('fixed output geometry requires a full-column-rank centred head') from error
        chol = native_metric_chol(f, head)
        # Match the calibrated reading batch.
        readings = S.expected(f, state._xs, state._layers, state._positions, None)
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
                      device=head.a.device, dtype=torch.float32)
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
                cotangents = head.a[ids].double() - radial[:, None] * head.transpose(geometry.c)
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


def _tensor(value, geometry, width, name):
    value = torch.as_tensor(value, device=geometry.x.device, dtype=torch.float64)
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
            rows = rows + a[start:stop] @ head.a[ids[start:stop]].double()
        rows = rows - radial * head.transpose(g.c)
    else:
        a = _tensor(coefficients, g, head.vocabulary, 'coefficients')
        radial = (a @ g.c) / g.C
        rows = head.transpose(a - radial[..., None] * g.c)
    if not rows.numel():
        return rows.float()
    pulled = S._pull(state._frame, state._xs, state._layers[0], state._positions,
                     rows.reshape(-1, head.hidden)[:, None], state._moves)
    return g._synthesize(radial, pulled[:, 0].reshape(rows.shape)).float()


def project(state, hidden, labels=None):
    """Lh in this state's fixed frame, using J Qh without constructing J."""
    head, g = _anchor(state)
    ids = _labels(state, labels)
    h = _tensor(hidden, g, head.hidden, 'hidden vectors')
    beta = (h @ g.mx) / g.n
    qh = h - beta[..., None] * g.x
    c = g.c if ids is None else g.c[ids]
    if not h.numel() or (ids is not None and not ids):
        return (h.sum(-1, keepdim=True) * c).float()
    layer = state._layers[0]
    x = state._xs[layer][:, state._positions].detach()
    if layer == state._frame.num_layers:
        x = x.float()
    suffix = S._columns(state._frame, state._xs, layer, state._positions, state._moves)
    # Differentiate the actual suffix at the fixed anchor.
    create_graph = torch.is_grad_enabled() and qh.requires_grad
    tangents = [torch.autograd.functional.jvp(suffix, x, v.reshape_as(x).to(x.dtype),
                                             create_graph=create_graph)[1][0, 0]
                for v in qh.reshape(-1, head.hidden)]
    t = torch.stack(tangents).reshape(h.shape).double()
    response = head.read(t, ids)
    along_c = t @ head.transpose(g.c) / g.C
    return (beta[..., None] * c + response - along_c[..., None] * c).float()
