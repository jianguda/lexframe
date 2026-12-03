"""Remove block, sublayer or source-position writes with full context."""

from __future__ import annotations

import torch

from ._model import _index, _second, block, eager, innorm, own_attention
from ._transport import _attention, attend, causal, mask


@torch.no_grad()
def sources(m, j, u, t, a):
    """Split an attention write by source; return contributions and mean attention weights, or None."""
    at = own_attention(m, j)
    o = getattr(at, "o_proj", None)
    if not isinstance(o, torch.nn.Linear):
        return None
    n, dev, dt = t + 1, u.device, u.dtype
    h = u[None, :n]
    pe = m.position_embeddings(j, n)
    got = {}
    hook = o.register_forward_pre_hook(lambda _m, inp: got.__setitem__("ctx", inp[0]))
    try:
        with eager(m):
            r = _attention(m, j, h, pe, causal(m, j, n, dev, dt))
            weights = r[1] if isinstance(r, tuple) and len(r) > 1 else None
            # Self-attention exposes each source value to the hook.
            _attention(m, j, h, pe, mask(n, False, None, dev, dt))
    finally:
        hook.remove()
    if weights is None or "ctx" not in got:
        return None
    alpha = weights[0, :, t, :n].float()
    ctx = got["ctx"][0].float()
    heads = alpha.shape[0]
    if ctx.shape[-1] % heads:
        return None
    values = ctx.view(n, heads, -1)
    C = (alpha.T[:, :, None] * values).reshape(n, -1) @ o.weight.float().T
    w = alpha.mean(0)
    if o.bias is not None:
        C = C + w[:, None] * o.bias.float()
    if float((C.sum(0) - a).norm() / a.norm().clamp_min(1e-30)) > 0.05:
        return None
    return C, w


@torch.no_grad()
def _parts(m, h, k):
    """Return the attention input, attention write and intermediate residual of block k."""
    u = innorm(m, k)(h)
    a = attend(m, k, u, u)
    layer = m.layers[k]
    second = _second(layer)
    if second is None or getattr(layer, "use_parallel_residual", False):
        return u[0], a[0].float(), h + a
    mid = []
    hook = second.register_forward_pre_hook(lambda _m, inp: mid.append(inp[0]))
    try:
        block(m, k, h[0], lambda q, s: a[0, s : s + q.shape[0]].to(q.dtype))
    finally:
        hook.remove()
    return u[0], a[0].float(), torch.cat(mid, 1) if len(mid) > 1 else mid[0]


@torch.no_grad()
def ablate(m, xs, P, layer, part, source):
    """Remove a block, sublayer or source-position write and propagate the result."""
    L = m.n_layers
    if not 0 <= layer < L:
        raise ValueError(f"layer must lie in 1..{L}")
    if part not in ("all", "attention", "mlp"):
        raise ValueError("part is 'all', 'attention' or 'mlp'")
    if source is not None and part != "all":
        raise ValueError("a source is removed from the layer's attention: give part='all' (the default) with source")
    if source is not None:
        if m.recurrent(layer):
            raise ValueError("source-position ablation requires additive attention contributions; use block or mixer ablation")
        source = _index(source)
        for t in P:
            if not -t - 1 <= source <= t:
                raise ValueError(f"source must lie in {-t - 1}..{t}")
    h = xs[layer + 1].clone()
    if source is None and part == "all":
        h[0, P] = xs[layer][0, P]
        return h
    u, a, mid = _parts(m, xs[layer], layer)
    if source is None:
        written = mid - xs[layer] if part == "attention" else xs[layer + 1] - mid
        h[0, P] = (h[0, P].float() - written[0, P].float()).to(h.dtype)
        return h
    for t in P:
        s = source + t + 1 if source < 0 else source
        split = sources(m, layer, u, t, a[t])
        if split is None:
            raise ValueError("the attention of this model cannot be split by source position")
        # Rerun the block so normalization and MLP respond to the ablation.
        at = (a[t] - split[0][s])[None]
        h[0, t] = block(m, layer, xs[layer][0, t][None], lambda q, s_: at.to(q.dtype))[0]
    return h
