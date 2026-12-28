"""Carry hidden states through actual or calibrated context."""

from __future__ import annotations

import math

import torch
from transformers import DynamicCache

from ._model import Model, _Captured, _tree, block, cacheable, eager, innorm, logits, own_attention


def _window(m, k):
    at = own_attention(m, k)
    if hasattr(at, "sliding_window"):
        return at.sliding_window
    cfg = getattr(m.hf.config, "text_config", None) or m.hf.config
    types = getattr(cfg, "layer_types", None)
    if types is not None:
        return cfg.sliding_window if types[k] == "sliding_attention" else None
    return getattr(cfg, "sliding_window", None) if getattr(cfg, "use_sliding_window", True) else None


def _additive(ok, dt):
    return torch.zeros(ok.shape, dtype=dt, device=ok.device).masked_fill(~ok, torch.finfo(dt).min)[None, None]


def mask(n, ref, w, dev, dt):
    """Mask queries to their causal reference prefix and own key, respecting the attention window."""
    q = torch.arange(n, device=dev)
    if ref:
        s = torch.arange(n, device=dev)
        see = s[None] < q[:, None]
        if w:
            see &= q[:, None] - s[None] < w
        top = torch.cat([s[None] <= q[:, None], torch.zeros(n, n, dtype=torch.bool, device=dev)], 1)
        bot = torch.cat([see, torch.eye(n, dtype=torch.bool, device=dev)], 1)
        ok = torch.cat([top, bot])
    else:
        ok = torch.eye(n, dtype=torch.bool, device=dev)
    return _additive(ok, dt)


def causal(m, k, n, dev, dt):
    """Layer k's own causal mask (with its sliding window, if any) over n positions."""
    q = torch.arange(n, device=dev)
    ok = q[None] <= q[:, None]
    w = _window(m, k)
    if w:
        ok &= q[:, None] - q[None] < w
    return _additive(ok, dt)


SUB = 32  # queries per pass of attend()
PREFIX_FLOATS = 1 << 25  # floats of the copied prefix keys and values of one pass of attend_prefix()


def _attention(m, k, h, pe, am, cache=None):
    kwargs = {m.positions[k]: pe} if m.positions[k] else {}
    if cache is not None:
        kwargs[m.cache_names[k]] = cache
    return own_attention(m, k)(hidden_states=h, attention_mask=am, **kwargs)


def _recurrent(m, k, h):
    mixer = own_attention(m, k)
    return torch.cat([mixer(hidden_states=rows) for rows in h.split(SUB)])


def attend(m, k, uq, R=None):
    """Attend to the reference prefix and own key, or only the own key when R=None."""
    A, n, d = uq.shape
    if m.recurrent(k):
        if R is None:
            return _recurrent(m, k, uq.reshape(-1, 1, d)).reshape_as(uq)
        if R is uq:
            return _recurrent(m, k, uq)
        return _replay_prefix(m, k, uq, R)
    pe = m.position_embeddings(k, n, twice=R is not None)
    am = mask(n, R is not None, _window(m, k), uq.device, uq.dtype)
    out = []
    with eager(m):
        for a in range(0, A, SUB):
            h = uq[a : a + SUB] if R is None else torch.cat([R[a : a + SUB].to(uq.dtype), uq[a : a + SUB]], 1)
            o = _attention(m, k, h, pe, am)[0]
            out.append(o[:, -n:])
    return torch.cat(out)


def _project_key_values(attention, normalized, positions):
    implementation = type(attention)
    family = (implementation.__module__, implementation.__name__)
    if family == ("transformers.models.qwen3_5.modeling_qwen3_5", "Qwen3_5Attention") and cacheable(attention):
        class PrefixCache(DynamicCache):
            def update(self, keys, values, *args, **kwargs):
                self.pair = super().update(keys, values, *args, **kwargs)
                raise _Captured

        cache = PrefixCache()
        try:
            attention(hidden_states=normalized, position_embeddings=positions, attention_mask=None, past_key_values=cache)
        except _Captured:
            return cache.pair
        return None
    native = {
        ("transformers.models.llama.modeling_llama", "LlamaAttention"),
        ("transformers.models.qwen3.modeling_qwen3", "Qwen3Attention"),
        ("transformers.models.smollm3.modeling_smollm3", "SmolLM3Attention"),
    }
    if family not in native or not cacheable(attention):
        return None
    shape = (*normalized.shape[:-1], -1, attention.head_dim)
    key = attention.k_proj(normalized).view(shape)
    value = attention.v_proj(normalized).view(shape).transpose(1, 2)
    key_norm = getattr(attention, "k_norm", None)
    key = (key if key_norm is None else key_norm(key)).transpose(1, 2)
    if getattr(attention, "use_rope", True):
        cos, sin = positions
        left, right = key.chunk(2, dim=-1)
        key = key * cos[:, None] + torch.cat((-right, left), dim=-1) * sin[:, None]
    return key, value


class Prefix:
    """Keep fixed prefix context for each layer."""

    def __init__(self, m: Model, xs):
        self.m, self.xs, self.kv, self.inputs = m, xs, {}, {}

    def large_replay(self, layer, positions):
        length = max(positions) + 1 if positions is not None else self.xs[layer].shape[1]
        blocks = sum(self.m.recurrent(k) for k in range(layer, self.m.n_layers))
        return length * self.m.hidden_dim * blocks > PREFIX_FLOATS

    @torch.no_grad()
    def normalized(self, k: int):
        if k not in self.inputs:
            self.inputs[k] = innorm(self.m, k)(self.xs[k])
        return self.inputs[k]

    def __call__(self, k: int):
        if k not in self.kv:
            m, R = self.m, innorm(self.m, k)(self.xs[k])
            at = own_attention(m, k)
            n = R.shape[1]
            with torch.no_grad(), eager(m):
                positions = m.position_embeddings(k, n)
                pair = _project_key_values(at, R, positions)
                if pair is None:
                    c = DynamicCache()
                    _attention(m, k, R, positions, causal(m, k, n, R.device, R.dtype), c)
                    layer = c.layers[at.layer_idx]
                    pair = layer.keys, layer.values
            self.kv[k] = tuple(t.detach() for t in pair)
        return self.kv[k]


def _replay_prefix(m, k, uq, reference, P=None, *, checkpoint=False):
    """Read each perturbed position in its original causal context."""
    A, n, d = uq.shape
    B, T, _ = reference.shape
    pt = torch.arange(T, device=uq.device) if P is None else torch.as_tensor(P, device=uq.device)
    recurrent = m.recurrent(k)
    if recurrent and P is not None:
        T = max(P) + 1
    sub = min(SUB, max(1, PREFIX_FLOATS // (T * d)))
    pe = None if recurrent else m.position_embeddings(k, T)
    am = None if recurrent else causal(m, k, T, uq.device, uq.dtype)
    flat = uq.reshape(-1, d)
    out = []
    with eager(m):
        for a in range(0, A * n, sub):
            j = torch.arange(a, min(A * n, a + sub), device=uq.device)
            p = pt[j % n]
            h = reference[(j // n) % B, :T].to(uq.dtype)
            h = h.scatter(1, p[:, None, None].expand(-1, 1, d), flat[j, None])
            if checkpoint and h.requires_grad and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint as recompute
                def replay(value):
                    with eager(m):
                        return _recurrent(m, k, value)
                y = recompute(replay, h, use_reentrant=False)
            else:
                y = _recurrent(m, k, h) if recurrent else _attention(m, k, h, pe, am)[0]
            out.append(y[torch.arange(len(j), device=uq.device), p])
    return torch.cat(out).view(A, n, d)


def attend_prefix(m, k, uq, pre: Prefix, P=None):
    """Read selected positions with fixed prefix context."""
    at = own_attention(m, k)
    if m.recurrent(k) or m.cache_names[k] is None or getattr(at, "layer_idx", None) is None:
        bounded = uq.requires_grad and m.recurrent(k) and pre.large_replay(0, P) and cacheable(at)
        return _replay_prefix(m, k, uq, pre.normalized(k), P, checkpoint=bounded)
    A, n, _ = uq.shape
    K, V = pre(k)
    B, T = K.shape[0], pre.xs[k].shape[1]
    Pt = torch.arange(T, device=uq.device) if P is None else torch.as_tensor(P, device=uq.device)
    axis = -1 if m.positions[k] == "position_ids" else -2
    pe = _tree(lambda t: t.index_select(axis, Pt), m.position_embeddings(k, T))
    s = torch.arange(T, device=uq.device)
    see = s[None] < Pt[:, None]
    w = _window(m, k)
    if w:
        see &= Pt[:, None] - s[None] < w
    am = _additive(torch.cat([see, torch.eye(n, dtype=torch.bool, device=uq.device)], 1), uq.dtype)
    sub = max(1, PREFIX_FLOATS // (2 * K[0].numel() + 2 * V[0].numel()))
    out = []
    with eager(m):
        for a in range(0, A, sub):
            b = min(A, a + sub) - a
            if B == 1:
                Kc, Vc = K.expand(b, *K.shape[1:]), V.expand(b, *V.shape[1:])
            else:
                rows = torch.arange(a, a + b, device=uq.device) % B
                Kc, Vc = K[rows], V[rows]
            c = DynamicCache()
            c.update(Kc.to(uq.dtype), Vc.to(uq.dtype), at.layer_idx)
            out.append(_attention(m, k, uq[a : a + b], pe, am, c)[0])
    return torch.cat(out)


def step(m, k, h, pre: Prefix | None = None, P=None):
    """Apply one block with fixed prefix context, or joint context when pre=None."""
    b, n, d = h.shape
    q = innorm(m, k)(h)
    a = (attend(m, k, q, q) if pre is None else attend_prefix(m, k, q, pre, P)).reshape(-1, d)
    return block(m, k, h.reshape(-1, d), lambda u, s: a[s : s + u.shape[0]].to(u.dtype)).view(b, n, d)


def native(m, xs, LS, X=None, joint=False, pre=None):
    """Carry selected layer states to the output with fixed prefix or joint context."""
    L = int(m.n_layers)
    B, Tn, d = xs[0].shape
    pre = None if joint else (Prefix(m, xs) if pre is None else pre)
    rd = xs[0].new_empty(0, B, Tn, d)
    for k in range(LS[0], L):
        if k in LS:
            x0 = xs[k] if X is None else X[LS.index(k)]
            rd = torch.cat([rd, x0[None].to(xs[k].dtype)])
        n = rd.shape[0]
        rd = step(m, k, rd.flatten(0, 1), pre).view(n, B, Tn, d)
    return rd


def run(m, xs, LS, X=None, joint=False, chunk=8):
    """Batch native transport over layers."""
    L = m.n_layers
    inner = [l for l in LS if l < L]
    pre = None if joint else Prefix(m, xs)
    out = []
    for c in range(0, len(inner), chunk):
        Xc = None if X is None else X[c : c + chunk]
        out.append(native(m, xs, inner[c : c + chunk], Xc, joint=joint, pre=pre))
    if L in LS:
        x = xs[L] if X is None else X[len(inner)]
        out.append(x[None])
    return torch.cat(out)


NB = 16  # position buckets: 0..7 one each, then doubling widths (8..15, 16..31, ...)
SOBOL = 21201  # the largest dimension of torch's Sobol engine; further coordinates are pseudo-random


def bucket(t: int) -> int:
    return t if t < 8 else min(8 + int(math.log2(t / 8)), NB - 1)


def buckets(t: torch.Tensor) -> torch.Tensor:
    t = t.long()
    edges = t.new_tensor([8 * (2 ** i) for i in range(1, NB - 8)])
    return torch.where(t < 8, t, 8 + torch.bucketize(t.contiguous(), edges, right=True))


SEED = 0  # of the integration points


def points(fac: torch.Tensor, M: int) -> torch.Tensor:
    """Generate normal integration points using scrambled Sobol, with random overflow coordinates."""
    L, d, _ = fac.shape
    lam = torch.stack([(fac[l].float() ** 2).sum(0) for l in range(L)]).reshape(-1).cpu()
    order = torch.argsort(lam, descending=True)
    D = min(SOBOL, lam.numel())
    u = torch.quasirandom.SobolEngine(D, scramble=True, seed=SEED).draw(M).clamp(1e-7, 1 - 1e-7)
    flat = torch.randn(M, lam.numel(), generator=torch.Generator().manual_seed(SEED))
    flat[:, order[:D]] = torch.special.ndtri(u)
    return flat.view(M, L, d)


def innovations(fac: torch.Tensor, xi: torch.Tensor, device) -> torch.Tensor:
    """The innovations [M, layer, hidden] at the points xi: eps_l = fac[l] xi_l, one layer at a time (fac may stay on the CPU)."""
    return torch.stack([xi[:, l].to(device) @ fac[l].to(device).float().T for l in range(fac.shape[0])], 1)


SLAB = 1 << 26  # floats of one slice of the softmax over the vocabulary


def expected_write(m, cal, l, bins, first, some, eps):
    """Return the calibrated attention write, or exact self-attention at position zero."""
    dev = m.device
    add = (cal.off[l].to(dev)[bins, None] + eps[:, l]).flatten(0, 1)
    rows = len(add)
    typ = cal.typical(l)

    def fn(u, s):
        a = typ(u, s).float()
        # each starting layer uses the same position and sample order
        if not some and s % rows == 0 and len(u) % rows == 0:
            return (a.view(-1, *add.shape) + add).view_as(a).to(u.dtype)
        r = torch.arange(s, s + u.shape[0], device=dev) % rows
        a = a + add[r]
        if some:
            own = first[r]
            if bool(own.any()):
                a = a.clone()
                a[own] = attend(m, l, u[own][:, None])[:, 0].float()
        return a.to(u.dtype)

    return fn


def _logmean(z, samples):
    """Log of the mean probability, consuming the score buffer during inference."""
    if samples == 1:
        return torch.log_softmax(z, -1)
    shape = (-1, samples, z.shape[-1])
    if (torch.is_grad_enabled() or torch.is_autocast_enabled(z.device.type)
            or torch.autograd.forward_ad.unpack_dual(z).tangent is not None):
        return torch.logsumexp(torch.log_softmax(z, -1).view(shape), 1) - math.log(samples)
    # reuse the scores for both normalization and the shifted exponential
    torch.log_softmax(z, -1, out=z)
    z = z.view(shape)
    peak = z.amax(1, keepdim=True)
    peak.masked_fill_(peak.isinf(), 0)
    return z.sub_(peak).exp_().sum(1).log_().add_(peak[:, 0]).sub_(math.log(samples))


def read_expected(m: Model, cal, X: dict, t: torch.Tensor, eps: torch.Tensor, tokens: torch.Tensor | None = None):
    """Return log mean probabilities, or selected vocabulary-centered readings."""
    L, dev = m.n_layers, m.device
    t = t.to(dev)
    first = t == 0
    some = bool(first.any())
    only_first = some and bool(first.all())
    M, N = (1 if only_first else eps.shape[0]), t.shape[0]
    ks = sorted(X)
    if not only_first:
        bins = buckets(t)
        first = first.repeat_interleave(M)
    H = None
    for l in range(ks[0], L):
        if l in X:
            h = X[l].repeat_interleave(M, 0)
            H = h if H is None else torch.cat([H, h])
        if only_first:
            H = block(m, l, H, lambda u, _: attend(m, l, u[:, None])[:, 0])
        else:
            H = block(m, l, H, expected_write(m, cal, l, bins, first, some, eps))
    # share each head projection across layers without splitting a state's paths
    width = m.lm_head.weight.shape[0]
    step = max(1, SLAB // (M * width)) * M
    parts = []
    for h in H.split(step):
        lr = _logmean(logits(m, h), M)
        parts.append(lr if tokens is None else lr[:, tokens] - lr.mean(-1, keepdim=True))
    readings = parts[0] if len(parts) == 1 else torch.cat(parts)
    return dict(zip(ks, readings.split(N), strict=True))


def geometric_logits(m: Model, cal, states, positions, eps, labels=None):
    """Centered logits for flat batches of states, with differentiable calibrated transport."""
    final_state = states.get(m.n_layers)
    inner = {layer: state for layer, state in states.items() if layer < m.n_layers}
    readings = read_expected(m, cal, inner, positions, eps, labels) if inner else {}
    if labels is None:
        readings = {layer: c - c.mean(-1, keepdim=True) for layer, c in readings.items()}
    if final_state is not None:
        z = logits(m, final_state)
        readings[m.n_layers] = (z if labels is None else z[:, labels]) - z.mean(-1, keepdim=True)
    return readings
