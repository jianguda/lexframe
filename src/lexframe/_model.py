"""The model as Hugging Face loads it, with the entry points that a frame needs."""

from __future__ import annotations

import contextlib
import copy
import inspect
import operator
import numpy as np
from dataclasses import dataclass, field
from typing import Any, Callable

import torch


ATTENTION_MIXERS = ("self_attn", "attn", "attention")
RECURRENT_MIXERS = ("linear_attn", "mixer", "mamba")


def eigh(S: torch.Tensor):
    """torch.linalg.eigh of a symmetric matrix, on the CPU where the device has none (Apple MPS)."""
    if S.device.type != "mps":
        return torch.linalg.eigh(S)
    lam, U = torch.linalg.eigh(S.cpu())
    return lam.to(S.device), U.to(S.device)


@dataclass
class Model:
    hf: Any
    tokenizer: Any
    backbone: Any
    layers: Any
    final_norm: Any
    lm_head: Any
    output_scale: float
    mixers: tuple[str, ...]
    positions: tuple[str | None, ...]
    block_positions: tuple[bool, ...]
    cache_names: tuple[str | None, ...]
    pe: dict = field(default_factory=dict)  # captured position embeddings per sequence shape and precision
    out: dict = field(default_factory=dict)  # the final norm in float32 (see final()); cleared when the head or the norm change

    def __repr__(self) -> str:
        return (
            f"Model({type(self.hf).__name__}, layers={self.n_layers}, hidden={self.hidden_dim}, device={self.device})"
        )

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    @property
    def hidden_dim(self) -> int:
        cfg = getattr(self.hf.config, "text_config", None) or self.hf.config
        return int(cfg.hidden_size)

    @property
    def device(self) -> torch.device:
        return next(self.hf.parameters()).device

    def ids(self, text_or_ids) -> torch.Tensor:
        if isinstance(text_or_ids, torch.Tensor):
            ids = text_or_ids
        else:
            if self.tokenizer is None:
                raise ValueError("this model has no tokenizer: pass token ids")
            texts = [text_or_ids] if isinstance(text_or_ids, str) else list(text_or_ids)
            enc = [self.tokenizer.encode(t, add_special_tokens=False) for t in texts]
            if len({len(e) for e in enc}) != 1:
                raise ValueError("texts of different token lengths: pass them one at a time")
            ids = torch.tensor(enc, dtype=torch.long)
        ids = ids.long()
        return (ids[None] if ids.dim() == 1 else ids).to(self.device)

    def position_embeddings(self, k: int, n: int, twice: bool = False):
        """Return the position embeddings or indices consumed by the layer."""
        kind = self.positions[k]
        if kind is None:
            return None
        embedding = self.hf.get_input_embeddings().weight
        key = (n, twice, embedding.device, embedding.dtype)
        if kind == "position_ids":
            pos = torch.arange(n, device=embedding.device)
            return (torch.cat([pos, pos]) if twice else pos)[None]
        if key not in self.pe:
            pos = torch.arange(n, device=embedding.device)
            pos = torch.cat([pos, pos]) if twice else pos
            self.pe[key] = _capture_position_embeddings(self, pos)
        return self.pe[key].get(k)

    def recurrent(self, k: int) -> bool:
        return self.mixers[k] in RECURRENT_MIXERS


def _tree(fn, x):
    """Apply fn to every tensor of a (nested) tuple or list."""
    if isinstance(x, torch.Tensor):
        return fn(x)
    if isinstance(x, (tuple, list)):
        return type(x)(_tree(fn, v) for v in x)
    return x


class _Captured(Exception):
    pass


@torch.no_grad()
def _capture_position_embeddings(m: Model, pos: torch.Tensor) -> dict:
    """Capture position embeddings from the model forward pass."""
    got, hooks = {}, []
    for k, layer in enumerate(m.layers):

        def pre(_m, args, kwargs, k=k):
            pe = kwargs.get("position_embeddings")
            if pe is not None:
                got[k] = _tree(lambda p: p[:1].detach(), pe)
            if k == len(m.layers) - 1:
                raise _Captured

        hooks.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
    held = []
    for k, (layer, name) in enumerate(zip(m.layers, m.mixers)):
        mixer = getattr(layer, name)
        own = own_attention(m, k)
        held.append((layer, name, mixer, own, vars(own).get("forward")))
        setattr(layer, name, own)
        own.forward = _no_recurrence if m.recurrent(k) else _no_attention
    ids = torch.zeros(1, pos.numel(), dtype=torch.long, device=m.device)
    try:
        m.backbone(input_ids=ids, position_ids=pos[None], use_cache=False, return_dict=True)
    except _Captured:
        pass
    finally:
        for h in hooks:
            h.remove()
        for layer, name, mixer, own, previous in held:
            if previous is None:
                del own.forward
            else:
                own.forward = previous
            setattr(layer, name, mixer)
    return got


def _no_attention(hidden_states=None, *args, **kwargs):
    return torch.zeros_like(hidden_states), None


def _no_recurrence(hidden_states=None, *args, **kwargs):
    return torch.zeros_like(hidden_states)


def wrap(hf, tokenizer=None) -> Model:
    cfg = getattr(hf.config, "text_config", None) or hf.config
    if getattr(cfg, "final_logit_softcapping", None) is not None:
        raise NotImplementedError(
            "final logit softcapping is not supported: LexFrame requires a linear output head"
        )
    head = hf.get_output_embeddings()
    if getattr(hf.config, "is_encoder_decoder", False) or getattr(getattr(head, "weight", None), "ndim", None) != 2:
        raise NotImplementedError(f"{type(hf).__name__} needs a causal text decoder with a linear vocabulary head")
    decoder = getattr(hf, "get_decoder", None)
    for body in (decoder() if callable(decoder) else None, getattr(hf, "base_model", None), getattr(hf, "model", None)):
        body = getattr(body, "language_model", body)
        layers = getattr(body, "layers", getattr(body, "h", None))
        norm = next((getattr(body, n) for n in ("norm", "ln_f", "norm_f", "final_layer_norm", "final_layernorm")
                     if isinstance(getattr(body, n, None), torch.nn.Module)), None)
        if layers is None or len(layers) == 0 or norm is None:
            continue
        mixers = tuple(
            next((name for name in ATTENTION_MIXERS + RECURRENT_MIXERS
                  if isinstance(getattr(layer, name, None), torch.nn.Module)), None)
            for layer in layers
        )
        if all(mixers):
            break
    else:
        raise NotImplementedError(f"{type(hf).__name__} needs a residual block stack with exposed token mixers and final normalization")
    mixer_args = [inspect.signature(getattr(layer, name).forward).parameters for layer, name in zip(layers, mixers)]
    block_args = [inspect.signature(layer.forward).parameters for layer in layers]
    hf.eval()
    for p in hf.parameters():
        p.requires_grad_(False)
    scale = getattr(cfg, "logits_scaling", None) or 1.0
    return Model(
        hf,
        tokenizer,
        body,
        layers,
        norm,
        head,
        1.0 / float(scale),
        mixers,
        tuple(next((name for name in ("position_embeddings", "position_ids") if name in args), None)
              for args in mixer_args),
        tuple("position_embeddings" in args and args["position_embeddings"].default is inspect.Parameter.empty
              for args in block_args),
        tuple(next((name for name in ("past_key_values", "past_key_value", "layer_past", "cache") if name in args), None)
              for args in mixer_args),
    )


@contextlib.contextmanager
def eager(m: Model):
    """Use plain attention and MoE implementations for additive masks and forward AD."""
    cfgs = [c for c in (m.hf.config, getattr(m.hf.config, "text_config", None)) if c is not None]
    keys = [k for k in ("_attn_implementation", "_experts_implementation") if all(hasattr(c, k) for c in cfgs)]
    old = [[getattr(c, k) for k in keys] for c in cfgs]
    try:
        for c in cfgs:
            for k in keys:
                if getattr(c, k) is not None:
                    setattr(c, k, "eager")
        yield
    finally:
        for c, o in zip(cfgs, old):
            for k, v in zip(keys, o):
                setattr(c, k, v)


def _second(layer):
    for nm in ("pre_feedforward_layernorm", "post_attention_layernorm", "ln_2"):
        if nm == "post_attention_layernorm" and hasattr(layer, "post_feedforward_layernorm"):
            return layer.mlp
        if hasattr(layer, nm):
            return getattr(layer, nm)
    return None if hasattr(layer, "ln_1") else getattr(layer, "mlp", None)


@torch.no_grad()
def forward(
    m: Model, ids: torch.Tensor, on_attention: Callable | None = None, mid: bool = False
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    xs, md, fin, hooks = [], [], [], []
    for k, layer in enumerate(m.layers):

        def pre(_m, args, kwargs, k=k):
            xs.append(args[0] if args else kwargs["hidden_states"])

        hooks.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
        if mid:
            second = _second(layer)
            if second is not None:
                hooks.append(second.register_forward_pre_hook(lambda _m, inp: md.append(inp[0])))
        if on_attention is not None:

            def post(_m, args, kwargs, out, k=k):
                on_attention(
                    k, kwargs.get("hidden_states", args[0] if args else None), out[0] if isinstance(out, tuple) else out
                )

            hooks.append(own_attention(m, k).register_forward_hook(post, with_kwargs=True))
    hooks.append(m.layers[-1].register_forward_hook(lambda _m, _i, o: fin.append(o[0] if isinstance(o, tuple) else o)))
    try:
        m.backbone(input_ids=ids, use_cache=False, return_dict=True)
    finally:
        for h in hooks:
            h.remove()
    return fin[0], xs, md


class _Stub(torch.nn.Module):
    def __init__(self, fn, own, recurrent):
        super().__init__()
        self.fn = fn
        self.own = [own]
        self.recurrent = recurrent
        self.start = 0

    def forward(self, hidden_states=None, *args, **kwargs):
        write = self.fn(hidden_states[0], self.start)[None]
        return write if self.recurrent else (write, None)


def own_attention(m: Model, k: int):
    at = getattr(m.layers[k], m.mixers[k])
    return at.own[0] if isinstance(at, _Stub) else at


def innorm(m: Model, k: int):
    layer = m.layers[k]
    if m.mixers[k] == "mixer" and hasattr(layer, "norm"):
        return lambda x: layer.norm(x.to(dtype=layer.norm.weight.dtype))
    return getattr(layer, "input_layernorm", None) or getattr(layer, "ln_1", None) or (lambda x: x)


BLOCK_ROWS = 8192  # rows of one pass of block(): bounds the memory of the layer's intermediate activations


def block(m: Model, k: int, x: torch.Tensor, read: Callable) -> torch.Tensor:
    layer = m.layers[k]
    name = m.mixers[k]
    own = getattr(layer, name)
    out = []
    stub = _Stub(read, own, m.recurrent(k))
    setattr(layer, name, stub)
    kwargs = {"position_embeddings": None} if m.block_positions[k] else {}
    try:
        with eager(m):
            for s in range(0, x.shape[0], BLOCK_ROWS):
                stub.start = s
                y = layer(x[None, s : s + BLOCK_ROWS], **kwargs)
                out.append((y[0] if isinstance(y, tuple) else y)[0])
    finally:
        setattr(layer, name, own)
    return out[0] if len(out) == 1 else torch.cat(out)


HEAD_ROWS = 1 << 14  # rows of the output head cast to float32 at once


def _norm_key(norm):
    return id(norm), getattr(norm, "eps", None), getattr(norm, "variance_epsilon", None)


def final(m: Model, h: torch.Tensor) -> torch.Tensor:
    """The final norm's output, in float32: the body runs in the model's precision, its readout in float32."""
    norm = m.final_norm
    if any(p.dtype != torch.float32 for p in getattr(norm, "parameters", lambda: [])()):
        if not cacheable(norm):
            return copy.deepcopy(norm).float()(h.float()).float()
        key = (_norm_key(norm), tuple(_tensor_key(t) for t in (*norm.parameters(), *norm.buffers())))
        if m.out.get("norm_key") != key:
            # later gradient queries may reuse this copy
            with torch.inference_mode(False):
                m.out["norm"] = copy.deepcopy(norm).float()
            m.out["norm_key"] = key
        norm = m.out["norm"]
    return norm(h.float()).float()


class _FrozenHeadRows(torch.autograd.Function):
    """Cast frozen head rows only for the active matrix multiply."""

    generate_vmap_rule = True

    @staticmethod
    def forward(hidden, weight):
        return hidden @ weight.float().T

    @staticmethod
    def setup_context(ctx, inputs, output):
        hidden, weight = inputs
        ctx.save_for_backward(weight)
        ctx.save_for_forward(hidden, weight)

    @staticmethod
    def backward(ctx, cotangent):
        (weight,) = ctx.saved_tensors
        return cotangent @ weight.float(), None

    @staticmethod
    def jvp(ctx, hidden_tangent, weight_tangent):
        hidden, weight = ctx.saved_tensors
        if hidden_tangent is None:
            return hidden @ weight_tangent.float().T
        result = hidden_tangent @ weight.float().T
        if weight_tangent is not None:
            result = result + hidden @ weight_tangent.float().T
        return result


def head(m: Model, nu: torch.Tensor) -> torch.Tensor:
    """Read float32 logits from normalized states, casting the head in blocks."""
    W, b = m.lm_head.weight, getattr(m.lm_head, "bias", None)
    nu = nu.float()
    if W.dtype == torch.float32:
        z = torch.nn.functional.linear(nu, W, b)
    else:
        chunks = W.split(HEAD_ROWS)
        if nu.requires_grad and not W.requires_grad and not torch.is_autocast_enabled(nu.device.type):
            rows = [_FrozenHeadRows.apply(nu, chunk) for chunk in chunks]
        else:
            rows = [nu @ chunk.float().T for chunk in chunks]
        z = torch.cat(rows, -1)
        if b is not None:
            z = z + b.float()
    return z if m.output_scale == 1.0 else z * m.output_scale


def times_head(m: Model, a: torch.Tensor) -> torch.Tensor:
    """a [..., vocabulary] times the head's rows, a^T W [..., hidden], in float32 in row blocks."""
    W = m.lm_head.weight
    return sum(a[..., i : i + HEAD_ROWS].float() @ W[i : i + HEAD_ROWS].float() for i in range(0, W.shape[0], HEAD_ROWS))


def logits(m: Model, h: torch.Tensor) -> torch.Tensor:
    return head(m, final(m, h))


def logprobs(m: Model, h: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(logits(m, h), -1)


def kl(lp: torch.Tensor, lq: torch.Tensor) -> torch.Tensor:
    """Compute KL(p || q) from log-probabilities accurately for small divergences."""
    p = lp.exp()
    d = torch.where(p > 0, lq - lp, torch.zeros_like(lp))
    naive = -(p * d).sum(-1)
    dc = d - (p * d).sum(-1, keepdim=True)
    fixed = -(p * (dc - torch.log1p((p * torch.expm1(dc)).sum(-1, keepdim=True)))).sum(-1)
    return torch.where(torch.isfinite(fixed), fixed, naive)


def cacheable(module):
    """Only reuse native evaluations of unmodified modules in inference."""
    hooks = torch.nn.modules.module
    if hooks._global_forward_pre_hooks or hooks._global_forward_hooks or hooks._global_backward_hooks or hooks._global_backward_pre_hooks:
        return False
    return not (any(m.training or m._forward_pre_hooks or m._forward_hooks or m._backward_pre_hooks
                    or m._backward_hooks or "forward" in vars(m) for m in module.modules())
                or any(p.requires_grad or torch.is_inference(p) for p in module.parameters()))


def _tensor_key(value):
    """Identity and normal PyTorch mutation version, without reading tensor data."""
    if value is None:
        return None
    version = None if torch.is_inference(value) else value._version
    return (id(value), value.data_ptr(), version, value.shape, value.stride(), value.dtype, value.device)



def _index(value):
    """An integer index, without float truncation or boolean coercion."""
    if isinstance(value, (bool, np.bool_)) or (isinstance(value, torch.Tensor) and value.dtype == torch.bool):
        raise TypeError('an integer index is required, not a boolean')
    return operator.index(value)


def label_id(m: Model, label: int | str) -> int:
    """Resolve an integer ID or a single-token string, including decoded token fragments."""
    if not isinstance(label, str):
        value = _index(label)
        if not 0 <= value < m.lm_head.weight.shape[0]:
            raise ValueError('label ID is outside the vocabulary')
        return value
    tok = m.tokenizer
    if tok is None:
        raise ValueError(f"a label given as the string {label!r} needs the tokenizer")
    ids = tok.encode(label, add_special_tokens=False)
    if len(ids) == 1:
        return label_id(m, ids[0])
    decoded = getattr(m, "_decoded", None)
    if decoded is None:  # the text of every vocabulary entry, the first id for each
        decoded = {}
        for i in range(m.lm_head.weight.shape[0]):
            decoded.setdefault(tok.decode([i]), i)
        m._decoded = decoded
    if label in decoded:
        return decoded[label]
    pieces = [tok.decode([i]) for i in ids]
    raise ValueError(f"{label!r} is {len(ids)} tokens, {pieces}; give a single token or its id")
