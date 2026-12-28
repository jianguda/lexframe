"""Model reference Frame, one-position Trace and single-layer State."""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
import warnings
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch

from . import _state as S
from . import _ablate as AB
from ._calibrate import Calibration, _Moments, _single_pass, calibrate, spread
from ._model import Model, _index, _norm_key, _tensor_key, cacheable, forward, kl, label_id, logprobs, wrap
from ._transport import innovations, points, read_expected, run

Text = str | torch.Tensor
Label = int | str
_UNSET = object()  # an argument of config() not given
CHECK_TEXT = "The quick brown fox jumps over the lazy dog."
CHECK_TOL = 0.05  # nats within which the frame must reproduce the model (a warning otherwise)
_DEFAULT = {"samples": 64, "size": 1024, "length": 256, "cache": "", "progress": True}  # cache "": default


def select(items: list, key) -> tuple[list, bool]:
    """Index a list like a NumPy axis: an int (which drops the axis), a slice, or a list of ints. Returns (items, dropped)."""
    if isinstance(key, (int, np.integer)) or (isinstance(key, torch.Tensor) and key.dim() == 0):
        return [items[_index(key)]], True
    if isinstance(key, slice):
        return items[slice(*(_index(v) if v is not None else None for v in (key.start, key.stop, key.step)))], False
    return [items[_index(i)] for i in key], False


class _States:
    """Internal batched states for the numerical kernels (layer and position axes)."""

    def __init__(self, frame, ids, xs, layers, positions, squeeze=(False, False), moves=None):
        self._frame, self._ids, self._xs = frame, ids, xs
        self._layers, self._positions, self._squeeze = layers, positions, squeeze
        self._moves = moves or {}  # {layer: [1, T, hidden]}: the changes the moves made, added again whenever the run is carried
        self._memo = self._memo_key = None

    def __getitem__(self, key) -> _States:
        keys = key if isinstance(key, tuple) else (key,)
        axes = [a for a in (0, 1) if not self._squeeze[a]]  # the axes still there: layer, position
        if len(keys) > len(axes):
            raise IndexError(f"too many indices: the State has {len(axes)} axes left")
        sel = [self._layers, self._positions]
        squeeze = list(self._squeeze)
        for a, k in zip(axes, keys):
            sel[a], squeeze[a] = select(sel[a], k)
        if not sel[0] or not sel[1]:
            raise IndexError("the selection is empty")
        if any(b <= a for a, b in zip(sel[0], sel[0][1:])):
            raise IndexError("select layers in increasing order, each once")
        return _States(self._frame, self._ids, self._xs, sel[0], sel[1], tuple(squeeze), self._moves)

    @property
    def layers(self) -> list[int]:
        return list(self._layers)

    @property
    def positions(self) -> list[int]:
        return list(self._positions)

    @property
    def vector(self) -> torch.Tensor:
        V = torch.stack([self._xs[l][0, self._positions] for l in self._layers]).float()
        return self._shape(V)

    def logits(self, labels: Sequence[Label] | None = None) -> torch.Tensor:
        f = self._frame
        self._ready(calibrated=min(self._layers) < f.num_layers)
        vs = None if labels is None else torch.tensor([label_id(f._m, t) for t in labels], device=f._m.device, dtype=torch.long)
        z = self._reading(vs)
        return self._shape(z.clone() if vs is None and self._memo is not None else z)

    def _ready(self, calibrated):
        f = self._frame
        stamp = f._ready(calibrated and any(self._positions))
        if not (all(self._squeeze) and not torch.is_inference_mode_enabled()
                and not torch.is_autocast_enabled(f._m.device.type) and cacheable(f._m.hf)):
            self._memo = self._memo_key = None
            return
        key = (stamp, tuple(_tensor_key(b) for b in f._m.hf.buffers()), _calibration_stamp(f.calibration),
               f._settings["samples"], torch.get_float32_matmul_precision())
        if key != self._memo_key:
            self._memo_key, self._memo = key, {}

    def _reading(self, vs=None):
        if self._memo is None or (vs is not None and not len(vs)):
            return S.expected(self._frame, self._xs, self._layers, self._positions, vs)
        # even a single label needs the full vocabulary for centering
        if "reading" not in self._memo:
            self._memo["reading"] = S.expected(self._frame, self._xs, self._layers, self._positions)
        value = self._memo["reading"]
        return value if vs is None else value.index_select(-1, vs)

    def _label_rows(self, name, ids, compute):
        d = self._frame._m.hidden_dim
        if self._memo is None or not 0 < len(ids) < d or len(ids) * d > S.OUT_ROWS:
            return compute(ids)
        order = sorted(range(len(ids)), key=ids.__getitem__)
        key = tuple(ids[i] for i in order)
        previous = self._memo.get(name)
        if previous is None or previous[0] != key:
            result = compute(ids)
            self._memo[name] = key, result[order].detach()
            return result
        return previous[1][sorted(range(len(order)), key=order.__getitem__)]

    def gradient(self, labels: Sequence[Label]) -> torch.Tensor:
        f = self._frame
        self._ready(calibrated=False)
        ids = [label_id(f._m, t) for t in labels]

        def compute(labels):
            vs = torch.tensor(labels, device=f._m.device, dtype=torch.long)
            return self._shape(S.gradients(f, self._xs, self._layers, self._positions, vs))

        return self._label_rows("gradient", ids, compute)

    def basis(self, labels: Sequence[Label] | None) -> torch.Tensor:
        """Float32 rows of the native S.T; label selection preserves the full-vocabulary definition."""
        from ._basis import bases
        return bases(self, labels)


    def steer(self, changes: Mapping[Label, float]) -> _States:
        self._frame._ready(calibrated=False)
        return S.steer(self, changes, S.TOLERANCE)

    def ablate(self, part: str = "all", source: int | None = None) -> _States:
        if len(self._layers) != 1:
            raise ValueError("ablate one layer at a time")
        k = self._layers[0]
        if k < 1:
            raise ValueError("layer 0 is the embedding: nothing was written before it")
        f = self._frame
        h = AB.ablate(f._m, self._xs, self._positions, k - 1, part, source)
        return self._moved({k: h.float() - self._xs[k].float()})

    def __add__(self, other):
        return self._moved_by(other, 1)

    def __radd__(self, other):
        return self._moved_by(other, 1)

    def __sub__(self, other):
        return self._moved_by(other, -1)

    def __repr__(self) -> str:
        return f"_States(layers={self._layers}, positions={self._positions}, moved={bool(self._moves)})"


    def _shape(self, a):
        """[layer, position, ...] with the axes indexed by an int dropped."""
        if self._squeeze[1]:
            a = a[:, 0]
        if self._squeeze[0]:
            a = a[0]
        return a

    def _run(self, xs, moves) -> _States:
        """Internal states of a moved run, at every layer and position."""
        L = self._frame.num_layers
        return _States(self._frame, self._ids, xs, list(range(L + 1)), list(range(self._ids.shape[1])), (False, False), moves)

    def _moved(self, deltas) -> _States:
        """The run after the new moves deltas {layer: [1, T, hidden]}, its earlier moves kept."""
        xs = S.propagate(self._frame._m, self._xs, deltas, self._moves)
        return self._run(xs, S.combine(self._moves, deltas))

    def _moved_by(self, other, sign) -> _States:
        d = other.vector if isinstance(other, _States) else torch.as_tensor(other)
        d = d.to(self._xs[0].device).float()
        shape = (len(self._layers), len(self._positions), self._xs[0].shape[-1])
        if self._squeeze[1]:
            d = d.unsqueeze(-2) if d.dim() >= 1 else d
        if self._squeeze[0]:
            d = d.unsqueeze(0) if d.dim() >= 2 else d
        d = d.expand(shape)
        deltas = {}
        for i, l in enumerate(self._layers):
            D = torch.zeros(1, *self._xs[l].shape[1:], device=d.device)
            D[0, self._positions] = sign * d[i]
            deltas[l] = D
        return self._moved(deltas)


class _View:
    """Shared readings; the batched numerical representation stays private."""
    def __init__(self, selection):
        self._selection = selection

    @property
    def position(self):
        """Resolved, zero-based token position."""
        return self._selection._positions[0]

    @property
    def vector(self):
        return self._selection.vector

    def logits(self, labels=None):
        """Geometric logits; None selects the whole vocabulary."""
        return self._selection.logits(labels)

    def gradient(self, labels):
        """True centered-output-logit derivatives, with the prefix fixed."""
        return self._selection.gradient(labels)

    def basis(self, labels=None):
        """Native label basis vectors; None selects the whole vocabulary."""
        return self._selection.basis(labels)


class Trace(_View):
    """One input position across selected layers. Index only by layer."""
    @property
    def layers(self):
        return self._selection.layers

    def __getitem__(self, layer):
        if isinstance(layer, tuple):
            raise TypeError('Trace indexes layers only; set position in Frame.trace()')
        selected = self._selection[layer]
        return State(selected) if selected._squeeze[0] else Trace(selected)

    def at(self, position):
        """Follow another token in the same run, retaining selected layers and moves."""
        states = self._selection
        position = range(states._ids.shape[1])[_index(position)]
        return Trace(_States(states._frame, states._ids, states._xs, states._layers,
                             [position], (False, True), states._moves))

    def __repr__(self):
        return f'Trace(layers={self.layers}, position={self.position})'


class State(_View):
    """One layer and token position, with its native basis and interventions."""
    @property
    def layer(self):
        return self._selection._layers[0]

    def compose(self, coefficients):
        """Combine label weights into hidden vectors; compose(logits()) reconstructs vector."""
        from ._basis import compose
        return compose(self._selection, coefficients)

    def project(self, hidden, labels=None):
        """Read hidden vectors additively at this anchor; project(vector) recovers logits()."""
        from ._basis import project
        return project(self._selection, hidden, labels)

    def _trace(self, moved):
        return Trace(moved[:, self.position])

    def steer(self, changes):
        """Target output-logit changes; return a Trace at the same position."""
        return self._trace(self._selection.steer(changes))

    def ablate(self, part='all', source=None):
        """Remove the preceding block's write; return a Trace at the same position."""
        return self._trace(self._selection.ablate(part, source))

    def __add__(self, other):
        return self._trace(self._selection + (other.vector if isinstance(other, State) else other))

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        return self._trace(self._selection - (other.vector if isinstance(other, State) else other))

    def __repr__(self):
        return f'State(layer={self.layer}, position={self.position})'


class Frame:
    """Model reference and calibration for readings, bases and interventions."""

    def __init__(self, model, tokenizer=None):
        self._m = model if isinstance(model, Model) else wrap(model, tokenizer)
        self.calibration: Calibration | None = None
        self._identities: dict | None = None
        self._chunk = 8 if self._m.hidden_dim < 4000 else 6
        self._rows = 1 << 15  # rows of one pass of the expected transport
        self._settings = dict(_DEFAULT)
        self._xi = None

    @property
    def num_layers(self) -> int:
        """The number of layers; layer num_layers is the output."""
        return self._m.n_layers

    def __repr__(self) -> str:
        return f"Frame(model={type(self._m.hf).__name__}, layers={self._m.n_layers}, settings={self._settings})"

    def config(self, samples: int | None = None, size: int | None = None, length: int | None = None, cache=_UNSET,
               progress: bool | None = None) -> Frame:  # fmt: skip
        """Update settings before calibration; omitted values stay unchanged and cache=None disables disk caching."""
        if samples is not None:
            if not isinstance(samples, int) or samples < 1:
                raise ValueError("samples must be a positive integer")
            self._settings["samples"], self._xi = samples, None
        if size is not None:
            if not isinstance(size, int) or size < 1:
                raise ValueError("size must be a positive integer")
            self._settings["size"] = size
        if length is not None:
            if not isinstance(length, int) or length < 2:
                raise ValueError("length must be an integer of at least 2")
            self._settings["length"] = length
        if cache is not _UNSET:
            self._settings["cache"] = cache
            if cache is None:
                self._fit = None
        if progress is not None:
            self._settings["progress"] = bool(progress)
        return self

    def _cache_folder(self):
        folder = self._settings["cache"]
        if folder == "":
            folder = os.environ.get("LEXFRAME_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "lexframe")
        return folder

    def calibrate(self, texts: Iterable) -> Frame:
        """Fit and cache reading statistics on unlabelled texts, then check model reproduction."""
        settings = self._settings
        texts = _as_list(texts)
        m = self._m
        explicit = bool(texts) and isinstance(texts[0], torch.Tensor)
        batches = texts if explicit else spread(m, texts, settings["size"], settings["length"])
        folder = self._cache_folder()
        if torch.is_autocast_enabled(m.device.type) or not cacheable(m.hf):
            folder = None
        keys = _fit_keys(m, batches) if folder is not None else None
        prior, self._fit = getattr(self, "_fit", None), None
        start = 0
        bank = None
        if keys and prior and prior[0] == _calibration_stamp(self.calibration):
            old = prior[1]
            if old[0] == keys[0]:
                start = next((k for k in range(m.n_layers) if old[k + 1] != keys[k + 1]), m.n_layers)
            if old[1:] == keys[1:] and keys[0][:len(old[0])] == old[0]:
                bank = prior[2]
        del prior
        path = None if folder is None else os.path.join(folder, "pooled-" + _fingerprint(keys) + ".pt")
        cal = None
        self._m.pe.clear()
        self._m.out.clear()
        self.__dict__.pop("_wbar", None)
        self.__dict__.pop("_head_cache", None)
        if path and os.path.exists(path):
            try:
                cal = Calibration.load(path, self._m)
            except (ValueError, KeyError):  # stale or invalid calibration statistics
                cal = None
        if cal is None:
            if (keys and not start and explicit
                    and not torch.is_inference_mode_enabled() and _single_pass(m, batches)):
                bank = bank or _Moments(m, single=True, retain=True)
            else:
                bank = None
            cal = calibrate(m, batches, progress=settings["progress"], previous=self.calibration, start=start, bank=bank)
            if path:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with tempfile.TemporaryDirectory(dir=os.path.dirname(path)) as tmp:
                    staged = os.path.join(tmp, "calibration.pt")
                    cal.save(staged)
                    os.replace(staged, path)
        if bank is not None and (bank.batches != len(batches) or bank.residuals is None):
            bank = None
        self.calibration, self._xi = cal.to(self._m.device), None
        self._fit = (_calibration_stamp(self.calibration), keys, bank) if keys is not None else None
        self._stamp = _stamp(self._m)
        self._identities = self._check(CHECK_TOL)
        if not self._identities["ok"]:
            warnings.warn(f"the frame does not reproduce the model within {CHECK_TOL} nats: {self._identities}")
        return self

    @torch.no_grad()
    def _states(self, text: Text) -> _States:
        """Capture every layer and position for the internal batched kernels."""
        ids = self._one(text)
        hL, xs, _ = forward(self._m, ids)
        L = self._m.n_layers
        return _States(self, ids, xs + [hL], list(range(L + 1)), list(range(ids.shape[1])))

    def trace(self, text: Text, *, position: int = -1) -> Trace:
        """Run the complete text; follow one token position (last by default)."""
        position = _index(position)
        states = self._states(text)
        return Trace(states[:, position])


    @torch.no_grad()
    def _check(self, tol: float) -> dict:
        m = self._m
        ids = m.ids(CHECK_TEXT if m.tokenizer is not None else torch.arange(8) % m.lm_head.weight.shape[0])
        hL, xs, _ = forward(m, ids)
        ref = logprobs(m, hL)
        actual = torch.log_softmax(m.hf(input_ids=ids, use_cache=False, return_dict=True).logits.float(), -1)
        output = kl(actual, ref).max()
        L = m.n_layers
        native = max(kl(ref, logprobs(m, h)).max() for h in run(m, xs, list(range(L)), chunk=self._chunk))
        first = read_expected(m, self.calibration, {l: xs[l][0, :1] for l in range(L)}, torch.zeros(1, dtype=torch.long, device=m.device),
                              None)  # fmt: skip
        first = max(kl(ref[0, :1], r).max() for r in first.values())
        result = {"native_output": float(output), "visible_all_layers": float(native),
                  "invisible_first_position": float(first)}
        result["ok"] = max(result.values()) < tol
        return result

    def _ready(self, calibrated: bool = True) -> tuple:
        """Refresh the caches if the weights or the device changed; with calibrated=True, also require calibrate()."""
        actual = stamp = _stamp(self._m)
        old = getattr(self, "_stamp", None)
        if old is not None:
            if stamp[2] != old[2]:  # the model moved to another device: its tensors are new, its weights are not
                self._m.pe.clear()
            if stamp[1] != old[1] or stamp[2] != old[2]:  # the head or the final norm changed: the head mean is recomputed
                self.__dict__.pop("_wbar", None)
                self._m.out.clear()
            if self.calibration is not None and stamp[0] != old[0]:
                warnings.warn("the model's weights changed since calibrate(): logits use the old calibration; call calibrate() again")
                stamp = (old[0], stamp[1], stamp[2])  # warn again until calibrate() runs on the new weights
        self._stamp = stamp
        if self.calibration is None:
            if calibrated:
                raise RuntimeError("call calibrate(texts) first for intermediate readings and bases after position zero")
            return actual
        if self.calibration.ubar.device != self._m.device:
            self.calibration, self._xi = self.calibration.to(self._m.device), None
        return actual

    def _one(self, text: Text) -> torch.Tensor:
        ids = self._m.ids(text)
        if ids.shape[0] != 1:
            raise ValueError("one text at a time")
        return ids

    def _points(self) -> torch.Tensor:
        """The innovations at the integration points, [samples, layer, hidden], computed once per calibration."""
        n = self._settings["samples"]
        fac = self.calibration.fac
        key = (_tensor_key(fac), n, self._m.device, torch.get_float32_matmul_precision())
        if self._xi is None or self._xi_key != key:
            with torch.autocast(self._m.device.type, enabled=False):
                self._xi = innovations(fac, points(fac, n), self._m.device)
            self._xi_key = key
        return self._xi

    def _head_mean(self) -> torch.Tensor:
        """The mean output-embedding row, in row blocks (no float32 copy of the head)."""
        key = _tensor_key(self._m.lm_head.weight)
        if getattr(self, "_wbar", None) is None or getattr(self, '_wbar_key', None) != key:
            W, n = self._m.lm_head.weight, 1 << 14
            self._wbar = sum(W[i : i + n].float().sum(0) for i in range(0, W.shape[0], n)) / W.shape[0]
            self._wbar_key = key
        return self._wbar


def _as_list(texts) -> list:
    """The texts as a list; a sequence that reads a slice at once (a datasets column) in one read rather than item by item."""
    if not isinstance(texts, (list, tuple)) and hasattr(texts, "__len__") and hasattr(texts, "__getitem__"):
        try:
            out = texts[:]
        except (TypeError, KeyError, IndexError, ValueError):
            out = None
        if isinstance(out, (list, tuple)):
            return list(out)
    return list(texts)


def _stamp(m: Model) -> tuple:
    """Track parameter identity, mutation versions and device for cache invalidation."""

    def key(ps):
        return tuple(_tensor_key(p) for p in ps)

    hf = m.hf if hasattr(m, "hf") else None
    params = list(hf.parameters()) if isinstance(hf, torch.nn.Module) else []
    out = [m.lm_head.weight] + [p for p in getattr(m.final_norm, "parameters", lambda: [])()]
    return key(params), (key(out), _norm_key(m.final_norm), m.output_scale), m.device


def _calibration_stamp(cal):
    return None if cal is None else (id(cal), tuple(_tensor_key(getattr(cal, k)) for k in cal.FIELDS))


def _fit_keys(m, batches):
    """Hash the corpus and group weights by the first mixer they can affect."""
    names = dict(m.hf.named_modules())
    stack = next((name + "." for name, module in names.items() if module is m.layers), None)
    common = hashlib.sha256(m.hf.config.to_json_string(use_diff=False).encode())
    method = ("ridge-scatter", torch.get_num_threads()) if _single_pass(m, batches) else "bucket-sums"
    common.update(repr((Calibration.FORMAT, method, m.device.type, getattr(m.hf.config, "_attn_implementation", None),
                        torch.get_float32_matmul_precision(), torch.are_deterministic_algorithms_enabled())).encode())
    for name, module in names.items():
        common.update(repr((name, type(module).__module__, type(module).__qualname__, module.extra_repr())).encode())
    prefixes = [common.digest()]
    for b in batches:
        common.update(repr(tuple(b.shape)).encode())
        common.update(b.detach().cpu().long().contiguous().numpy())
        prefixes.append(common.digest())
    groups = [hashlib.sha256() for _ in range(m.n_layers + 1)]
    digests = {}
    for name, value in (*m.hf.named_parameters(remove_duplicate=False), *m.hf.named_buffers(remove_duplicate=False)):
        first = 0
        if stack and name.startswith(stack):
            index, _, path = name[len(stack):].partition(".")
            first = int(index)
            layer = m.layers[first]
            if (path.startswith("mlp.") and type(layer).__module__.startswith("transformers.models.")
                    and type(layer).__name__ in ("LlamaDecoderLayer", "Qwen3DecoderLayer", "SmolLM3DecoderLayer")):
                first += 1
        if id(value) not in digests:
            h = hashlib.sha256()
            rows = value.detach().reshape(1) if value.ndim == 0 else value.detach()
            chunk_size = max(1, (1 << 20) // max(1, math.prod(rows.shape[1:])))
            for chunk in rows.split(chunk_size):
                h.update(chunk.contiguous().reshape(-1).view(torch.uint8).cpu().numpy())
            digests[id(value)] = h.digest()
        groups[first].update(f"{name}|{tuple(value.shape)}|{value.dtype}|".encode())
        groups[first].update(digests[id(value)])
    return (tuple(prefixes), *(g.digest() for g in groups))


def _fingerprint(keys):
    return hashlib.sha256(keys[0][-1] + b"".join(keys[1:])).hexdigest()[:32]


def fingerprint(m: Model, batches: list[torch.Tensor]) -> str:
    return _fingerprint(_fit_keys(m, batches))
