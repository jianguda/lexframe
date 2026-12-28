"""Fit attention-write statistics from unlabelled text."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Iterable

import torch

from ._model import Model, eigh, forward
from ._transport import NB, buckets

LENGTH = 256  # tokens per calibration sequence, by default
BATCH_TOKENS = 1024  # tokens per batch of the first pass
GROUP_TOKENS = 4096  # tokens per forward pass of the second pass
ITERATIONS = 500  # at most, of the evidence fixed point
RESIDENT_RIDGE_BYTES = 1_500_000_000


def _single_pass(m, batches):
    """Bound the stored CPU statistics, including the excluded first positions."""
    if (m.device.type != "cpu" or torch.get_default_dtype() != torch.float32 or torch.is_autocast_enabled("cpu")
            or torch.get_float32_matmul_precision() != "highest" or any(p.dtype != torch.float32 for p in m.hf.parameters())):
        return False
    d = m.hidden_dim
    rows = sum(b.shape[0] if b.ndim == 2 else 1 for b in batches)
    return 4 * m.n_layers * d * (3 * d + 2 * (rows + NB) + 2) <= RESIDENT_RIDGE_BYTES


def _check_samples(count, gamma):
    if not 0 <= gamma < count:
        raise ValueError("calibration needs more observations after position zero to estimate residual variance")


def _bucket_mask(length, device):
    positions = buckets(torch.arange(1, length, device=device))
    return (torch.arange(NB, device=device)[:, None] == positions).float()


class _Residuals:
    """Sufficient statistics for the centered residual scatter before the ridge is known."""

    def __init__(self, L, d):
        self.aa = torch.zeros(L, d, d, device="cpu")
        self.totals = self.aa.new_zeros(L, NB, 2, d)
        self.count = self.aa.new_zeros(NB)
        self.first = [[] for _ in range(L)]

    def add(self, k, u, a):
        b, t, _ = a.shape
        if k == 0:
            self.mask = _bucket_mask(t, u.device)
            self.count.add_(self.mask.sum(1), alpha=b)
        self.totals[k, :, 0] += self.mask @ u[:, 1:].sum(0)
        self.totals[k, :, 1] += self.mask @ a[:, 1:].sum(0)
        self.first[k].append(torch.stack((u[:, 0], a[:, 0])))
        return self.aa[k]

    def finish(self, m, cal, batches, gamma):
        count = self.count
        nr = float(count.sum())
        off = torch.empty_like(self.totals[:, :, 0])
        fac = torch.empty_like(self.aa)
        direct = []
        tol = torch.finfo(torch.float32).eps ** 0.5  # retry when cancellation costs half the significant bits
        for k, g in enumerate(gamma):
            predict = cal.typical(k)
            means = self.totals[k] / count[:, None, None].clamp_min(1)
            off[k] = means[:, 1] - predict(means[:, 0], 0)
            off[k, count == 0] = 0
            u, a = torch.cat(self.first[k], dim=1)
            initial = (a - predict(u, 0)).double()
            lam, y, r = cal.lam[k].double(), cal.QA[k].double(), cal.rho[k].double()
            # ridge residual scatter, excluding both the penalty and the first positions
            weight = (lam + 2 * r) / (lam + r).square()
            scatter = self.aa[k].double() - y.T @ (weight[:, None] * y)
            scatter -= initial.T @ initial + (off[k].double().T * count) @ off[k].double()
            if not torch.isfinite(scatter).all() or scatter.trace() <= tol * self.aa[k].trace():
                direct.append(k)
                continue
            ev, v = eigh((scatter / (nr - g)).float())
            if ev[0] < -tol * ev[-1]:
                direct.append(k)
                continue
            fac[k] = v * ev.clamp_min(0).sqrt()
        _extend_offsets(off, count)
        if direct:
            offsets, factors, _ = second_pass(m, cal, batches, gamma, m.device)
            off[direct], fac[direct] = offsets[direct], factors[direct]
        return off, fac, count.clone()


class _Moments:
    """One set of centered statistics per layer, shared by the ridge and residual fits."""

    def __init__(self, m: Model, single=False, *, retain=False):
        self.layers = [None] * m.n_layers
        self.sequences = self.batches = 0
        self.retain = retain
        self.residuals = _Residuals(m.n_layers, m.hidden_dim) if single else None

    def add(self, m, batches, progress):
        from tqdm.auto import tqdm

        def cap(k, u, a):
            if u.dtype != torch.float32 or a.dtype != torch.float32:
                self.residuals = None
            aa = self.residuals.add(k, u, a) if self.residuals is not None else None
            self.layers[k] = _moments(u, a, self.layers[k], aa)

        for ids in tqdm(batches[self.batches:], desc="Calibration", disable=not progress, leave=False):
            ids = m.ids(ids)
            forward(m, ids, on_attention=cap)
            self.sequences += len(ids)
            self.batches += 1

    def moments(self, k):
        out = self.layers[k]
        if not self.retain:
            self.layers[k] = None
        return out


def _moments(U, A, previous=None, aa=None):
    """Merge a batch into the centered input, cross and write scatters."""
    u, a = U.reshape(-1, U.shape[-1]).float(), A.reshape(-1, A.shape[-1]).float()
    size = len(u)
    mu, ma = u.mean(0), a.mean(0)
    u, a = u - mu, a - ma
    if aa is not None:
        aa.addmm_(a.T, a)
    if previous is None:
        C, B = (u.T @ u).float(), (u.T @ a).float()
        return size, mu, ma, C, B, aa.trace() if aa is not None else a.square().sum()
    n, old_u, old_a, C, B, tr = previous
    du, da = mu - old_u, ma - old_a
    w = n * size / (n + size)
    C.addmm_(u.T, u).addr_(du, du, alpha=w)
    B.addmm_(u.T, a).addr_(du, da, alpha=w)
    if aa is not None:
        tr = aa.addr_(da, da, alpha=w).trace()
    else:
        tr = tr + a.square().sum() + w * (da @ da)
    frac = size / (n + size)
    return n + size, old_u + frac * du, old_a + frac * da, C, B, tr


class Calibration:
    """Per-layer ridge regression and residual statistics for attention writes."""

    FORMAT = "1.6.0"  # version of the stored calibration statistics
    FIELDS = ("ubar", "abar", "Q", "lam", "QA", "rho", "off", "fac", "count")

    def __init__(self, ubar, abar, Q, lam, QA, rho, off, fac, count, stats, model_id):
        self.ubar, self.abar, self.Q, self.lam, self.QA, self.rho = ubar, abar, Q, lam, QA, rho
        self.off, self.fac, self.count = off, fac, count
        self.stats, self.model_id = stats, model_id

    def __repr__(self) -> str:
        return f"Calibration(model={self.model_id['architecture']}, layers={self.model_id['layers']})"

    def typical(self, k: int):
        """The expected attention write of layer k as a function of its input: the ridge regression."""
        ub, ab = self.ubar[k], self.abar[k]
        dev = ub.device
        Q, QA, lam, rid = self.Q[k].to(dev), self.QA[k].to(dev), self.lam[k], self.rho[k]

        def fn(u, s):
            uc = u.float() - ub
            return (ab.expand_as(uc) + uc @ Q / (lam[None] + rid) @ QA).to(u.dtype)

        return fn

    def to(self, device):
        table_device = device if 8 * self.Q.numel() <= RESIDENT_RIDGE_BYTES else "cpu"
        f = {k: getattr(self, k) for k in self.FIELDS}
        f = {k: (v if v is None else v.to(table_device) if k in ("Q", "QA", "fac") else v if k == "count" else v.to(device))
             for k, v in f.items()}
        return Calibration(**f, stats=self.stats, model_id=self.model_id)

    def save(self, path: str) -> None:
        torch.save(
            {
                "format": self.FORMAT,
                "model_id": self.model_id,
                "stats": self.stats,
                **{k: None if getattr(self, k) is None else getattr(self, k).cpu() for k in self.FIELDS},
            },
            path,
        )

    @staticmethod
    def load(path: str, model: Model) -> Calibration:
        z = torch.load(path, map_location="cpu", weights_only=True)
        if z.get("format") != Calibration.FORMAT:
            raise ValueError(f"{path}: unsupported calibration format")
        c = Calibration(**{k: z[k] for k in Calibration.FIELDS}, stats=z["stats"], model_id=z["model_id"])
        if c.model_id != model_id(model):
            raise ValueError(f"{path} was calibrated for {c.model_id}, not for {model_id(model)}")
        for layer in c.stats:
            _check_samples(layer["residual_count"], layer["gamma"])
        return c.to(model.device)


def model_id(m: Model) -> dict:
    w = lambda p: float(sum((t.float().sum() for t in p.parameters())))
    return {
        "architecture": type(m.hf).__name__,
        "layers": m.n_layers,
        "hidden": m.hidden_dim,
        "checksum": round(w(m.layers[0]) + w(m.layers[-1]), 3),
    }


def chunks(m: Model, texts: Iterable[str], length: int = LENGTH, batch: int = 8, limit: int | None = None):
    if m.tokenizer is None:
        raise ValueError("this model has no tokenizer: pass token ids to calibrate")
    eos = m.tokenizer.eos_token_id
    buf, out, n = [], [], 0
    for t in texts:
        if not t or not t.strip():
            continue
        buf += m.tokenizer.encode(t, add_special_tokens=False) + ([eos] if eos is not None else [])
        while len(buf) >= length:
            out.append(buf[:length])
            buf = buf[length:]
            n += 1
            if len(out) == batch:
                yield torch.tensor(out)
                out = []
            if limit is not None and n >= limit:
                if out:
                    yield torch.tensor(out)
                return
    if out:
        yield torch.tensor(out)


def spread(m: Model, texts: list, size: int, length: int = LENGTH) -> list[torch.Tensor]:
    """Sample size token blocks across the texts and batch them."""
    texts = [t for t in texts if t and t.strip()]
    batch = max(1, BATCH_TOKENS // length)
    if len(texts) < size:
        out = list(chunks(m, texts, length=length, batch=batch, limit=size))
    else:
        rows = []
        for j in range(size):
            start = j * len(texts) // size
            tail = (texts[i] for i in range(start, len(texts)))
            rows.extend(chunks(m, tail, length=length, batch=1, limit=1))
        out = list(torch.cat(rows).split(batch)) if rows else []
    if not out:
        raise ValueError(f"the texts are too short for one calibration sequence of {length} tokens: pass more text or a smaller length")
    return out


def evidence(lam, q, tr, n, scale):
    """Return the evidence ridge and effective dimension, or None for the mean-only fit."""
    if scale == 0 or tr == 0:
        return None, 0.0
    r = scale
    for _ in range(ITERATIONS):
        shifted = lam + r
        g = float((lam / shifted).sum())
        denominator = float((q / shifted.square()).sum()) * (n - g)
        if not 0 < denominator < float("inf"):
            break
        rss = tr - float((q * (2 / shifted - lam / shifted.square())).sum())
        new = g * rss / denominator
        if not 0 < new < float("inf"):
            break
        done = abs(new / r - 1) < 1e-6
        r = new
        if done:
            break
    # compare profile evidence with the zero-slope limit
    cost = float(torch.log1p(lam / r).sum()) / n
    if float((q / (lam + r)).sum()) <= -tr * math.expm1(-cost):
        return None, 0.0
    return r, float((lam / (lam + r)).sum())


def _regroup(batches: list) -> list:
    """Group equal-length sequences within GROUP_TOKENS."""
    out, cur = [], []
    for b in batches:
        if cur and (cur[0].shape[1] != b.shape[1] or sum(x.numel() for x in cur) + b.numel() > GROUP_TOKENS):
            out.append(torch.cat(cur))
            cur = []
        cur.append(b)
    if cur:
        out.append(torch.cat(cur))
    return out


def _extend_offsets(off, c):
    for b in range(2, NB):  # buckets beyond the calibration length take the last one seen
        if c[b] == 0:
            off[:, b] = off[:, b - 1]


@torch.no_grad()
def second_pass(m: Model, cal: Calibration, batches, gamma, store) -> tuple:
    """Estimate residual offsets, covariance factors and position-bucket counts."""
    L, d, dev = m.n_layers, m.hidden_dim, m.device
    S = torch.zeros(L, d, d, device=dev)
    s = torch.zeros(L, NB, d, device=dev)
    c = torch.zeros(NB, device=dev)
    bins = {}

    def cap(k, u, a):
        B, T, _ = u.shape
        # keep offloaded ridge matrices on the device only for the current layer
        predicted = cal.typical(k)(u.reshape(-1, d), 0)
        r = (a.reshape(-1, d).float() - predicted.float()).view(B, T, d)[:, 1:]
        if T not in bins:
            bins[T] = _bucket_mask(T, dev)
        S[k] += torch.einsum("btd,bte->de", r, r)
        # fixed reduction order keeps the covariance eigenvectors reproducible
        s[k] += bins[T] @ r.sum(0)
        if k == 0:
            c.add_(bins[T].sum(1), alpha=B)

    for ids in _regroup([m.ids(b) for b in batches]):
        forward(m, ids, on_attention=cap)
    off = s / c.clamp_min(1)[None, :, None]
    _extend_offsets(off, c)
    fac = torch.empty(L, d, d, device=store)
    nr = float(c.sum())
    for k in range(L):
        C = (S[k] - (off[k].T * c) @ off[k]) / (nr - gamma[k])
        lam, V = eigh(C)
        fac[k] = (V * lam.clamp_min(0).sqrt()).float().to(store)
    return off.float(), fac, c.cpu()


@torch.no_grad()
def calibrate(m: Model, batches: Iterable, progress: bool = False, *, previous=None, start=0, bank=None) -> Calibration:
    batches = list(batches)
    if not any(b.shape[-1] > 1 for b in batches):
        raise ValueError("calibration needs observations after position zero")
    if start:
        fields = {k: getattr(previous, k) for k in Calibration.FIELDS}
        stats = previous.stats
        if start < m.n_layers:
            suffix = replace(m, **{k: getattr(m, k)[start:] for k in
                                  ("layers", "mixers", "positions", "block_positions", "cache_names")})
            tail = calibrate(suffix, batches, progress, bank=_Moments(suffix, _single_pass(m, batches)))
            fields = {k: v if k == "count" else torch.cat((v[:start], getattr(tail, k).to(v)))
                      for k, v in fields.items()}
            stats = stats[:start] + tail.stats
        return Calibration(**fields, stats=stats, model_id=model_id(m))
    if bank is None:
        bank = _Moments(m, _single_pass(m, batches))
    bank.add(m, batches, progress)
    L, d, dev = m.n_layers, m.hidden_dim, m.device
    store = "cpu" if L * d * d * 8 > RESIDENT_RIDGE_BYTES else dev
    ubar = torch.empty(L, d, device=dev)
    abar = torch.empty(L, d, device=dev)
    stats = []
    Q = torch.empty(L, d, d, device=store)
    QA = torch.empty(L, d, d, device=store)
    lam = torch.empty(L, d, device=dev)
    rho = torch.empty(L, device=dev)
    gamma = []
    for k in range(L):
        n, mu, ma, Cuu, Cua, tr = bank.moments(k)
        ubar[k], abar[k] = mu, ma
        ev, Qk = eigh(Cuu)
        ev = ev.clamp_min(0)
        QAk = Qk.T @ Cua
        scale = float(Cuu.diagonal().mean())
        rk, g = evidence(ev, QAk.square().sum(1), float(tr), n, scale)
        _check_samples(n - bank.sequences, g)
        gamma.append(g)
        stats.append({"rows": n, "ridge_evidence": rk, "gamma": g})
        if rk is None:
            QAk.zero_()
        Q[k], QA[k] = Qk.float().to(store), QAk.float().to(store)
        lam[k], rho[k] = ev.float(), rk or 1.0  # finite denominator for a zero numerator
    cal = Calibration(ubar, abar, Q, lam, QA, rho, None, None, None, stats, model_id(m))
    if bank.residuals is None:
        cal.off, cal.fac, cal.count = second_pass(m, cal, batches, gamma, store)
    else:
        cal.off, cal.fac, cal.count = bank.residuals.finish(m, cal, batches, gamma)
    for k in range(L):
        stats[k]["residual_count"] = float(cal.count.sum())
    return cal
