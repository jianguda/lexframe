import copy
import os
import warnings

import pytest
import torch

import lexframe as lf
import lexframe._state as S
from lexframe import Frame, _ablate
from lexframe._basis import _head_geometry
from lexframe._basis import native_metric_chol
from conftest import dense_basis
from lexframe._model import forward, label_id, logits
from lexframe._transport import Prefix, run
from conftest import FAMILIES, L, TEXT, V, fresh, hf_model, kl_of, tokenizer

T = len(TEXT.split())
TOK = tokenizer()
PARIS, LONDON, CITY = (TOK.convert_tokens_to_ids(w) for w in ("paris", "london", "city"))
LABELS = [PARIS, LONDON, CITY]


def _centred(z):
    return z - z.mean(-1, keepdim=True)


def _output(frame, xs, k, X, t):
    """The centred output logits at t after the moved states X of layer k, carried by the model's own forward pass, [V]."""
    return _centred(logits(frame._m, run(frame._m, xs, [k], [X], joint=True)[0, 0]))[t]


def _miss(before, moved, changes):
    """The relative error of a steer per selected position, from the public logits of the output layer."""
    labels = list(changes)
    w = torch.tensor([float(changes[t]) for t in labels])
    pos = before.positions
    whole = before._run(before._xs, before._moves)  # the whole run the state belongs to
    d = moved[-1, pos].logits(labels) - whole[-1, pos].logits(labels)
    return ((d.cpu() - w).norm(dim=-1) / w.norm()).float()


def _slope(states, k, t, delta, label, eps=1e-3):
    """The central difference of a label's output logit along delta at the state of layer k and position t."""
    out = lambda x: x[L, t].logits([label])[0]  # noqa: E731
    return (out(states[k, t] + eps * delta) - out(states[k, t] - eps * delta)) / (2 * eps)


def test_calibration_cache(kind, tmp_path, monkeypatch):
    """Calibration reproduces the model and reuses matching cached statistics."""
    model = hf_model(kind)
    with monkeypatch.context() as previous:
        previous.setattr(lf, "__version__", "1.6.0")
        a = fresh(model, cache=str(tmp_path))
    i = a._identities
    assert i["ok"] and i["visible_all_layers"] < 1e-4 and i["invisible_first_position"] < 1e-4
    with monkeypatch.context() as cached:
        cached.setattr("lexframe._frame.calibrate", lambda *a, **kw: pytest.fail("refitted a matching calibration"))
        b = fresh(model, cache=str(tmp_path))
    assert len(os.listdir(tmp_path)) == 1 and torch.equal(a.calibration.fac, b.calibration.fac)
    fresh(hf_model(kind, seed=5), cache=str(tmp_path))
    assert len(os.listdir(tmp_path)) == 2


def test_calibration_takes_one_block_from_each_text(frame):
    from lexframe._calibrate import spread

    texts = [f"{w} " * 200 for w in ("the", "city", "tower", "river")]
    b = torch.cat(spread(frame._m, texts, 4, 128))
    assert b.shape == (4, 128) and len({int(r[0]) for r in b}) == 4


@pytest.mark.parametrize("signal", [0.0, 1.0])
def test_degenerate_evidence_retains_cross_validation_ridge(signal):
    from lexframe._calibrate import evidence

    spectrum = torch.tensor([1.0, 0.0], dtype=torch.float64)
    energy = torch.tensor([signal, 0.0], dtype=torch.float64)
    cross_validated = 2.0**-30
    ridge, degrees = evidence(spectrum, energy, 1.0, 4, cross_validated)
    assert ridge == cross_validated
    assert degrees == pytest.approx(1 / (1 + cross_validated))


def test_first_position_uses_only_native_attention(frame, monkeypatch):
    def unused(*_args):
        pytest.fail("the first position has no other attention source")

    monkeypatch.setattr(frame, "_points", unused)
    monkeypatch.setattr(frame.calibration, "typical", unused)
    first = frame.trace(TEXT, position=0)
    readings = first.logits()
    torch.testing.assert_close(readings, first[-1].logits().expand_as(readings), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("family", ["llama", "qwen3", "smollm3"])
def test_prefix_projections_match_native_cache_with_hooks(family, monkeypatch):
    frame = Frame(hf_model(family), TOK)
    states = frame._states(TEXT)
    native = frame._m
    with monkeypatch.context() as projection:
        projection.setattr("lexframe._transport.causal", lambda *_: pytest.fail("recomputed attention for the cache"))
        projected = [Prefix(native, states._xs)(k) for k in range(native.n_layers)]
    for k, expected in enumerate(projected):
        calls = []
        hook = native.layers[k].self_attn.register_forward_hook(lambda *_: calls.append(k))
        try:
            actual = Prefix(native, states._xs)(k)
        finally:
            hook.remove()
        assert calls == [k]
        assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))


@pytest.mark.parametrize("family", list(FAMILIES))
def test_families(family):
    """In every family, the model's own transport reproduces the model, and logits, gradients, bases and steering work."""
    f = fresh(hf_model(family))
    m = f._m
    hL, xs, _ = forward(m, m.ids(TEXT))
    xs = xs + [hL]
    scale = float(hL.abs().max())
    assert float((run(m, xs, list(range(L)))[:, 0] - hL[0]).abs().max()) < 1e-4 * scale
    s = f._states(TEXT)[2]
    assert torch.isfinite(s.basis([PARIS])).all() and torch.isfinite(s.gradient([PARIS])).all()
    state = f.trace(TEXT)[2]
    b = state.basis(LABELS)
    weights = torch.tensor([.2, -.3, .4])
    torch.testing.assert_close(state.compose(dict(zip(LABELS, weights))), weights @ b, atol=2e-6, rtol=3e-4)
    head = _head_geometry(f); chol = native_metric_chol(f, head)
    x = state.vector.double(); c = state.logits().double(); h = torch.randn_like(x)
    expected = b.double() @ (chol @ (chol.T @ h)) * (c @ c)/(x @ chol @ chol.T @ x)
    torch.testing.assert_close(state.project(h, LABELS).double(), expected, atol=2e-5, rtol=3e-4)
    ch = {"paris": 0.05, "london": -0.05}
    assert float(_miss(s, s.steer(ch), ch).max()) <= S.TOLERANCE + 1e-6
    if family not in ("smollm3", "olmo3"):
        assert f._identities["ok"] and max(v for k, v in f._identities.items() if k != "ok") < 1e-4


def test_a_bf16_model_is_read_in_float32():
    """A bfloat16 body retains its precision while readouts and returned geometry use float32."""
    m16 = hf_model("smollm3").to(torch.bfloat16)
    f = fresh(m16)
    s = f._states(TEXT)
    z = s[L].logits()
    norm = copy.deepcopy(m16.model.norm).float()
    want = _centred((norm(s._xs[L][0].float()) @ m16.lm_head.weight.float().T) * f._m.output_scale)
    assert z.dtype == torch.float32 and torch.allclose(z, want, atol=1e-4)
    assert m16.lm_head.weight.dtype == torch.bfloat16  # the model itself is untouched
    moved = s[2, -1].steer({PARIS: 0.5, LONDON: -0.5})
    assert torch.isfinite(moved[L, -1].logits()).all() and torch.isfinite(s[2, -1].basis([PARIS])).all()
    state = f.trace(TEXT)[2]
    torch.testing.assert_close(state.compose(state.logits()), state.vector, atol=2e-5, rtol=3e-4)
    torch.testing.assert_close(state.project(state.vector), state.logits(), atol=2e-5, rtol=3e-4)
    generator = torch.Generator().manual_seed(1616)
    a = torch.randn(V, generator=generator)
    h = torch.randn(len(state.vector), generator=generator)
    ids = [3, 6, 8]
    full = state.basis(None).double()
    head = _head_geometry(f); chol = native_metric_chol(f, head)
    x = state.vector.double(); c = state.logits().double(); c -= c.mean()
    expected = full @ (chol @ (chol.T @ h.double())) * (c @ c)/(x @ chol @ chol.T @ x)
    # Native bf16 derivative accumulation limits agreement between evaluation paths.
    for actual, reference in ((state.basis(ids), full[ids]),
                              (state.compose(a), a.double() @ full), (state.project(h), expected)):
        assert (actual.double() - reference).norm() / reference.norm() < .02

    from lexframe.baselines import LogitLens
    lens_state = LogitLens(f._m).state(TEXT)[-1, -1]
    before = lens_state.logits()
    for change in ('weight', 'epsilon'):
        if change == 'weight':
            with torch.no_grad():
                m16.model.norm.weight.add_(.125)
        else:
            m16.model.norm.variance_epsilon = .05
        norm = copy.deepcopy(m16.model.norm).float()
        want = _centred((norm(lens_state.vector) @ m16.lm_head.weight.float().T) * f._m.output_scale)
        actual = lens_state.logits()
        torch.testing.assert_close(actual, want, atol=1e-5, rtol=1e-5)
        assert not torch.allclose(actual, before)
        before = actual


def test_final_reading_retains_small_centered_logits():
    model = hf_model("llama")
    with torch.no_grad():
        model.lm_head.weight.mul_(1e-7)
    frame = Frame(model, TOK)
    state = frame.trace(TEXT)[-1]
    expected = _centred(logits(frame._m, state.vector[None]))[0]
    assert expected.abs().max() > 0
    torch.testing.assert_close(state.logits(), expected, atol=0, rtol=0)
    torch.testing.assert_close(state.logits(LABELS), expected[LABELS], atol=0, rtol=0)


@pytest.mark.parametrize('normalization', ['gemma', 'qwen3_5', 'layer'])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float64])
def test_fixed_metric_uses_the_actual_float32_normalization_gain(normalization, dtype):
    family = {'gemma': 'gemma3', 'qwen3_5': 'qwen3_5', 'layer': 'llama'}[normalization]
    model = hf_model(family, seed=1801)
    width = model.config.hidden_size
    if normalization == 'layer':
        model.model.norm = torch.nn.LayerNorm(width, eps=.03)
    with torch.no_grad():
        values = torch.linspace(-.3, .3, width) if normalization != 'layer' else torch.linspace(.6, 1.8, width)
        model.model.norm.weight.copy_(values)
    model.to(dtype)
    state = lf.Frame(model, tokenizer()).trace(TEXT)[-1]
    head = _head_geometry(state._selection._frame)
    chol = native_metric_chol(state._selection._frame, head)
    norm = copy.deepcopy(model.model.norm).float()
    gain = (1 + norm.weight if normalization != 'layer' else norm.weight).double()
    a = head.a.double()
    decoder = a * gain
    torch.testing.assert_close(chol @ chol.T, decoder.T @ decoder, atol=1e-11, rtol=1e-11)
    x = state.vector.float()
    transport = torch.autograd.functional.jacobian(norm, x).double()
    labels = [3, 9, 3]
    torch.testing.assert_close(state.gradient(labels).double(), (a @ transport)[labels], atol=2e-6, rtol=3e-5)
    if normalization != 'layer':
        radius = (x.double().square().mean() + norm.eps).sqrt()
        expected = radius * torch.linalg.pinv(a).T[labels] / gain
        torch.testing.assert_close(state.basis(labels).double(), expected, atol=3e-7, rtol=3e-5)


def test_hybrid_reads_and_perturbs_the_native_decoder():
    model = hf_model("qwen3_5", seed=39)
    frame = fresh(model)
    trace = frame.trace(TEXT)
    logits_by_layer = trace.logits()
    assert logits_by_layer.softmax(-1).topk(5).indices.shape == (L + 1, 5)
    ids = frame._m.ids(TEXT)
    with torch.no_grad():
        native = _centred(model(ids, use_cache=False).logits)[0, -1]
    torch.testing.assert_close(logits_by_layer[-1], native, rtol=1e-5, atol=1e-6)
    first = frame.trace(TEXT, position=0).logits()
    # float32 rounding across single-token replay and full-sequence readout
    torch.testing.assert_close(first, first[-1].expand_as(first), rtol=1e-5, atol=2e-6)

    layer, pos = 0, T - 1
    state = trace[layer]
    x = state.vector.detach().requires_grad_()

    def replace(_module, args, kwargs):
        key = "hidden_states"
        h = (args[0] if args else kwargs[key]).clone()
        h[0, pos] = x
        return ((h, *args[1:]), kwargs) if args else (args, {**kwargs, key: h})

    handle = model.model.layers[layer].register_forward_pre_hook(replace, with_kwargs=True)
    try:
        z = _centred(model(ids, use_cache=False).logits)[0, -1]
        gradients = torch.stack([torch.autograd.grad(z[v], x, retain_graph=True)[0] for v in LABELS])
        direction = torch.linspace(-.01, .02, len(x))
        with torch.no_grad():
            x.add_(direction)
            moved = _centred(model(ids, use_cache=False).logits)[0, -1]
    finally:
        handle.remove()
    torch.testing.assert_close(state.gradient(LABELS), gradients, rtol=1e-4, atol=2e-6)
    torch.testing.assert_close((state + direction)[-1].logits(), moved, rtol=1e-4, atol=3e-6)
    assert torch.isfinite(trace[1].ablate(part="attention")[-1].logits()).all()
    with pytest.raises(ValueError, match="additive attention"):
        trace[1].ablate(source=0)


def test_weight_changes_refresh_the_head_caches(tmp_path):
    f = fresh(hf_model("smollm3"), cache=str(tmp_path))
    f._states(TEXT)[-1, -1].basis([PARIS])
    wbar = f._head_mean().clone()
    with torch.no_grad():
        f._m.lm_head.weight.add_(1.0)
    f._states(TEXT)[-1, -1].basis([PARIS])
    assert torch.allclose(f._head_mean(), wbar + 1.0, atol=1e-4)


def test_fixed_geometry_reuse_refreshes_only_changed_model_geometry(monkeypatch):
    state = tiny_selection()
    f = state._frame
    head = _head_geometry(f)
    factor = native_metric_chol(f, head)
    old_a = head.a.clone()
    original = torch.linalg.cholesky
    calls = []
    def tracked(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(torch.linalg, 'cholesky', tracked)
    for _ in range(2):
        state.basis([1, 4])
        assert _head_geometry(f) is head
        torch.testing.assert_close(native_metric_chol(f, head), factor)
    assert not calls
    with torch.no_grad():
        f._m.final_norm.weight.mul_(1.1)
    updated = _head_geometry(f)
    assert updated is head
    changed_factor = native_metric_chol(f, head)
    assert changed_factor is not factor
    torch.testing.assert_close(changed_factor @ changed_factor.T, 1.21*(factor @ factor.T), atol=1e-8, rtol=2e-7)
    assert not calls
    # A suffix change does not invalidate the output head or gain geometry.
    with torch.no_grad():
        f._m.layers[0].mlp.down_proj.weight.add_(.01)
    assert _head_geometry(f) is head
    torch.testing.assert_close(native_metric_chol(f, head), changed_factor)
    with torch.no_grad():
        f._m.lm_head.weight.add_(.02*torch.randn_like(f._m.lm_head.weight))
    updated = _head_geometry(f)
    assert updated is not head and len(calls) == 1
    torch.testing.assert_close(head.a, old_a)
    f._m.output_scale *= 2
    scaled = _head_geometry(f)
    assert scaled is not updated and len(calls) == 2
    torch.testing.assert_close(scaled.a, 2*updated.a)
    # Same values, new parameter identity/storage: refresh the snapshot.
    f._m.lm_head.weight = torch.nn.Parameter(f._m.lm_head.weight.detach().clone(), requires_grad=False)
    assert _head_geometry(f) is not scaled and len(calls) == 3
    # Shared storage does not imply identical parameter layout.
    previous = _head_geometry(f)
    weight = f._m.lm_head.weight
    f._m.lm_head.weight = torch.nn.Parameter(weight.detach().reshape(8, 17).T, requires_grad=False)
    changed = _head_geometry(f)
    assert changed is not previous and len(calls) == 4
    weight = f._m.lm_head.weight.float()
    torch.testing.assert_close(changed.a, f._m.output_scale*(weight-weight.mean(0)))


def test_factorized_head_preserves_the_centered_snapshot():
    model = hf_model('llama').bfloat16()
    frame = Frame(model, TOK)
    frame._m.output_scale = .625
    weight = model.lm_head.weight
    expected = frame._m.output_scale * (weight.double() - frame._head_mean().double())
    head = _head_geometry(frame)
    x, c = expected[0], expected[:, 0]
    ids = [3, 1, 3]
    torch.testing.assert_close(head.read(x), expected @ x)
    torch.testing.assert_close(head.read(x, ids), expected[ids] @ x)
    torch.testing.assert_close(head.transpose(c), expected.T @ c)
    torch.testing.assert_close(head.r.T @ head.r, expected.T @ expected)
    with torch.no_grad():
        weight[0, 0].add_(.25)
    updated = _head_geometry(frame)
    assert updated is not head
    torch.testing.assert_close(head.rows(ids + [0]), expected[ids + [0]])
    assert not torch.equal(updated.rows([0]), expected[[0]])


def test_logits(frame, monkeypatch):
    """Readings match endpoint outputs and preserve label selection and determinism."""
    s = frame._states(TEXT)
    z = s.logits()
    assert z.shape == (L + 1, T, V)
    assert torch.allclose(z[L], _centred(logits(frame._m, s._xs[L][0])), atol=1e-5)
    assert torch.allclose(s.logits([PARIS, CITY]), z[..., [PARIS, CITY]], atol=1e-5)
    kl = kl_of(s)
    assert kl[L].max() < 1e-5 and kl[:, 0].max() < 1e-5 and kl[1:L, 1:].min() > 1e-6
    assert torch.equal(frame._states(TEXT).logits(), z)
    monkeypatch.setattr(S, "geometric_logits", lambda *args: pytest.fail("transported an empty label selection"))
    assert s.logits([]).shape == (L + 1, T, 0)


def test_logits_depend_on_the_state_alone(frame):
    """A state carried into another text has the same logits as in its own text; carried forward, it sees its new context."""
    other = "the river is located near the city of"
    a, b = frame._states(TEXT)[2], frame._states(other)[2]
    swapped = a + (b.vector - a.vector)
    assert torch.allclose(swapped[2].logits(), b.logits(), atol=1e-4)
    assert torch.allclose(swapped[L].vector, frame._states(other)[L].vector, atol=1e-4)
    last = a[-1] + (b.vector[-1] - a.vector[-1])
    assert torch.allclose(last[2, -1].logits(), b.logits()[-1], atol=1e-4)
    assert not torch.allclose(last[L, -1].logits(), frame._states(other)[L, -1].logits(), atol=1e-2)


def test_more_samples_converge(frame):
    """More integration points converge; the batching of positions does not change the logits or the gradients."""
    f = lf.Frame(frame._m)
    f.calibration = frame.calibration
    p = {M: torch.softmax(f.config(samples=M)._states(TEXT)[1].logits(), -1) for M in (16, 256)}
    ref = torch.softmax(f.config(samples=1024)._states(TEXT)[1].logits(), -1)
    assert float((p[256] - ref).abs().max()) < float((p[16] - ref).abs().max())
    small = lf.Frame(frame._m)
    small.calibration, small._rows = frame.calibration, 64  # one position at a time
    s, t = small._states(TEXT)[[1, 2]], f.config(samples=64)._states(TEXT)[[1, 2]]
    assert torch.allclose(s.logits(), t.logits(), atol=1e-5)
    assert torch.allclose(s[1].gradient([PARIS]), t[1].gradient([PARIS]), atol=1e-5)


def test_gradient_is_the_models(frame, monkeypatch):
    """True output gradients agree with finite differences without calibration."""
    s0 = frame._states(TEXT)
    d = s0[1, T - 1].gradient([PARIS, CITY])
    delta = torch.randn(frame._m.hidden_dim, generator=torch.Generator().manual_seed(3))
    measured = _slope(s0, 1, T - 1, delta, PARIS)
    assert abs(float(measured - d[0] @ delta)) < 2e-2 * abs(float(measured))
    x = s0._xs[L][0, T - 1].float().clone().requires_grad_(True)
    z = logits(frame._m, x)
    (own,) = torch.autograd.grad(z[PARIS] - z.mean(), x)
    assert torch.allclose(s0[L, T - 1].gradient([PARIS])[0], own, atol=1e-5)
    bare = lf.Frame(frame._m.hf, tokenizer())
    assert torch.allclose(bare._states(TEXT)[1, T - 1].gradient([PARIS]), d[:1], atol=1e-5)
    linear = torch.nn.functional.linear
    def without_full_head(input, weight, bias=None):
        if weight is frame._m.lm_head.weight:
            raise AssertionError('selected gradients must not evaluate the full vocabulary head')
        return linear(input, weight, bias)
    with monkeypatch.context() as selected:
        selected.setattr(torch.nn.functional, 'linear', without_full_head)
        torch.testing.assert_close(s0[1, T - 1].gradient([PARIS, CITY]), d)

    trace = frame.trace(TEXT, position=2)
    trace = (trace[2] + .01 * trace[2].vector).at(-1)
    labels = [PARIS, CITY]
    separate = torch.stack([trace[l].gradient(labels) for l in trace.layers])
    misses = []
    replay = S.Prefix.__call__
    def count(pre, k):
        if k not in pre.kv:
            misses.append(k)
        return replay(pre, k)
    monkeypatch.setattr(S.Prefix, "__call__", count)
    torch.testing.assert_close(trace.gradient(labels), separate, atol=0, rtol=0)
    assert misses == list(range(L))


def test_bases_compose_the_state(frame):
    """Reconstruction and projection use the same calibrated anchor."""
    s = frame._states(TEXT)[:, [1, T - 1]]
    B = s.basis(None)
    assert B.dtype == torch.float32
    B = B.double()
    h, c = s.vector.double(), s.logits().double()
    c = c - c.mean(-1, keepdim=True)
    assert B.shape == (L + 1, 2, V, frame._m.hidden_dim)
    assert torch.allclose((c[..., None] * B).sum(-2), h, atol=2e-7, rtol=2e-6)
    a = frame._m.output_scale * (frame._m.lm_head.weight.float() - frame._head_mean())
    decoder = a.double() * frame._m.final_norm.weight.detach().double()
    metric = decoder.T @ decoder
    gradients = s.gradient(list(range(V))).double()
    projection = torch.einsum('...vd,...d->...v', B, h @ metric)
    projection *= (c.square().sum(-1) / (h * (h @ metric)).sum(-1))[..., None]
    torch.testing.assert_close(projection, c, atol=2e-7, rtol=2e-6)
    for actual, x, reading, j in zip(B.flatten(0, 1), h.flatten(0, 1), c.flatten(0, 1), gradients.flatten(0, 1)):
        torch.testing.assert_close(actual, dense_basis(x, reading, j, metric), atol=3e-7, rtol=3e-4)


def test_bases_in_backward_chunks(frame, monkeypatch):
    """Splitting the live VJP batch preserves the label vectors."""
    import lexframe._state as S

    s = frame._states(TEXT)[[1, L], [1, 4, T - 1]]
    whole = s.basis(LABELS)
    monkeypatch.setattr(S, "OUT_ROWS", frame._m.hidden_dim)
    assert torch.allclose(s.basis(LABELS), whole, atol=1e-5 * float(whole.abs().max()))


def test_moving_a_state(frame):
    """Moves propagate through the model and compose in layer order."""
    s0 = frame._states(TEXT)
    s = s0[2]
    g = s.gradient([PARIS, LONDON])
    v = 2 * g[:, 0] - 2 * g[:, 1]
    moved = s + v
    assert moved.layers == list(range(L + 1)) and moved.positions == list(range(T)) and repr(moved).endswith("moved=True)")
    assert torch.allclose(moved[2].vector, s.vector + v, atol=1e-5) and torch.equal(moved[1].vector, s0[1].vector)
    X = s._xs[2].clone()
    X[0] = (X[0].float() + v).to(X.dtype)
    assert torch.allclose(moved[L, T - 1].logits(), _output(frame, s._xs, 2, X, T - 1), atol=1e-4)
    two = s0[[1, 3], -1] + torch.ones(2, frame._m.hidden_dim)
    assert torch.allclose(two[1, -1].vector, s0[1, -1].vector + 1, atol=1e-5)
    assert not torch.allclose(two[3, -1].vector, s0[3, -1].vector + 1, atol=1e-3)


def test_moves_below_a_moved_layer(frame):
    """Further moves preserve earlier interventions at every layer."""
    s = frame._states(TEXT)
    up = s[3, T - 1] + 0.1 * s[3, T - 1].vector
    kept = lambda a, b: torch.equal(a._moves[3], b._moves[3])  # noqa: E731
    delta = torch.randn(frame._m.hidden_dim, generator=torch.Generator().manual_seed(5))
    low, plain = up[1, T - 1] + 1e-3 * delta, s[1, T - 1] + 1e-3 * delta
    assert kept(low, up) and torch.allclose(low[3, T - 1].vector, plain[3, T - 1].vector + up._moves[3][0, T - 1], atol=1e-5)
    g = up[1, T - 1].gradient([PARIS])[0]  # the moved run's: it predicts the moved run's output
    measured = _slope(up, 1, T - 1, delta, PARIS)
    assert abs(float(measured - g @ delta)) < 2e-2 * abs(float(measured))
    assert not torch.allclose(g, s[1, T - 1].gradient([PARIS])[0], atol=1e-4)
    ch = {PARIS: 0.05}
    again = up[1, [T - 1]].steer(ch)
    assert kept(again, up) and float(_miss(up[1, [T - 1]], again, ch).max()) <= S.TOLERANCE + 1e-6
    cut = up[2, T - 1].ablate()
    assert kept(cut, up) and torch.allclose(cut[2, T - 1].vector, up[1, T - 1].vector, atol=1e-6)


def test_steer(frame, monkeypatch):
    """Steering reaches output targets and preserves earlier moves."""
    s0 = frame._states(TEXT)
    s = s0[2]
    ch = dict(zip(LABELS, [0.1, -0.1, 0.05]))
    tol = S.TOLERANCE
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        moved = s.steer(ch)
    assert float(_miss(s, moved, ch).max()) <= tol + 1e-6
    again = moved[3].steer({PARIS: 0.05})
    assert float(_miss(moved[3], again, {PARIS: 0.05}).max()) <= tol + 1e-6 and torch.equal(again[2].vector, moved[2].vector)
    one = s0[2, [T - 1]].steer({PARIS: 0.1})
    assert torch.equal(one._xs[2][0, : T - 1], s0._xs[2][0, : T - 1]) and not torch.equal(one._xs[2][0, -1], s0._xs[2][0, -1])
    far = {PARIS: 2.0, LONDON: -2.0}  # beyond the reach of a rotation in these random models
    with pytest.warns(UserWarning, match="largest relative error"):
        short = s0[3, [T - 1]].steer(far)
    assert tol < float(_miss(s0[3, [T - 1]], short, far).max()) < 1
    trace = frame.trace(TEXT, position=3)
    moved_trace = trace[2] + .001 * trace[2].vector
    for changes in ({}, {PARIS: 0.}):
        unchanged = moved_trace[1].steer(changes)
        assert unchanged.position == moved_trace.position
        assert unchanged.layers == moved_trace.layers
        torch.testing.assert_close(unchanged.vector, moved_trace.vector, rtol=0, atol=0)
        torch.testing.assert_close(unchanged[-1].logits(), moved_trace[-1].logits(), rtol=0, atol=0)
        torch.testing.assert_close((unchanged[3] + .001)[-1].logits(),
                                   (moved_trace[3] + .001)[-1].logits(), rtol=0, atol=0)
    def forbidden(*args, **kwargs):
        raise AssertionError('invalid changes must be rejected before solving')
    monkeypatch.setattr(S, '_steer_one', forbidden)
    for value in (float('nan'), float('inf'), -float('inf'), 1e100):
        with pytest.raises(ValueError, match='finite'):
            trace[2].steer({PARIS: value})


@pytest.mark.parametrize("position", [-1, 3])
def test_ablate(frame, position):
    """Ablation matches removing the preceding block or sublayer write."""
    m = frame._m
    hL, xs, mid = forward(m, m.ids(TEXT), mid=True)
    xs = xs + [hL]
    t = position % T
    s = frame._states(TEXT)
    for k in range(1, L + 1):
        for part in ("all", "attention", "mlp"):
            write = {"all": xs[k] - xs[k - 1], "attention": mid[k - 1] - xs[k - 1], "mlp": xs[k] - mid[k - 1]}[part]
            removed = s[k, t].ablate(part)
            X = xs[k].clone()
            X[0, t] -= write[0, t]
            assert torch.allclose(removed[k].vector, X[0].float(), atol=1e-5)
            assert torch.allclose(removed[L, t].logits(), _output(frame, xs, k, X, t), atol=1e-4)


def test_ablate_a_source(frame, monkeypatch):
    """Source ablation matches subtracting its attention contribution."""
    m = frame._m
    ids = m.ids(TEXT)
    s = frame._states(TEXT)
    k, tpos = 1, T - 1
    for p in (0, 3, tpos):
        got = s[k + 1, tpos].ablate(source=p)[k + 1].vector[-1]
        u_in, a_out = {}, {}
        forward(m, ids, on_attention=lambda l, u, a: (u_in.__setitem__(l, u[0]), a_out.__setitem__(l, a[0, tpos])) if l == k else None)
        C = _ablate.sources(m, k, u_in[k], tpos, a_out[k].float())[0]

        def hook(module, args, out, p=p):
            o = (out[0] if isinstance(out, tuple) else out).clone()
            o[0, tpos] = (o[0, tpos].float() - C[p]).to(o.dtype)
            return (o, *out[1:]) if isinstance(out, tuple) else o

        handle = m.layers[k].self_attn.register_forward_hook(hook)
        try:
            want = forward(m, ids)[1][k + 1][0, tpos].float()
        finally:
            handle.remove()
        assert torch.allclose(got, want, atol=1e-4)
        negative = s[k + 1, tpos].ablate(source=p - tpos - 1)[k + 1].vector[-1]
        torch.testing.assert_close(negative, got)
    state = frame.trace(TEXT, position=3)[k + 1]
    for source in (-4, -1):
        torch.testing.assert_close(state.ablate(source=source).vector, state.ablate(source=source + 4).vector)
    def forbidden(*args, **kwargs):
        raise AssertionError('invalid source indices must be rejected before computing sublayers')
    monkeypatch.setattr(_ablate, '_parts', forbidden)
    for source in (1.5, True):
        with pytest.raises(TypeError, match='integer'):
            state.ablate(source=source)
    for source in (-5, -8, 4):
        with pytest.raises(ValueError, match='source'):
            state.ablate(source=source)


def test_public_refusals(frame, kind):
    bare = lf.Frame(hf_model(kind), tokenizer()).trace(TEXT)
    for call in (lambda: bare[2].logits(), lambda: bare[2].basis([PARIS])):
        with pytest.raises(RuntimeError, match='calibrate'):
            call()
    assert bare[-1].basis([PARIS]).shape == (1, frame._m.hidden_dim)  # the output layer needs no calibration
    assert bare[2].ablate()[-1].logits().shape == (V,)
    trace = frame.trace(TEXT)
    for call in (lambda: frame.trace([TEXT, TEXT]), lambda: trace[2].logits(['paris london']),
                 lambda: trace[0].ablate(), lambda: trace[1].ablate('block'),
                 lambda: trace[2].ablate('mlp', source=0)):  # fmt: skip
        with pytest.raises(ValueError):
            call()
    with pytest.raises(ValueError, match='too short'):
        lf.Frame(hf_model(kind), tokenizer()).config(cache=None, length=200, progress=False).calibrate(['paris london'])


def test_config(frame):
    f = lf.Frame(frame._m)
    assert f._settings == {"samples": 64, "size": 1024, "length": 256, "cache": "", "progress": True}
    assert f.config(samples=32, size=8, length=64, cache=None, progress=False) is f
    assert f._settings == {"samples": 32, "size": 8, "length": 64, "cache": None, "progress": False}
    for bad in ({"samples": 0}, {"samples": 2.5}, {"size": 1}, {"length": 1}):
        with pytest.raises(ValueError):
            f.config(**bad)


def test_public_api():
    from lexframe._frame import State, Trace
    public = lambda cls: {n for base in cls.__mro__ for n in vars(base) if not n.startswith('_')}  # noqa: E731
    assert set(lf.__all__) == {'Frame', '__version__'}
    assert public(lf.Frame) == {'num_layers', 'config', 'calibrate', 'trace'}
    readings = {'position', 'vector', 'logits', 'basis', 'gradient'}
    assert public(Trace) == readings | {'layers', 'at'}
    assert public(State) == readings | {'layer', 'compose', 'project', 'steer', 'ablate'}


def test_public_trace_state_selection_and_moves(frame, monkeypatch):
    import lexframe._frame as module
    from lexframe._frame import State, Trace
    for position in (-1, 2):
        trace = frame.trace(TEXT, position=position)
        raw = frame._states(TEXT)
        resolved = T-1 if position == -1 else position
        assert isinstance(trace, Trace) and trace.position == resolved
        assert trace.vector.shape == (L+1, frame._m.hidden_dim)
        assert trace.logits([]).shape == (L+1, 0)
        assert trace.gradient([]).shape == (L+1, 0, frame._m.hidden_dim)
        torch.testing.assert_close(trace.logits(), raw[:, position].logits())
        chosen = trace[[1, 3]]
        assert chosen.layers == [1, 3] and chosen.position == resolved
        state = trace[2]
        assert isinstance(state, State) and state.layer == 2 and state.position == resolved
        assert state.vector.shape == (frame._m.hidden_dim,)
        torch.testing.assert_close(state.logits(), raw[2,position].logits())
        torch.testing.assert_close(state.gradient(LABELS), raw[2,position].gradient(LABELS))
        torch.testing.assert_close(state.basis(LABELS), raw[2,position].basis(LABELS))
        torch.testing.assert_close(state.compose(state.logits()), state.vector, atol=2e-6, rtol=3e-4)
        torch.testing.assert_close(state.project(state.vector), state.logits(), atol=2e-6, rtol=3e-4)
        delta = .001*torch.randn_like(state.vector)
        for moved, expected in ((state+delta, raw[2,position]+delta),
                                (state-delta, raw[2,position]-delta),
                                (state.ablate('mlp'), raw[2,position].ablate('mlp')),
                                (state.steer({PARIS:.05}), raw[2,position].steer({PARIS:.05}))):
            assert isinstance(moved, Trace) and moved.position == resolved
            assert moved.layers == list(range(L+1))
            torch.testing.assert_close(moved[-1].logits(), expected[-1,position].logits())
        torch.testing.assert_close(((state+delta)[1]+delta)[-1].logits(),
                                   ((raw[2,position]+delta)[1,position]+delta)[-1,position].logits())
        def forbidden(*args, **kwargs):
            raise AssertionError('selecting a position must reuse the captured run')
        with monkeypatch.context() as shared:
            shared.setattr(module, 'forward', forbidden)
            for p in (0, -1):
                view = chosen.at(p)
                assert view.layers == chosen.layers
                assert view._selection._xs is trace._selection._xs
                torch.testing.assert_close(view.logits(), raw[[1, 3], p].logits())
                other = moved.at(p)
                assert other._selection._moves is moved._selection._moves
                torch.testing.assert_close(other[-1].logits(), expected[-1, p].logits())
        with pytest.raises(TypeError, match='layers only'): trace[2, -1]
        with pytest.raises(TypeError): state[0]
    torch.testing.assert_close(frame.trace(TEXT).logits(),frame.trace(TEXT,position=-1).logits())
    with pytest.raises(IndexError): frame.trace(TEXT,position=T)
    with pytest.raises(TypeError): frame.trace(TEXT,position=[1,2])
    with pytest.raises(IndexError): trace[[]]
    with pytest.raises(IndexError): trace[[3,1]]
    with pytest.raises(IndexError): trace.at(T)
    with pytest.raises(TypeError): trace.at([1, 2])


def tiny_selection(rank_deficient=False):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(821)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=17, hidden_size=8,
        intermediate_size=16, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=2, max_position_embeddings=32)).float().eval()
    if rank_deficient:
        with torch.no_grad():
            model.lm_head.weight[:, -1] = 0
    f = lf.Frame(model)
    return f._states(torch.tensor([[1, 2, 3, 4]]))[-1, -1]


def test_unsupported_output_geometry_is_explicitly_rejected():
    from conftest import COMMON
    from transformers import Gemma2Config, Gemma2ForCausalLM

    nonlinear = Gemma2ForCausalLM(Gemma2Config(**COMMON, head_dim=16, final_logit_softcapping=.05))
    with pytest.raises(NotImplementedError, match='linear output head'):
        lf.Frame(nonlinear, tokenizer())
    assert nonlinear.training

    state = tiny_selection(rank_deficient=True)
    with pytest.raises(ValueError, match='full-column-rank centred head'):
        state.basis([1, 4])
    # Reading and true derivatives remain usable independently of the frame.
    assert torch.isfinite(state.logits()).all()
    assert torch.isfinite(state.gradient([1, 4])).all()


def test_selected_vjp_matches_full_basis_and_reuses_prefix(frame, monkeypatch):
    trace = frame.trace(TEXT, position=1)
    moved = trace[2] + torch.linspace(-.001, .001, trace[2].vector.numel())
    selection = moved[[1, 2, frame.num_layers]]
    labels = [5, 2, 5]
    original_prefix, calls = S.Prefix, []
    def counted_prefix(*args, **kwargs):
        calls.append(1)
        return original_prefix(*args, **kwargs)
    monkeypatch.setattr(S, 'Prefix', counted_prefix)
    dense = selection.basis(None)[..., labels, :]
    assert len(calls) == 1
    calls.clear()
    def forbidden(*args, **kwargs):
        raise AssertionError('a few labels must not form the full transport Jacobian')
    monkeypatch.setattr(S, 'jacobians', forbidden)
    actual = selection.basis(labels)
    assert len(calls) == 1
    torch.testing.assert_close(actual, dense, atol=2e-7, rtol=2e-4)
    torch.testing.assert_close(actual[..., 0, :], actual[..., 2, :], atol=1e-12, rtol=1e-12)


@pytest.fixture
def model_state():
    return Frame(hf_model("llama", seed=1703), tokenizer()).trace(TEXT)


def test_state_operators_match_basis_after_existing_moves(frame, monkeypatch):
    trace = frame.trace(TEXT)
    moved = trace[2] + torch.linspace(-.01, .01, trace[2].vector.numel())
    state = moved[1]
    ids = [3, 9, 3]
    b = state.basis(ids).double()
    head = _head_geometry(frame); chol = native_metric_chol(frame, head)
    x = state.vector.double(); c = state.logits().double(); c -= c.mean()
    h = torch.randn(2, 3, len(x), dtype=torch.float64, requires_grad=True)
    expected = (h @ chol @ chol.T @ b.T) * (c @ c)/(x @ chol @ chol.T @ x)
    def forbidden(*args, **kwargs):
        raise AssertionError('compose/project must not materialize the full transport or basis')
    monkeypatch.setattr(S, 'jacobians', forbidden)
    monkeypatch.setattr(type(state), 'basis', forbidden)
    actual = state.project(h, ids)
    torch.testing.assert_close(actual.double(), expected, atol=2e-5, rtol=3e-4)
    derivative = torch.autograd.grad(actual.sum(), h)[0]
    expected_derivative = torch.autograd.grad(expected.sum(), h)[0]
    torch.testing.assert_close(derivative, expected_derivative, atol=2e-5, rtol=3e-4)
    torch.testing.assert_close(state.compose(state.logits()), state.vector, atol=2e-6, rtol=3e-4)
    torch.testing.assert_close(state.project(state.vector), state.logits(), atol=2e-6, rtol=3e-4)
    torch.testing.assert_close(state.compose({3: 1.}), b[0].float(), atol=2e-6, rtol=3e-4)
    weight = torch.tensor(.7, requires_grad=True)
    derivative = torch.autograd.grad(state.compose({3: weight}).sum(), weight)[0]
    torch.testing.assert_close(derivative, b[0].sum().float(), atol=2e-5, rtol=3e-4)
    # Contributions use one anchored linear map, not separate moved readings.
    h = h.detach().float()
    torch.testing.assert_close(state.project(h[0] + h[1]), state.project(h[0]) + state.project(h[1]), atol=2e-5, rtol=3e-4)


def test_operator_inputs_and_batches(model_state):
    state = model_state[-1]
    ids = tokenizer().convert_tokens_to_ids(['paris', 'london', 'paris'])
    labels = ['paris', ids[1], 'paris']
    h = torch.randn(2, 3, len(state.vector))
    torch.testing.assert_close(state.project(h, labels), state.project(h)[..., ids])
    for value, labels, shape in ((h.clone(), [], (2, 3, 0)), (h[:0].clone(), None, (0, 3, V))):
        value.requires_grad_(True)
        result = state.project(value, labels)
        assert result.shape == shape
        torch.testing.assert_close(torch.autograd.grad(result.sum(), value)[0], torch.zeros_like(value))
    empty = torch.empty(0, V, requires_grad=True)
    result = state.compose(empty)
    assert result.shape == (0, len(state.vector))
    torch.testing.assert_close(torch.autograd.grad(result.sum(), empty)[0], torch.zeros_like(empty))
    first, second = tokenizer().convert_tokens_to_ids(['paris', 'london'])
    a = torch.zeros(V); a[first] = 1.; a[second] = -.7
    sparse = {'paris': .4, first: .6, 'london': -.7}
    torch.testing.assert_close(state.compose(sparse), state.compose(a))
    torch.testing.assert_close(state.compose(torch.stack([a, -2*a])), torch.stack([state.compose(a), -2*state.compose(a)]))
    torch.testing.assert_close(state.compose(a), a @ state.basis(None), atol=2e-6, rtol=3e-4)
    assert state.compose(a).dtype == state.project(state.vector).dtype == torch.float32
    torch.testing.assert_close(state.compose({}), torch.zeros_like(state.vector))
    weights = torch.tensor([.4, .6, -.7], requires_grad=True)
    vectors = state.basis([first, first, second])
    weighted = {'paris': weights[0], first: weights[1], 'london': weights[2]}
    torch.testing.assert_close(state.compose(weighted), weights @ vectors, atol=2e-6, rtol=3e-4)
    derivative = torch.autograd.grad(state.compose(weighted).sum(), weights)[0]
    torch.testing.assert_close(derivative, vectors.sum(-1), atol=2e-6, rtol=3e-4)
    with torch.no_grad():
        torch.testing.assert_close(state.project(state.vector), state.logits(), atol=2e-6, rtol=3e-4)
        torch.testing.assert_close(state.compose(a), a @ state.basis(None), atol=2e-6, rtol=3e-4)


def test_operator_input_and_calibration_requirements(model_state):
    state = model_state[-1]
    for bad in (torch.ones(3), torch.tensor(float('nan'))):
        with pytest.raises(ValueError, match='coefficients'):
            state.compose(bad)
    with pytest.raises(ValueError, match='finite'):
        state.compose({1: float('nan')})
    with pytest.raises(ValueError, match='scalar'):
        state.compose({1: torch.ones(2)})
    with pytest.raises(ValueError, match='outside'):
        state.compose({V: 1.})
    with pytest.raises(ValueError, match='hidden'):
        state.project(torch.ones(3))
    with pytest.raises(ValueError, match='finite'):
        state.project(torch.full_like(state.vector, float('nan')))
    middle = model_state[2]
    for call in (lambda: middle.compose({3: 1.}), lambda: middle.project(middle.vector)):
        with pytest.raises(RuntimeError, match='calibrate'):
            call()
    assert torch.isfinite(middle.gradient([3, 9])).all()


@pytest.mark.parametrize('norm', ['rms', 'rms_no_affine', 'layer', 'layer_no_affine', 'identity'])
def test_state_operators_and_gradient_use_actual_final_normalization(norm):
    model = hf_model('llama', seed=1704)
    width = model.config.hidden_size
    if norm == 'rms_no_affine':
        model.model.norm = torch.nn.RMSNorm(width, eps=.03, elementwise_affine=False)
    elif norm.startswith('layer'):
        model.model.norm = torch.nn.LayerNorm(width, eps=.03, elementwise_affine=norm == 'layer')
        if norm == 'layer':
            with torch.no_grad():
                model.model.norm.weight.copy_(torch.linspace(.6, 1.8, width))
                model.model.norm.bias.copy_(torch.linspace(-.2, .3, width))
    elif norm == 'identity':
        model.model.norm = torch.nn.Identity()
    model.lm_head.bias = torch.nn.Parameter(torch.linspace(-.1, .2, V))
    state = Frame(model, tokenizer()).trace(TEXT)[-1]
    x = state.vector.detach().clone()
    raw = lambda h: model.lm_head(model.model.norm(h))
    output = lambda h: raw(h) - raw(h).mean()
    J = torch.autograd.functional.jacobian(output, x)
    ids = [4, 8, 4]
    torch.testing.assert_close(state.gradient(ids), J[ids], atol=2e-6, rtol=2e-5)
    b = state.basis(ids)
    torch.testing.assert_close(state.compose({4: 1.}), b[0], atol=3e-7, rtol=3e-4)
    head = _head_geometry(state._selection._frame); chol = native_metric_chol(state._selection._frame, head)
    c = state.logits().double(); c -= c.mean()
    H = chol @ chol.T
    full = state.basis(None)
    torch.testing.assert_close(full.double(), dense_basis(x, c, J, H), atol=3e-7, rtol=4e-4)
    torch.testing.assert_close(full.double().T @ c, x.double(), atol=2e-8, rtol=2e-7)
    torch.testing.assert_close(b, full[ids], atol=3e-7, rtol=4e-4)
    if norm == 'rms_no_affine':
        torch.testing.assert_close(H, head.a.double().T @ head.a.double())
    expected = (b.double() @ H @ x.double()) * (c @ c)/(x.double() @ H @ x.double())
    torch.testing.assert_close(state.project(x, ids).double(), expected, atol=2e-6, rtol=3e-4)
    delta = state.compose({4: 1., 8: -1.})
    epsilon = 2e-4 / float(delta.norm())
    difference = (output(x + epsilon*delta) - output(x - epsilon*delta)) / (2*epsilon)
    torch.testing.assert_close(difference[ids], state.gradient(ids) @ delta, atol=3e-3, rtol=3e-3)


def test_final_layernorm_does_not_hide_intermediate_means():
    # Earlier RMSNorm branches make native mean shifts observable.
    from transformers import LlamaConfig,LlamaForCausalLM
    torch.manual_seed(1702)
    cfg = LlamaConfig(vocab_size=19,hidden_size=8,intermediate_size=16,
        num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=2,max_position_embeddings=32)
    model = LlamaForCausalLM(cfg).float().eval()
    model.model.norm = torch.nn.LayerNorm(8,eps=.003)
    with torch.no_grad():
        model.model.norm.weight.copy_(torch.linspace(.4,1.5,8))
        model.model.norm.bias.copy_(torch.linspace(-.3,.2,8))
    model.lm_head.bias = torch.nn.Parameter(torch.linspace(-.1,.2,19))
    f = Frame(model).config(size=4,length=12,samples=4,cache=None,progress=False)
    f.calibrate([torch.randint(0,19,(4,12))])
    trace = f.trace(torch.tensor([[1,2,3,4]]))
    gradient = trace[1].gradient(list(range(19))).double()
    assert (gradient@torch.ones(8,dtype=gradient.dtype)).norm()>1e-3
    # Intermediate bases retain the observable native mean direction.
    for layer in (0,1,2):
        state=trace[layer]
        reading=state.logits().double(); reading-=reading.mean()
        all_basis=state.basis(None)
        torch.testing.assert_close(all_basis.double().T@reading,state.vector.double(),atol=2e-9,rtol=2e-7)
        torch.testing.assert_close(state.basis([1,4]),all_basis[[1,4]],atol=3e-7,rtol=4e-4)


def test_empty_labels_and_strict_indices(model_state):
    import numpy as np
    state = model_state[-1]
    d = state.vector.numel()
    for view, prefix in ((state, ()), (model_state[-1:], (1,))):
        assert view.logits([]).shape == prefix + (0,)
        assert view.gradient([]).shape == prefix + (0, d)
        assert view.basis([]).shape == prefix + (0, d)
        for result in (view.logits([]), view.gradient([])):
            assert result.dtype == torch.float32
    methods = (state.logits, state.gradient, state.basis, lambda ids: state.project(state.vector, ids))
    for value in (-1, V):
        for method in methods:
            with pytest.raises(ValueError, match='outside'):
                method([value])
    for value in (3.9, True, np.bool_(True), torch.tensor(3.), torch.tensor(True)):
        for method in methods:
            with pytest.raises(TypeError):
                method([value])
        with pytest.raises(TypeError):
            model_state[[value]]
    for value in (True, torch.tensor(1.)):
        with pytest.raises(TypeError):
            model_state[value]
    for label in (np.int64(3), torch.tensor(3)):
        torch.testing.assert_close(state.logits([label]), state.logits([3]))
    assert model_state[torch.tensor(-1)].layer == model_state.layers[-1]
    assert model_state[[1]][0].layer == 1
    assert model_state[[1]].vector.shape == (1, d)
