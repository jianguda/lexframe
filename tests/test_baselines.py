import os

import pytest
import torch

from conftest import L, TEXT, TEXTS, V, hf_model, tokenizer
from lexframe import baselines as B
from lexframe._model import kl, logprobs

T = len(TEXT.split())
TOK = tokenizer()
PARIS, LONDON = (TOK.convert_tokens_to_ids(w) for w in ("paris", "london"))


def test_logit_lens(frame):
    lens = B.LogitLens(frame._m)
    s = lens.state(TEXT)
    states = frame._states(TEXT)
    z = s.logits()
    assert s.lens == "logit" and z.shape == (L + 1, T, V)
    torch.testing.assert_close(z[2].log_softmax(-1), logprobs(frame._m, states[2].vector))
    torch.testing.assert_close(z[L], states[L].logits())
    torch.testing.assert_close(s[L].logits([PARIS, LONDON]), z[L][:, [PARIS, LONDON]], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s[L].gradient([PARIS]), states[L].gradient([PARIS]), atol=1e-5, rtol=1e-5)
    assert s.logits([]).shape == (L+1, T, 0)
    assert s.gradient([]).shape == (L+1, T, 0, frame._m.hidden_dim)
    r = s.gradient([PARIS, LONDON])
    assert r.shape == (L + 1, T, 2, frame._m.hidden_dim) and torch.isfinite(r).all()
    assert not hasattr(s, "basis") and not hasattr(s, "steer")

    assert s[:, -1].positions == [T - 1]
    torch.testing.assert_close(s[:, -1].logits(), z[:, -1])
    assert s[:, [-1]].logits([PARIS]).shape == (L + 1, 1, 1)
    assert s[:, [-1]].gradient([PARIS]).shape == (L + 1, 1, 1, frame._m.hidden_dim)
    assert s[2].layers == [2] and torch.equal(s[2].vector, s.vector[2])
    assert s[2].logits([PARIS]).shape == (T, 1)
    with pytest.raises(ValueError, match="one text"):
        lens.state([TEXT, TEXT])


@pytest.mark.parametrize('lens_type', [B.LogitLens, B.JacobianLens])
def test_label_subsets_include_scaled_output_bias(lens_type):
    model = hf_model('granite')
    model.lm_head.bias = torch.nn.Parameter(torch.linspace(-1, 1, model.config.vocab_size))
    lens = lens_type(model, tokenizer())
    if isinstance(lens, B.JacobianLens):
        lens.jacobian = torch.eye(model.config.hidden_size).repeat(L, 1, 1)
    state = lens.state(TEXT)[:, -1]
    labels = [PARIS, LONDON, PARIS]
    torch.testing.assert_close(state.logits(labels), state.logits()[:, labels], atol=2e-6, rtol=2e-5)
    before = state.gradient(labels)
    with torch.no_grad():
        model.lm_head.bias.add_(torch.linspace(0, 2, model.config.vocab_size))
    torch.testing.assert_close(state.gradient(labels), before)


def test_jacobian_lens_matches_its_definition(frame):
    """Compare the Jacobian lens with finite differences."""
    m = frame._m
    ids = torch.tensor([[1] + [TOK.convert_tokens_to_ids(w) for w in TEXTS[0].split()[:19]]])
    valid = torch.arange(B.SKIP, ids.shape[1] - 1)
    J = B._jacobian(m, ids, valid, dim_batch=8)
    assert torch.allclose(J, B._jacobian(m, ids, valid, dim_batch=3), atol=1e-5)

    def last(layer, pos, delta):
        out = []

        def pre(_m, args, kwargs):
            x = (args[0] if args else kwargs["hidden_states"]).clone()
            x[0, pos] += delta
            return ((x, *args[1:]), kwargs) if args else (args, {**kwargs, "hidden_states": x})

        def capture(_module, _args, output):
            out.append(output[0] if isinstance(output, tuple) else output)

        with (torch.no_grad(), m.layers[layer].register_forward_pre_hook(pre, with_kwargs=True),
              m.layers[-1].register_forward_hook(capture)):
            m.backbone(input_ids=ids, use_cache=False)
        return out[0][0, valid].double().sum(0)

    for layer in (0, L - 1):
        eps = 1e-3
        for j in (0, 7):
            e = torch.zeros(m.hidden_dim)
            e[j] = eps
            col = torch.stack([(last(layer, int(s), e) - last(layer, int(s), -e)) / (2 * eps) for s in valid]).mean(0)
            assert torch.allclose(J[layer][:, j].double(), col, atol=2e-2, rtol=2e-2)


def test_jacobian_lens(frame, tmp_path, monkeypatch):
    m = frame._m
    monkeypatch.setenv("LEXFRAME_CACHE", str(tmp_path))
    with pytest.raises(RuntimeError, match="fit"):
        B.JacobianLens(m).state(TEXT)
    f = B.JacobianLens(m).fit(TEXTS, size=4)
    assert f.jacobian.shape == (L, m.hidden_dim, m.hidden_dim) and f.jacobian.dtype == torch.float16
    assert torch.isfinite(f.jacobian).all()  # J_0 included: the embedding is read too
    s = f.state(TEXT)
    z = s.logits()
    assert s.lens == "jacobian" and torch.isfinite(z).all()
    divergence = kl(logprobs(m, s[L].vector), z.log_softmax(-1))
    assert torch.isfinite(divergence).all() and divergence[L].abs().max() < 1e-5
    assert torch.isfinite(s.gradient([PARIS])).all()
    again = B.JacobianLens(m).fit(TEXTS, size=4)
    assert len(os.listdir(tmp_path)) == 1 and torch.equal(again.jacobian, f.jacobian)
    torch.testing.assert_close(again.state(TEXT).logits(), z)

    seqs = [s_[0] for s_ in B._sequences(m, TEXTS, limit=2)]
    one = B.JacobianLens(m).fit(seqs)
    joined = B.JacobianLens(m).fit([torch.cat(seqs)])
    assert len(os.listdir(tmp_path)) == 3 and not torch.equal(one.jacobian, joined.jacobian)
    monkeypatch.setenv("LEXFRAME_CACHE", str(tmp_path / "rows"))  # a fresh cache: the rows are fitted, not loaded
    rows = B.JacobianLens(m).fit([torch.stack(seqs)])
    assert len(os.listdir(tmp_path / "rows")) == 1 and torch.equal(rows.jacobian, one.jacobian)
