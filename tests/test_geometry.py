"""Independent optimization, derivative and endpoint checks of the native basis."""
import pytest
import torch

from lexframe import Frame
from lexframe import _state
from lexframe._basis import (
    HeadGeometry, NativeValueGeometry, _fixed_jvp, _gradient_anchor, _write_basis, gradient_coordinates, gradient_from_coordinates,
    gradient_responses, norm_reference_chol,
)
from conftest import TEXT, dense_basis, hf_model, tokenizer


def basis_rows(x, c, head, transport, chol):
    geometry = NativeValueGeometry(x, c, chol)
    out = geometry.x.new_empty((head.vocabulary, len(x)))
    return _write_basis(out, geometry, head, transport)


def setup(seed=161):
    torch.manual_seed(seed)
    a = torch.randn(31, 6, dtype=torch.float64); a -= a.mean(0)
    x = torch.randn(6, dtype=a.dtype)
    c = torch.randn(31, dtype=a.dtype); c -= c.mean()
    transport = torch.randn(6, 6, dtype=a.dtype)
    return a, x, c, transport, HeadGeometry(a, chunk_size=7)


def test_fixed_factors_are_shared_and_domain_is_explicit():
    a = torch.tensor([[1., 0.], [0., 1.], [-1., -1.]], dtype=torch.float64)
    head = HeadGeometry(a.requires_grad_(True), chunk_size=1)
    assert not head.a.requires_grad and not head.r.requires_grad
    torch.testing.assert_close(head.r.T @ head.r, a.T @ a)
    with pytest.raises(ValueError, match='finite'):
        HeadGeometry(a * float('nan'))
    # Full column rank can be lost when forming the Gram matrix in float32.
    u = torch.tensor([1., -1., 1., -1.])
    v = torch.tensor([1., 1., -1., -1.])
    ill = torch.stack([u, u + 1e-4*v], dim=1)
    assert torch.linalg.cholesky_ex(ill.T @ ill).info != 0
    robust = HeadGeometry(ill)
    torch.testing.assert_close(robust.r.T @ robust.r, ill.double().T @ ill.double())
    x, c = torch.tensor([1., 2.], dtype=a.dtype), torch.tensor([1., -1., 0.], dtype=a.dtype)
    factor = head.r.T
    first = NativeValueGeometry(x, c, factor)
    second = NativeValueGeometry(2*x, c, factor)
    assert first.chol is factor and second.chol is factor
    torch.testing.assert_close(x, torch.tensor([1., 2.], dtype=a.dtype))
    torch.testing.assert_close(c, torch.tensor([1., -1., 0.], dtype=a.dtype))
    for bad_x, bad_c in ((x, torch.zeros_like(c)), (torch.zeros_like(x), c)):
        with pytest.raises(ValueError, match='nonzero'):
            NativeValueGeometry(bad_x, bad_c, factor)
    with pytest.raises(ValueError, match='finite'):
        NativeValueGeometry(x, c * float('nan'), factor)
    with pytest.raises(ValueError, match='zero norm gain'):
        norm_reference_chol(factor, torch.zeros_like(x))


def test_value_basis_matches_independent_kkt():
    torch.manual_seed(911)
    v, d = 9, 3
    j = torch.randn(v, d, dtype=torch.float64); j -= j.mean(0)
    x = torch.randn(d, dtype=j.dtype)
    c = torch.randn(v, dtype=j.dtype); c -= c.mean()
    m = j.T @ j + torch.eye(d, dtype=j.dtype)
    b = basis_rows(x, c, HeadGeometry(j), torch.eye(d, dtype=j.dtype), torch.linalg.cholesky(m))
    alpha = (x @ m @ x)/(c @ c)
    dual = alpha * torch.linalg.solve(m, j.T).T
    rows, rhs = [], []
    for k in range(d):
        row = torch.zeros(v, d, dtype=j.dtype); row[:, k] = c
        rows.append(row.flatten()); rhs.append(x[k])
    for i in range(v):
        row = torch.zeros(v, d, dtype=j.dtype); row[i] = m @ x
        rows.append(row.flatten()); rhs.append(alpha * c[i])
    a = torch.stack(rows); rhs = torch.stack(rhs)
    h = torch.kron(torch.eye(v, dtype=j.dtype), m)
    kkt = torch.cat((torch.cat((h, a.T), 1),
                     torch.cat((a, torch.zeros(len(rhs), len(rhs), dtype=j.dtype)), 1)), 0)
    sol = torch.linalg.pinv(kkt) @ torch.cat((h @ dual.flatten(), rhs))
    torch.testing.assert_close(b, sol[:v*d].reshape(v, d), atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(b, dense_basis(x, c, j, m), atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(b.T @ c, x, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(b @ (m @ x) / alpha, c, atol=1e-10, rtol=1e-10)
    reading = b @ m / alpha
    q = torch.eye(d, dtype=j.dtype) - torch.outer(x, m @ x)/(x @ m @ x)
    r = torch.eye(v, dtype=j.dtype) - torch.outer(c, c)/(c @ c)
    torch.testing.assert_close(r @ reading @ q, r @ j @ q, atol=1e-10, rtol=1e-10)
    correction = torch.outer(j @ x - c, m @ x)/(x @ m @ x) + torch.outer(c, c @ j @ q)/(c @ c)
    torch.testing.assert_close(reading + correction, j, atol=1e-10, rtol=1e-10)


def test_coordinate_covariance_and_label_permutation():
    a, x, c, transport, head = setup(162)
    h = a.T @ a
    b = basis_rows(x, c, head, transport, head.r.T)
    transform = torch.randn(6, 6, dtype=a.dtype) + 3 * torch.eye(6, dtype=a.dtype)
    inv = torch.linalg.inv(transform)
    changed = basis_rows(transform @ x, c, head, transport @ inv, torch.linalg.cholesky(inv.T @ h @ inv))
    torch.testing.assert_close(changed, b @ transform.T, atol=1e-9, rtol=1e-9)
    order = torch.randperm(len(c))
    permuted = basis_rows(x, c[order], HeadGeometry(a[order]), transport, head.r.T)
    torch.testing.assert_close(permuted, b[order], atol=1e-10, rtol=1e-10)


def test_block_writer_uses_one_solve_without_overwriting_inputs(monkeypatch):
    a, x, c, transport, head = setup(164)
    original = a.clone()
    geometry = NativeValueGeometry(x, c, head.r.T)
    solve = torch.cholesky_solve
    right_hand_sides = []
    def tracked(rhs, factor):
        right_hand_sides.append(rhs.shape[-1])
        return solve(rhs, factor)
    monkeypatch.setattr(torch, 'cholesky_solve', tracked)
    for current in (transport, torch.zeros_like(transport)):
        oracle = dense_basis(x, c, a @ current, a.T @ a)
        storage = torch.full((2*len(c), len(x)), float('nan'), dtype=x.dtype)
        output = storage[::2]
        assert _write_basis(output, geometry, head, current) is output
        torch.testing.assert_close(output, oracle, atol=1e-11, rtol=1e-11)
        assert torch.isnan(storage[1::2]).all()
        labels = [3, 1, 3, 4, 7, 6, 2]
        subset = torch.empty(len(labels), len(x), dtype=x.dtype)
        _write_basis(subset, geometry, head, current, labels)
        torch.testing.assert_close(subset, oracle[labels], atol=1e-11, rtol=1e-11)
    assert right_hand_sides == [head.hidden]*4
    torch.testing.assert_close(output, torch.outer(c, x)/(c@c), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(a, original, atol=0., rtol=0.)


@pytest.mark.parametrize('epsilon', [0., 1e-6, .1])
def test_native_rms_endpoint_and_normalization_differential(epsilon):
    a, x, _, _, head = setup()
    gain = torch.tensor([.7, -1., 2., .2, 1.3, -.6], dtype=a.dtype)
    radius = (x.square().mean() + epsilon).sqrt()
    dn = torch.diag(gain/radius) - torch.outer(gain*x, x)/(len(x)*radius**3)
    c = a @ (gain*x/radius)
    chol = norm_reference_chol(head.r.T, gain)
    b = basis_rows(x, c, head, dn, chol)
    pinv_rows = torch.linalg.pinv(a).T
    torch.testing.assert_close(b, radius * pinv_rows/gain, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(b*gain/radius, pinv_rows, atol=1e-11, rtol=1e-11)
    # Derivative push-forward is different from the frozen value map.
    assert not torch.allclose(b @ dn.T, pinv_rows, atol=1e-7)
    h = chol @ chol.T
    reading = (c@c)/(x@h@x) * b @ h
    delta = torch.randn(4, len(x), dtype=a.dtype)
    response = delta @ dn.T @ a.T
    correction = -(delta @ x)[:, None] * c / (len(x)*radius.square())
    torch.testing.assert_close(response - delta @ reading.T, correction, atol=1e-11, rtol=1e-11)


def test_geometric_gradient_coordinates_recover_native_covectors(frame):
    trace = frame.trace(TEXT)
    for state in (trace[2], trace[-1]):
        selected = state._selection
        ids = [5, 12, 18]
        gradients = state.gradient(ids).double()
        radial, angular = gradient_responses(selected, gradients)
        _, subset = gradient_responses(selected, gradients, ids)
        torch.testing.assert_close(subset, angular[:, ids], rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(radial, gradients @ state.vector.double())
        encoded_radial, coordinates = gradient_coordinates(selected, gradients)
        torch.testing.assert_close(encoded_radial, radial)
        _, chol, x = _gradient_anchor(selected)
        whitened = torch.linalg.solve_triangular(chol, gradients.T, upper=False)
        torch.testing.assert_close(coordinates @ coordinates.T + torch.outer(radial, radial),
                                   (x @ chol).square().sum() * (whitened.T @ whitened), rtol=2e-5, atol=2e-6)
        recovered = gradient_from_coordinates(selected, radial, coordinates)
        assert (recovered - gradients).norm() < 2e-4 * gradients.norm()
        roundtrip = gradient_coordinates(selected, recovered)
        for actual, expected in zip(roundtrip, (radial, coordinates), strict=True):
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        c = state.logits().double()
        c -= c.mean()
        n = c @ c
        expected = (radial[:, None] * c + angular - (angular @ c / n)[:, None] * c) / n
        torch.testing.assert_close(gradients @ state.basis().double().T, expected, rtol=2e-4, atol=4e-6)


def test_many_native_pushforwards_reuse_one_suffix(frame, monkeypatch):
    state = frame.trace(TEXT)[2]
    x = state.vector.double()
    writes = torch.stack((x, x.roll(1), x.roll(2))).requires_grad_()
    expected = torch.stack([_fixed_jvp(state._selection, row) for row in writes])
    columns = _state._columns
    calls = []

    def observe(*args, **kwargs):
        suffix = columns(*args, **kwargs)

        def run(value):
            calls.append(None)
            return suffix(value)

        return run

    monkeypatch.setattr(_state, '_columns', observe)
    actual = _fixed_jvp(state._selection, writes)
    assert len(calls) == 1
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for output in (actual, expected):
        assert output.requires_grad
    first, = torch.autograd.grad(actual.square().sum(), writes)
    second, = torch.autograd.grad(expected.square().sum(), writes)
    torch.testing.assert_close(first, second)


def test_native_gradient_after_precision_change():
    model = hf_model('llama').eval()
    frame = Frame(model, tokenizer())
    before = frame.trace(TEXT)[1].gradient([5, 12])
    model.to(dtype=torch.bfloat16)
    after = frame.trace(TEXT)[1].gradient([5, 12])
    ref = Frame(model, tokenizer()).trace(TEXT)[1].gradient([5, 12])
    assert torch.isfinite(before).all() and torch.isfinite(after).all()
    torch.testing.assert_close(after, ref, rtol=0, atol=0)
