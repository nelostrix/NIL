"""Functional VJPs and Jacobians through NIL's public native entry points."""

import gc
import math
import shutil
import sys
import weakref

import pytest

from nil import native as n
from nil._native_tensor import unpack


def _flat(tensor):
    return unpack(tensor.data)[1]


def test_reverse_and_forward_jacobians_match_torch_and_vjp():
    torch = pytest.importorskip('torch')
    left = n.Tensor([[.2, .4], [-.7, .5]], requires_grad=True)
    right = n.Tensor([[.8, -.3]], requires_grad=True)
    left.backward([[1., 2.], [3., 4.]])
    right.backward([[4., 5.]])
    existing = left.grad, right.grad
    calls = []

    def native_model(a, b):
        calls.append(a.shape)
        return (a * b).sum(axis=-1).tanh()

    reference_inputs = tuple(torch.tensor(tensor.tolist(), dtype=torch.float64) for tensor in (left, right))
    reference = torch.func.jacrev(lambda a, b: (a * b).sum(dim=-1).tanh(), argnums=(0, 1))(
        *reference_inputs)
    for mode, count in (('reverse', 1), ('forward', 6)):
        calls.clear()
        value, blocks = n.jacobian(native_model, (left, right), mode=mode)
        assert len(calls) == count
        assert value.shape == (2,) and not value.requires_grad
        for block, expected in zip(blocks, reference):
            assert block.shape == tuple(expected.shape) and not block.requires_grad
            assert _flat(block) == pytest.approx(expected.flatten().tolist(), rel=1e-12, abs=1e-12)
        assert (left.grad, right.grad) == existing

    calls.clear()
    _, gradients = n.vjp(native_model, (left, right), [2., -3.])
    assert len(calls) == 1
    for gradient, block, primal in zip(gradients, reference, (left, right)):
        assert gradient.shape == primal.shape and not gradient.requires_grad
        expected = (2 * block[0] - 3 * block[1]).flatten().tolist()
        assert _flat(gradient) == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert (left.grad, right.grad) == existing


def test_captured_trainable_tensor_is_frozen_and_does_not_run_its_vjp():
    held = n.Tensor(1e-200, shape=(), requires_grad=True)
    source = n.Tensor(1., shape=(), requires_grad=True)
    held.backward(2.)
    # Its denominator derivative would overflow if the captured tensor
    # were included in the reverse transform's differentiable inputs.
    value, (gradient,) = n.vjp(lambda active: active / held, (source,), 1.)
    assert value.item() == gradient.item() == 1e200
    assert held.grad == 2. and source.grad is None

    captured = held * 2
    held.assign(2e-200)
    _, (gradient,) = n.vjp(lambda active: active + captured, (source,), 3.)
    assert gradient.item() == 3. and held.grad == 2.


@pytest.mark.parametrize('mode', ['reverse', 'forward'])
def test_positional_aliases_and_explicitly_disconnected_inputs(mode):
    x = n.Tensor(2., shape=())
    unused = n.Tensor([3., 4.], shape=(2,))
    value, blocks = n.jacobian(lambda a, b, c: a * a + b + c.detach().sum(),
                               (x, x, unused), mode=mode)
    assert value.item() == 13.
    assert blocks[0].shape == () and blocks[0].item() == 4.
    assert blocks[1].shape == () and blocks[1].item() == 1.
    assert blocks[2].data == (0., 0.)


def test_vjp_differentiates_sparse_values_and_keeps_dense_capture_frozen():
    values = n.Tensor([1., 2., 3.], shape=(3,))
    dense = n.Tensor([[4.], [5.]], requires_grad=True)
    dense.backward([[1.], [-1.]])

    def multiply(x):
        return n.SparseCOO([(0, 1), (0, 1), (1, 0)], x, (2, 2)).to_csr() @ dense

    result, (gradient,) = n.vjp(multiply, (values,), [[2.], [3.]])
    assert result.data == ((15.,), (12.,))
    assert gradient.data == (10., 10., 12.)
    assert dense.grad == ((1.,), (-1.,))


@pytest.mark.skipif(sys.platform not in ('linux', 'darwin') or not (shutil.which('cc') or shutil.which('clang')),
                    reason='requires supported native C compiler')
def test_functional_reverse_uses_explicit_c_matmul_without_captured_pullback(tmp_path):
    kernel = n.load_cpu_kernel(n.build_cpu_kernel(tmp_path / 'kernel'))
    frozen = n.Tensor([[0.]], requires_grad=True)
    x = n.Tensor([[1e308]], requires_grad=True)
    _, (gradient,) = n.vjp(lambda a: a.matmul(frozen, kernel=kernel), (x,), 2.)
    assert gradient.data == ((0.,),) and frozen.grad is None


def test_reverse_custom_operator_requires_no_forward_rule_or_registration():
    def legacy(x):
        return n.custom_vjp(x, forward=lambda y: y**3,
                            pullback=lambda g, inputs, output: (g * 3 * inputs[0]**2,))

    x = n.Tensor(2., shape=())
    output, (reverse,) = n.jacobian(legacy, (x,))
    assert (output.item(), reverse.item()) == (8., 12.)
    with pytest.raises(NotImplementedError, match='needs a pushforward'):
        n.jacobian(legacy, (x,), mode='forward')


def test_flatten_preserves_defined_order_for_high_rank_and_ordinary_blocks():
    x = n.Tensor([2., 3.], shape=(1, 1, 1, 1, 2))
    with pytest.raises(ValueError, match='flatten=True'):
        n.jacobian(lambda a: a**2, (x,))
    for mode in ('reverse', 'forward'):
        _, (block,) = n.jacobian(lambda a: a**2, (x,), mode=mode, flatten=True)
        assert block.shape == (2, 2) and block.data == ((4., 0.), (0., 6.))


@pytest.mark.parametrize('mode', ['reverse', 'forward'])
def test_jacobian_budget_is_checked_before_materializing_more_rows_or_columns(mode):
    calls = []
    x = n.Tensor([0.] * 320, shape=(320,))

    def identity(value):
        calls.append(value.shape)
        return value

    with pytest.raises(ValueError, match='total output budget'):
        n.jacobian(identity, (x,), mode=mode)
    assert calls == [(320,)]


def test_forward_jacobian_requires_deterministic_primal_and_shape():
    calls = []
    x = n.Tensor([1., 2.], shape=(2,))

    def inconsistent(value):
        calls.append(None)
        return value + len(calls)

    with pytest.raises(RuntimeError, match='deterministic primal'):
        n.jacobian(inconsistent, (x,), mode='forward')
    assert len(calls) == 2


def test_reverse_transforms_reset_scope_and_refuse_side_effects():
    x = n.Tensor(3., shape=(), requires_grad=True)
    x.backward(2.)
    for read in (lambda a: a.item(), lambda a: a.data, lambda a: a.tolist()):
        with pytest.raises(RuntimeError, match='active reverse transform'):
            n.vjp(read, (x,), 1.)
    with pytest.raises(RuntimeError, match='without tensor mutations'):
        n.vjp(lambda a: x.assign(4.), (x,), 1.)
    with pytest.raises(RuntimeError, match='without tensor mutations'):
        n.jacobian(lambda a: x.zero_grad(), (x,))
    with pytest.raises(RuntimeError, match='nested backward'):
        n.vjp(lambda a: x.backward(), (x,), 1.)
    with pytest.raises(RuntimeError, match='nested differentiation'):
        n.jacobian(lambda a: n.jvp(lambda b: b, (a,), (1.,))[0], (x,))
    with pytest.raises(ValueError, match='seed shape'):
        n.vjp(lambda a: a, (x,), [1., 2.])
    assert x.item() == 3. and x.grad == 2.
    assert n.vjp(lambda a: a**2, (x,), None)[1][0].item() == 6.


def test_vjp_releases_its_recorded_graph_when_only_results_are_held():
    refs = []

    def function(x):
        result = x.exp()
        refs.extend((weakref.ref(x), weakref.ref(result)))
        return result

    value, (gradient,) = n.vjp(function, (n.Tensor(1., shape=()),), 1.)
    gc.collect()
    assert all(ref() is None for ref in refs)
    assert value.item() == gradient.item() == math.e
