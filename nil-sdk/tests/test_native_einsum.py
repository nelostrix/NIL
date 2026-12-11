"""Independent forward and gradient checks for native contractions."""

import math
from random import Random

import pytest

from nil import native as n
from nil._native_tensor import unpack


def test_diagonal_and_aliasing_gradients_with_explicit_seed():
    value = n.Tensor([[1., 2.], [3., 4.]], requires_grad=True)
    diagonal = n.einsum("ii->i", value)
    assert diagonal.tolist() == [1., 4.]
    diagonal.backward([3., -1.])
    assert value.grad == ((3., 0.), (0., -1.))

    value.zero_grad()
    result = n.einsum("ij,ji->", value, value)
    assert result.shape == ()
    assert result.item() == 29.
    result.backward()
    assert value.grad == ((2., 6.), (4., 8.))


def test_scalar_zero_and_broadcast_gradients():
    scalar = n.Tensor(0., shape=(), requires_grad=True)
    left = n.Tensor([1., 2.], shape=(2, 1), requires_grad=True)
    right = n.Tensor([[5., 9., 0.]], requires_grad=True)
    result = n.einsum(", ...j, ...j -> ...", scalar, left, right)
    assert result.tolist() == [0., 0.]
    result.backward([2., 3.])
    assert scalar.grad == 112.
    assert left.grad == ((0.,), (0.,))
    assert right.grad == ((0., 0., 0.),)


@pytest.mark.parametrize(("factors", "expected"), [
    ((1e308, 1e308, 0.), 0.),
    ((1e-200, 1e-200, 1e200), 1e-200),
    ((1e200, 1e200, 1e-200), 1e200),
])
def test_product_has_no_spurious_intermediate_overflow_or_underflow(factors, expected):
    tensors = [n.Tensor(value, shape=()) for value in factors]
    assert n.einsum(",,->", *tensors).item() == pytest.approx(expected, rel=1e-14, abs=0)


def test_multioperand_vjp_matches_central_differences():
    values = [0.5, -1.5, 0.75, 0.25]
    factor = n.Tensor([1., 2.], shape=(2,))
    seed = [0.5, -0.25]

    def evaluate(data):
        tensor = n.Tensor(data, shape=(2, 2))
        output = n.einsum("ij,ji,i->j", tensor, tensor, factor)
        return math.fsum(value * weight for value, weight in zip(output.data, seed))

    leaf = n.Tensor(values, shape=(2, 2), requires_grad=True)
    n.einsum("ij,ji,i->j", leaf, leaf, factor).backward(seed)
    epsilon = 1e-5
    for index, gradient in enumerate(unpack(leaf.grad)[1]):
        above, below = values[:], values[:]
        above[index] += epsilon
        below[index] -= epsilon
        expected = (evaluate(above) - evaluate(below)) / (2 * epsilon)
        assert gradient == pytest.approx(expected, rel=1e-9, abs=1e-10)


@pytest.mark.parametrize(("equation", "shapes"), [
    ("ij,jk,kl->li", ((2, 3), (3, 2), (2, 4))),
    ("...ij,...jk->...ik", ((2, 1, 3, 4), (3, 4, 2))),
    ("a...a,...b->b", ((2, 3, 2), (1, 4))),
    ("i,j", ((3,), (2,))),
    ("zBa", ((2, 3, 4),)),
    ("ii,ij->ij", ((1, 1), (2, 3))),
    ("...,...->", ((2, 3), (1, 3))),
    (",->", ((), ())),
])
def test_matches_torch_fp64_values_and_vjps(equation, shapes):
    torch = pytest.importorskip("torch")
    rng = Random(36)
    for _ in range(4):
        raw = [[rng.uniform(-2, 2) for _ in range(math.prod(shape))] for shape in shapes]
        native = [n.Tensor(values, shape=shape, requires_grad=True)
                  for values, shape in zip(raw, shapes)]
        reference = [torch.tensor(values, dtype=torch.float64).reshape(shape).requires_grad_()
                     for values, shape in zip(raw, shapes)]
        actual = n.einsum(equation, *native)
        expected = torch.einsum(equation, *reference)
        assert actual.shape == tuple(expected.shape)
        assert unpack(actual.data)[1] == pytest.approx(expected.flatten().tolist(), rel=1e-12, abs=1e-12)
        weights = [rng.uniform(-1, 1) for _ in range(actual.numel())]
        actual.backward(n.Tensor(weights, shape=actual.shape))
        expected.backward(torch.tensor(weights, dtype=torch.float64).reshape(actual.shape))
        for value, tensor in zip(native, reference):
            assert unpack(value.grad)[1] == pytest.approx(tensor.grad.flatten().tolist(), rel=1e-12, abs=1e-12)


def test_mutation_and_budget_errors_leave_existing_gradient_intact():
    value = n.Tensor([[1., 2.], [3., 4.]], requires_grad=True)
    n.einsum("ij->", value).backward()
    stale = n.einsum("ij,ij->", value, value)
    value.assign([[2., 3.], [4., 5.]])
    with pytest.raises(RuntimeError, match="changed"):
        stale.backward()
    for equation in ("ii->ii", "i...j...->ij", "ij->k", "i->i", "i1,j", "ij->i->j"):
        with pytest.raises(ValueError):
            n.einsum(equation, value)
    with pytest.raises(ValueError, match="diagonal"):
        n.einsum("ii", n.Tensor([[1., 2.]]))
    with pytest.raises(ValueError, match="broadcast"):
        n.einsum("ij,ij", value, n.Tensor([[1., 2., 3.]]))
    with pytest.raises(TypeError, match="Tensor"):
        n.einsum("i", [1.])
    with pytest.raises(ValueError, match="eight"):
        n.einsum("i", *([value] * 9))
    operand = n.Tensor([1.] * 2000, shape=(2000,))
    with pytest.raises(ValueError, match="work limit"):
        n.einsum("i,j->", operand, operand)
    assert value.grad == ((1., 1.), (1., 1.))


def test_unrepresentable_contraction_vjp_does_not_partially_update_leaves():
    left = n.Tensor(1e308, shape=(), requires_grad=True)
    right = n.Tensor(1., shape=(), requires_grad=True)
    left.backward(3.)
    right.backward(4.)
    result = n.einsum(",->", left, right)
    assert result.item() == 1e308
    with pytest.raises(ValueError, match="float64 range"):
        result.backward(2.)
    assert (left.grad, right.grad) == (3., 4.)
