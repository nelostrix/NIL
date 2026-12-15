from decimal import Decimal, localcontext
from random import Random

import pytest

from nil import native as n
from nil._native_tensor import unpack


@pytest.mark.parametrize(("operation", "value", "seed"), [
    ("log", 1e-320, 1e-320),
    ("sigmoid", -40., 1.),
    ("sigmoid", 40., 1.),
    ("sigmoid", 750., -1e308),
    ("tanh", 40., 1.),
    ("tanh", 373., 1.),
    ("tanh", -400., 1e308),
    ("exp", -750., 1e308),
])
def test_activation_vjp_matches_high_precision_at_fp64_extremes(operation, value, seed):
    with localcontext() as context:
        context.prec = 100
        x, g = map(Decimal.from_float, (value, seed))
        if operation == "log":
            expected = float(g / x)
        elif operation == "exp":
            expected = float(g * x.exp())
        else:
            scale = 4 if operation == "tanh" else 1
            e = (-abs(x) * (2 if operation == "tanh" else 1)).exp()
            expected = float(g * scale * e / (1 + e) ** 2)
    assert expected
    leaf = n.Tensor(value, requires_grad=True)
    getattr(leaf, operation)().backward(seed)
    assert leaf.grad[0][0] == pytest.approx(expected, rel=1e-12, abs=0)


def test_division_with_constant_small_denominator_only_computes_requested_gradient():
    value = n.Tensor(1e-200, requires_grad=True)
    quotient = value / 1e-200
    assert quotient.item() == 1
    quotient.backward()
    assert value.grad == ((1e200,),)


@pytest.mark.parametrize("numerator,denominator,seed", [
    (1.0, 1e155, 1e308),
    (1e-200, -1e-200, -1e-200),
    (1e-240, 1e160, 1e308),
    (1e-100, 1e200, -1e300),
])
def test_divisor_vjp_matches_high_precision_arithmetic_at_float64_extremes(numerator, denominator, seed):
    with localcontext() as context:
        context.prec = 100
        a, b, g = map(Decimal.from_float, (numerator, denominator, seed))
        expected = float(-g * a / (b * b))
    assert expected
    leaf = n.Tensor(denominator, requires_grad=True)
    (numerator / leaf).backward(seed)
    assert leaf.grad[0][0] == pytest.approx(expected, rel=1e-14, abs=0)


def test_unrepresentable_division_gradient_keeps_all_leaf_gradients_unchanged():
    numerator = n.Tensor(1., requires_grad=True)
    denominator = n.Tensor(1e-200, requires_grad=True)
    numerator.backward()
    denominator.backward()
    before = numerator.grad, denominator.grad
    quotient = numerator / denominator
    assert quotient.item() == 1e200
    with pytest.raises(ValueError, match="float64 range"):
        quotient.backward()
    assert (numerator.grad, denominator.grad) == before


def test_mean_keeps_representable_results_and_legacy_shape():
    tiny = float.fromhex("0x0.0000000000001p-1022")
    values = n.Tensor([[1e308, 1e308], [-1e308, -1e308]], requires_grad=True)
    assert values.mean().shape == (1, 1)
    assert values.mean().item() == 0
    means = values.mean(axis=-1)
    assert means.tolist() == [1e308, -1e308]
    means.backward([2., -4.])
    assert values.grad == ((1., 1.), (-2., -2.))
    mixed = [1e308, 1e308, -1e308, -1e308] + [tiny] * 12
    assert n.Tensor(mixed).mean().item() == tiny
    assert n.binary_cross_entropy(n.Tensor([[1e308, 1e308]]), [[0., 0.]]).item() == 1e308
    assert n.cross_entropy(n.Tensor([[1e308, 0.], [1e308, 0.]]), [1, 1]).item() == 1e308


def test_native_device_and_dtype_metadata_cannot_be_relabelled():
    value = n.Tensor([1., 2.])
    with pytest.raises(AttributeError):
        value.device = "cuda"
    with pytest.raises(AttributeError):
        value.dtype = "float32"
    assert (value + 1).device == "cpu" and value.dtype == "float64"


def test_native_dtype_and_empty_dimension_contract_is_explicit():
    # Python numeric inputs, including integers mixed with floats, enter the
    # reference engine as owned FP64 values. Other storage dtypes are refused.
    value = n.Tensor([1, 2.5])
    assert value.dtype == "float64" and value.tolist() == [[1.0, 2.5]]
    for dtype in ("float32", "int64", "bool", "complex128"):
        with pytest.raises(ValueError, match="float64 CPU only"):
            n.Tensor([1], dtype=dtype)

    # Empty dimensions and empty inferred arrays are outside the engine's
    # reduction, broadcast, and autodiff contracts until defined together.
    for data, shape in (([], None), ([1.0], (0,)), ([1.0], (2, 0))):
        options = {} if shape is None else {"shape": shape}
        with pytest.raises(ValueError):
            n.Tensor(data, **options)


def test_seeded_backward_matches_seeded_torch_vjp_on_broadcast_tensors():
    torch = pytest.importorskip("torch")
    rng = Random(2026)
    for _ in range(8):
        av = [rng.uniform(-2, 2) for _ in range(6)]
        bv = [rng.uniform(.3, 2) for _ in range(4)]
        weights = [rng.uniform(-1, 1) for _ in range(24)]
        left = n.Tensor(av, shape=(2, 1, 3), requires_grad=True)
        right = n.Tensor(bv, shape=(1, 4, 1), requires_grad=True)
        actual = ((left / right) + left.tanh()).mean(axis=-1)
        reference_left = torch.tensor(av, dtype=torch.float64).reshape(2, 1, 3).requires_grad_()
        reference_right = torch.tensor(bv, dtype=torch.float64).reshape(1, 4, 1).requires_grad_()
        expected = ((reference_left / reference_right) + reference_left.tanh()).mean(dim=-1)
        seed = n.Tensor(weights, shape=(2, 4, 3)).sum(axis=-1)
        expected.backward(torch.tensor(seed.tolist(), dtype=torch.float64))
        actual.backward(seed)
        for value, reference in ((left, reference_left), (right, reference_right)):
            assert unpack(value.grad)[1] == pytest.approx(
                reference.grad.flatten().tolist(), rel=1e-12, abs=1e-12
            )


def test_seed_validation_does_not_modify_existing_gradients():
    values = n.Tensor([1., 2.], shape=(2,), requires_grad=True)
    (values ** 2).sum().backward()
    before = values.grad
    output = values * 3
    with pytest.raises(ValueError, match="explicit gradient"):
        output.backward()
    with pytest.raises(ValueError, match="shape"):
        output.backward([[1., 2.]])
    with pytest.raises(ValueError, match="constant"):
        output.backward(n.Tensor([1., 2.], shape=(2,), requires_grad=True))
    assert values.grad == before
    output.backward([1., -1.])
    assert values.grad == (5., 1.)
