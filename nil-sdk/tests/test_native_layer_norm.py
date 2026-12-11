"""FP64 native layer normalization, gradients and checkpoint continuation."""

from decimal import Decimal, localcontext
import math
from random import Random

import pytest

from nil import native as n
from nil._native_tensor import unpack


def _flat(tensor):
    return unpack(tensor.data)[1]


@pytest.mark.parametrize(('values', 'directions', 'eps'), [
    ([1e308, -1e308], [1e308, 1.], 1e-5),
    ([1e150, -1e150], [1e308, -1e308], 1e-5),
    ([-1e150, 1e150, 1.], [1., 2., 3.], 1e-5),
    ([-1e150, 1e150, 1., math.nextafter(1., 2.), 3.], [1., 2., 3., 4., 5.], 1e-5),
    ([1e308, math.nextafter(1e308, 0.), 1e308], [1., -3., 4.], 1e-5),
    ([1., -2., 3.], [1e308, 0., -1e308], 1e-300),
    ([0., 0., 0.], [1e-308, -1e-308, 0.], math.ulp(0.)),
    ([1e308], [1e308], 1e-5),
])
def test_extreme_layer_norm_matches_decimal(values, directions, eps):
    with localcontext() as context:
        context.prec = 1200
        x = list(map(Decimal.from_float, values))
        v = list(map(Decimal.from_float, directions))
        count = len(x)
        average = sum(x) / count
        centered = [value - average for value in x]
        denominator = (sum(value**2 for value in centered) / count + Decimal.from_float(eps)).sqrt()
        z = [value / denominator for value in centered]
        correlation = sum(a * b for a, b in zip(z, v)) / count
        derivative = [float((direction - sum(v) / count - value * correlation) / denominator)
                      for value, direction in zip(z, v)]
    source = n.Tensor(values, shape=(len(values),), requires_grad=True)
    output = n.layer_norm(source, len(values), eps=eps)
    output.backward(directions)
    _, tangent = n.jvp(lambda x: n.layer_norm(x, len(values), eps=eps), (source,), (directions,))
    assert output.data == pytest.approx(list(map(float, z)), rel=1e-12, abs=0.)
    assert tangent.data == pytest.approx(derivative, rel=2e-12, abs=0.)
    assert source.grad == pytest.approx(derivative, rel=2e-12, abs=0.)


def test_affine_native_layer_norm_matches_torch_values_gradients_and_directions():
    torch = pytest.importorskip('torch')
    rng = Random(2026)
    shapes = (2, 2, 3), (2, 3), (2, 3)
    values = [[rng.uniform(-2, 2) for _ in range(math.prod(shape))] for shape in shapes]
    directions = [[rng.uniform(-1, 1) for _ in range(math.prod(shape))] for shape in shapes]
    inputs = tuple(n.Tensor(data, shape=shape, requires_grad=True) for data, shape in zip(values, shapes))
    seeds = tuple(n.Tensor(data, shape=shape) for data, shape in zip(directions, shapes))
    torch_inputs = tuple(torch.tensor(data, dtype=torch.float64).reshape(shape).requires_grad_()
                         for data, shape in zip(values, shapes))
    torch_seeds = tuple(torch.tensor(data, dtype=torch.float64).reshape(shape)
                        for data, shape in zip(directions, shapes))
    expected, expected_jvp = torch.func.jvp(
        lambda x, w, b: torch.nn.functional.layer_norm(x, (2, 3), w, b, 1e-4),
        torch_inputs, torch_seeds)
    operation = lambda x, w, b: n.layer_norm(x, (2, 3), w, b, eps=1e-4)
    result, tangent = n.jvp(operation, inputs, seeds)
    assert _flat(result) == pytest.approx(expected.flatten().tolist(), rel=1e-12, abs=1e-12)
    assert _flat(tangent) == pytest.approx(expected_jvp.flatten().tolist(), rel=1e-12, abs=1e-12)
    seed = torch_seeds[0]
    expected_grad = torch.autograd.grad(expected, torch_inputs, seed)
    _, actual = n.vjp(operation, inputs, seeds[0])
    for gradient, reference in zip(actual, expected_grad):
        assert _flat(gradient) == pytest.approx(reference.flatten().tolist(), rel=1e-12, abs=1e-12)
    assert all(value.grad is None for value in inputs)


def test_native_layer_norm_learns_and_checkpoints_exact_optimizer_state(tmp_path):
    features = n.Tensor([[1., 0., 2.], [-1., 1., 0.], [2., 3., 1.], [-2., 1., 3.]])
    weight = n.Tensor([1.5, -.4, 2.], shape=(3,))
    target = n.layer_norm(features, 3, weight, n.Tensor([.5, -1., .2], shape=(3,)))
    model = n.Sequential(n.LayerNorm(3))
    optimizer = n.Adam(model.parameters(), lr=.05)

    def step(net, solver):
        solver.zero_grad()
        loss = n.mse(net(features), target)
        loss.backward()
        solver.step()
        return loss.item()

    initial = step(model, optimizer)
    for _ in range(44):
        step(model, optimizer)
    restored, resumed = n.load(n.save(model, tmp_path / 'checkpoint.json', optimizer=optimizer))
    assert restored.state_dict() == model.state_dict()
    assert resumed.state_dict() == optimizer.state_dict()
    for _ in range(35):
        assert step(restored, resumed) == step(model, optimizer)
    assert model.state_dict() == restored.state_dict()
    assert n.mse(model(features), target).item() < initial * .001


def test_layer_norm_validates_shapes_and_loads_state_transactionally(tmp_path):
    layer = n.LayerNorm((2, 3), eps=.02)
    data = n.Tensor([1.] * 12, shape=(2, 2, 3))
    with pytest.raises(ValueError, match='trailing'):
        n.layer_norm(data, (3, 2))
    with pytest.raises(ValueError, match='weight'):
        n.layer_norm(data, (2, 3), n.Tensor([[1.] * 6]))
    for eps in (0., -1., float('inf'), True):
        with pytest.raises(ValueError, match='epsilon'):
            n.LayerNorm(3, eps=eps)
    original = layer.state_dict()
    bad = {**original, 'weight': [[2.] * 3] * 2, 'bias': [[0.] * 2] * 2}
    with pytest.raises(ValueError, match='parameter shape'):
        layer.load_state_dict(bad)
    assert layer.state_dict() == original
    model = n.Sequential(n.LayerNorm((2, 3), eps=.02, elementwise_affine=False))
    incompatible = n.Sequential(n.LayerNorm((2, 3), eps=.01, elementwise_affine=False))
    with pytest.raises(ValueError, match='LayerNorm configuration'):
        model.load_state_dict(incompatible.state_dict())
    restored, optimizer = n.load(n.save(model, tmp_path / 'non-affine.json'))
    assert optimizer is None and restored.parameters() == []
    assert restored(data).data == model(data).data


def test_layer_norm_backward_failure_is_atomic_and_can_retry():
    source = n.Tensor([0., 0.], shape=(2,), requires_grad=True)
    source.backward([1., 2.])
    output = n.layer_norm(source, 2, eps=1e-300)
    with pytest.raises((OverflowError, ValueError)):
        output.backward([1e308, -1e308], retain_graph=False)
    assert source.grad == (1., 2.)
    output.backward([1e-150, -1e-150], retain_graph=False)
    assert source.grad == pytest.approx((2., 1.))
