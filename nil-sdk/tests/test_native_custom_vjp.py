"""Verification of user-defined first-order operators and graph boundaries."""

import gc
import math
from random import Random
import weakref

import pytest

from nil import native as n


def _radial_gate(values, center):
    return tuple(math.exp(-((item - center) ** 2)) for item in values)


def _radial_pullback(seed, inputs, output):
    values, center = inputs
    contributions = tuple(-2 * (item - center) * value * weight
                          for item, value, weight in zip(values, output, seed))
    return contributions, -math.fsum(contributions)


def test_custom_vjp_matches_randomized_central_differences():
    rng = Random(9021)
    for _ in range(8):
        values = [rng.uniform(-2., 2.) for _ in range(4)]
        center = rng.uniform(-1., 1.)
        seed = [rng.uniform(-1., 1.) for _ in values]
        vector = n.Tensor(values, shape=(4,), requires_grad=True)
        offset = n.Tensor(center, shape=(), requires_grad=True)
        gate = n.custom_vjp(vector, offset, forward=_radial_gate, pullback=_radial_pullback)
        assert gate.shape == (4,)
        gate.backward(seed)

        def loss(items, pivot):
            return math.fsum(a * b for a, b in zip(_radial_gate(items, pivot), seed))

        epsilon = 1e-5
        for index, gradient in enumerate(vector.grad):
            plus, minus = values[:], values[:]
            plus[index] += epsilon
            minus[index] -= epsilon
            expected = (loss(plus, center) - loss(minus, center)) / (2 * epsilon)
            assert gradient == pytest.approx(expected, rel=1e-8, abs=1e-10)
        expected_center = (loss(values, center + epsilon) - loss(values, center - epsilon)) / (2 * epsilon)
        assert offset.grad == pytest.approx(expected_center, rel=1e-8, abs=1e-10)


def test_custom_vjp_learns_a_centroid_with_the_native_optimizer():
    locations = n.Tensor([-2., -1., 0., 1., 2.], shape=(5,))
    truth = n.Tensor(_radial_gate(locations.data, .65), shape=(5,))
    center = n.Tensor(-.4, shape=(), requires_grad=True)
    optimizer = n.Adam([center], lr=.06)

    def objective():
        return n.mse(n.custom_vjp(locations, center, forward=_radial_gate,
                                  pullback=_radial_pullback), truth)

    initial = objective().item()
    for _ in range(90):
        optimizer.zero_grad()
        objective().backward()
        optimizer.step()
    assert objective().item() < initial * .001
    assert center.item() == pytest.approx(.65, abs=.02)
    assert locations.grad is None


def test_custom_vjp_repeated_inputs_and_absent_contribution():
    value = n.Tensor(2., shape=(), requires_grad=True)
    unused = n.Tensor(3., shape=(), requires_grad=True)
    output = n.custom_vjp(value, value, unused, forward=lambda a, b, c: a * b,
                          pullback=lambda seed, inputs, result: (seed * inputs[1], seed * inputs[0], None))
    (output + value).backward(-3.)
    assert value.grad == -15.
    assert unused.grad is None


def test_callbacks_receive_immutable_snapshots_and_forward_output_is_owned():
    leaf = n.Tensor([1., 2.], shape=(2,), requires_grad=True)
    buffer = [2., 4.]
    seen = []

    def forward(values):
        assert isinstance(values, tuple)
        return buffer

    def pullback(seed, snapshots, output):
        seen.append((seed, snapshots, output))
        return (tuple(2 * g for g in seed),)

    result = n.custom_vjp(leaf, forward=forward, pullback=pullback)
    buffer[0] = 100.
    result.backward([.5, 0.])
    assert result.data == (2., 4.)
    assert seen == [((.5, 0.), ((1., 2.),), (2., 4.))]
    assert leaf.grad == (1., 0.)


@pytest.mark.parametrize('contributions', [
    7., (1.,), (2., 3., 4.), (2., [3.]), (2., float('nan')),
    (2., float('inf')), (2., n.Tensor(3., shape=())),
])
def test_invalid_custom_pullback_preserves_every_leaf_gradient(contributions):
    first = n.Tensor(1., shape=(), requires_grad=True)
    second = n.Tensor(2., shape=(), requires_grad=True)
    first.backward(3.)
    second.backward(4.)
    custom = n.custom_vjp(first, second, forward=lambda a, b: a + b,
                          pullback=lambda *args: contributions)
    with pytest.raises(ValueError):
        (custom + first * second).backward()
    assert (first.grad, second.grad) == (3., 4.)


def test_custom_forward_rejects_bad_input_result_or_mutation():
    leaf = n.Tensor(2., shape=(), requires_grad=True)
    with pytest.raises(TypeError, match='Tensor inputs'):
        n.custom_vjp(2., forward=lambda x: x, pullback=lambda *args: (1.,))
    with pytest.raises(TypeError, match='callable'):
        n.custom_vjp(leaf, forward=3, pullback=lambda *args: (1.,))
    with pytest.raises(ValueError, match='finite'):
        n.custom_vjp(leaf, forward=lambda x: float('inf'), pullback=lambda *args: (1.,))

    def mutate(value):
        leaf.assign(value + 1)
        return value

    with pytest.raises(RuntimeError, match='forward callback changed'):
        n.custom_vjp(leaf, forward=mutate, pullback=lambda *args: (1.,))
    assert leaf.grad is None


def test_custom_mutation_of_transitive_saved_leaf_aborts_gradient_commit():
    first = n.Tensor(1., shape=(), requires_grad=True)
    second = n.Tensor(2., shape=(), requires_grad=True)
    first.backward(2.)
    second.backward(5.)

    def mutate(seed, inputs, output):
        first.assign(3.)
        return (seed, seed)

    result = n.custom_vjp(first * 2, second, forward=lambda a, b: a + b, pullback=mutate)
    with pytest.raises(RuntimeError, match='changed'):
        result.backward()
    assert (first.grad, second.grad) == (2., 5.)


def test_private_vjp_cannot_emit_undeclared_parent_or_commit_stale_gradient():
    leaf = n.Tensor(1., shape=(), requires_grad=True)
    outsider = n.Tensor(2., shape=(), requires_grad=True)
    result = n.Tensor._op_flat([1.], (), (leaf,), lambda seed: [(outsider, seed)])
    with pytest.raises(ValueError, match='declared parent'):
        result.backward()
    assert outsider.grad is None

    def mutate(seed):
        leaf.assign(3.)
        return [(leaf, seed)]

    result = n.Tensor._op_flat([1.], (), (leaf,), mutate)
    with pytest.raises(RuntimeError, match='changed'):
        result.backward()
    assert leaf.grad is None


def test_nested_backward_is_rejected_and_guard_resets_after_exception():
    value = n.Tensor(2., shape=(), requires_grad=True)
    other = n.Tensor(3., shape=(), requires_grad=True)

    def nested_backward(seed, inputs, output):
        other.backward()
        return (seed,)

    result = n.custom_vjp(value, forward=math.exp, pullback=nested_backward)
    with pytest.raises(RuntimeError, match='cannot run backward'):
        result.backward()
    assert value.grad is None and other.grad is None
    other.backward()
    assert other.grad == 1.


def test_nonfinite_intermediate_seed_is_rejected_before_invoking_custom_pullback():
    value = n.Tensor(0., shape=(), requires_grad=True)
    invoked = []

    def pullback(seed, inputs, output):
        invoked.append(seed)
        return (0.,)

    result = n.custom_vjp(value, forward=lambda x: x, pullback=pullback)
    with pytest.raises(ValueError, match='finite output seed'):
        (result * 1e308).backward(2.)
    assert invoked == [] and value.grad is None


def test_constant_custom_op_never_calls_pullback():
    constant = n.Tensor(2., shape=())

    def pullback(*args):
        raise AssertionError('Constant operation called its pullback')

    result = n.custom_vjp(constant, forward=math.exp, pullback=pullback)
    assert result.item() == math.exp(2.) and not result.requires_grad
    with pytest.raises(ValueError, match='differentiable'):
        result.backward()


def test_detach_preserves_shape_and_values_without_retaining_the_graph():
    parent = n.Tensor([[1., 2.]], requires_grad=True)
    result = parent.exp()
    detached = result.detach()
    assert detached.data == result.data and detached.shape == (1, 2)
    assert not detached.requires_grad and detached.grad is None
    detached.assign([[3., 4.]])
    assert result.data == ((math.e, math.exp(2.)),)
    parent_ref, result_ref = weakref.ref(parent), weakref.ref(result)
    del parent, result
    gc.collect()
    assert parent_ref() is None and result_ref() is None
    assert detached.tolist() == [[3., 4.]]
