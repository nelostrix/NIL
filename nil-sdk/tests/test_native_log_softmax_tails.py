"""Native log-softmax normalization and adjoints against Decimal."""

from decimal import Decimal, localcontext
import math
from random import Random

import pytest

from nil import native as n


def _oracle(logits, direction):
    with localcontext() as context:
        context.prec = 1200
        scores = list(map(Decimal.from_float, logits))
        seeds = list(map(Decimal.from_float, direction))
        shifts = [score - max(scores) for score in scores]
        weights = [shift.exp() for shift in shifts]
        denominator = sum(weights)
        normalizer = denominator.ln()
        mean = sum(seed * weight for seed, weight in zip(seeds, weights)) / denominator
        total = sum(seeds)
        return (
            tuple(float(shift - normalizer) for shift in shifts),
            tuple(float(seed - mean) for seed in seeds),
            tuple(float(seed - total * (weight / denominator)) for seed, weight in zip(seeds, weights)),
        )


@pytest.mark.parametrize(('logits', 'direction'), [
    ([-40., 0.], [.25, .75]),
    ([-800., 0.], [1e308, 0.]),
    ([-800., 0.], [0., 1e308]),
    ([0., 0.], [1.7e308, 1.7e308]),
    ([0., 0.], [-1.7e308, 1.7e308]),
    ([-746., 0., -746., -746., -746.], [1., 0., 1., 1., 1.]),
    ([0., 0., -100.], [1., 1., 0.]),
    ([0., 0., -1e308], [4 * math.ulp(0.), 0., 1.7e308]),
    ([0., 0., 0.], [1.7e308, -1.7e308, 1.]),
    ([0., 0.], [4 * math.ulp(0.), 0.]),
    ([-700., -1e308, 4., -2., -2.], [1., -1., 1e-300, -1.7e308, 1.7e308]),
    ([1.], [-1.7e308]),
])
def test_log_softmax_value_and_both_derivatives_match_decimal(logits, direction):
    values, tangent, gradient = _oracle(logits, direction)
    leaf = n.Tensor(logits, shape=(len(logits),), requires_grad=True)
    observed = leaf.log_softmax()
    observed.backward(direction)
    primal, pushed = n.jvp(lambda x: x.log_softmax(), (leaf,), (direction,))
    assert primal.data == observed.data
    assert primal.data == pytest.approx(values, rel=1e-12, abs=0.)
    assert pushed.data == pytest.approx(tangent, rel=1e-12, abs=0.)
    assert leaf.grad == pytest.approx(gradient, rel=1e-12, abs=0.)


def test_log_softmax_several_groups_along_non_last_axis():
    rows = [[-800., .3, 0.], [0., -.6, 0.], [0., .1, -100.]]
    seeds = [[1e308, .8, 1.], [0., -.2, 1.], [0., .3, 0.]]
    leaf = n.Tensor(rows, requires_grad=True)
    result = leaf.log_softmax(axis=0)
    result.backward(seeds)
    _, tangent = n.jvp(lambda x: x.log_softmax(axis=0), (leaf,), (seeds,))
    for column, (logits, direction) in enumerate(zip(zip(*rows), zip(*seeds))):
        expected = _oracle(logits, direction)
        actual = (result.data, tangent.data, leaf.grad)
        for matrix, vector in zip(actual, expected):
            assert tuple(row[column] for row in matrix) == pytest.approx(vector, rel=1e-12, abs=0.)


def test_log_softmax_randomized_extreme_tails_and_large_seeds():
    rng = Random(582)
    for _ in range(12):
        logits = [rng.uniform(-860., 0.) for _ in range(5)] + [0.]
        seeds = [rng.uniform(-1., 1.) * 2e307 for _ in logits]
        values, tangent, gradient = _oracle(logits, seeds)
        leaf = n.Tensor(logits, shape=(len(logits),), requires_grad=True)
        leaf.log_softmax().backward(seeds)
        primal, pushed = n.jvp(lambda x: x.log_softmax(), (leaf,), (seeds,))
        assert primal.data == pytest.approx(values, rel=1e-12, abs=0.)
        assert pushed.data == pytest.approx(tangent, rel=2e-12, abs=0.)
        assert leaf.grad == pytest.approx(gradient, rel=2e-12, abs=0.)


def test_oversized_log_softmax_direction_keeps_previous_gradients():
    leaf = n.Tensor([0., -800., -800.], shape=(3,), requires_grad=True)
    leaf.backward([2., 3., 4.])
    with pytest.raises((ValueError, OverflowError)):
        leaf.log_softmax().backward([1.7e308, 1.7e308, 1.7e308])
    assert leaf.grad == (2., 3., 4.)
