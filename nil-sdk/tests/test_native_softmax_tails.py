"""Decimal reference cases for seeded standalone softmax derivatives."""

from decimal import Decimal, ROUND_UP, Underflow, localcontext
import math
from random import Random

import pytest

from nil import native as n


def _oracle(logits, gradient, mask):
    active = [i for i, allowed in enumerate(mask) if allowed]
    with localcontext() as context:
        context.prec = 1300
        scores = [Decimal.from_float(logits[i]) for i in active]
        seeds = [Decimal.from_float(gradient[i]) for i in active]
        peak = max(scores)
        exponentials = [(score - peak).exp() for score in scores]
        total = sum(exponentials)
        mean = sum(g * e for g, e in zip(seeds, exponentials)) / total
        result = [0.] * len(logits)
        for index, seed, exp in zip(active, seeds, exponentials):
            result[index] = float((exp / total) * (seed - mean))
    return result


@pytest.mark.parametrize(('values', 'seeds', 'mask'), [
    ([-800., 0.], [1e308, 0.], None),
    ([0., -800.], [1e308, 0.], None),
    ([0., -800.], [1.7e308, -1.7e308], None),
    ([0., 0.], [1.7e308, -1.7e308], None),
    ([0., 0., 0.], [1.7e308, -1.7e308, 1.], None),
    ([0., 0., -100.], [1., 1., 0.], None),
    ([-2., 2., -750., -850., -700.], [-1e308, -1e308, -1e308, -1e308, 1.], None),
    ([0., -746., -746., -746., -746.], [0., 1., 1., 1., 1.], None),
    ([0., 0.], [4 * math.ulp(0.), 0.], None),
    ([0., 0., -1e308], [4 * math.ulp(0.), 0., 1.7e308], None),
    ([0., -810., 800., -700.], [1e308, -1e308, 1e308, 0.], [True, True, False, True]),
    ([-800., 0., 900.], [9e307, -9e307, 0.], [False, True, False]),
    ([.1, -.7, .3, .8], [7., 7., 7., 7.], None),
])
def test_softmax_tails_in_both_autodiff_modes(values, seeds, mask):
    expected = _oracle(values, seeds, mask if mask is not None else [True] * len(values))
    leaf = n.Tensor(values, shape=(len(values),), requires_grad=True)
    output = leaf.softmax(mask=mask)
    output.backward(seeds)
    primal, tangent = n.jvp(lambda x: x.softmax(mask=mask), (leaf,), (seeds,))
    assert primal.data == output.data
    assert leaf.grad == pytest.approx(expected, rel=1e-12, abs=0.)
    assert tangent.data == pytest.approx(expected, rel=1e-12, abs=0.)
    if len(values) == 2 and mask is None:
        assert tangent.data[0] == -tangent.data[1]


def test_masked_axis_zero_is_independent_of_masked_values_and_seed_entries():
    logits = n.Tensor([[0., -800.], [-800., 0.], [500., -3.]], requires_grad=True)
    seed = [[1e308, 1e308], [0., 0.], [-1.7e308, 1.7e308]]
    mask = [True, True, True, True, False, False]
    output = logits.softmax(axis=0, mask=mask)
    output.backward(seed)
    _, tangent = n.jvp(lambda x: x.softmax(axis=0, mask=mask), (logits,), (seed,))
    for j, (column, directions) in enumerate(zip(zip(*logits.data), zip(*seed))):
        expected = _oracle(column, directions, [True, True, False])
        assert [row[j] for row in tangent.data] == pytest.approx(expected, rel=1e-12, abs=0.)
        assert [row[j] for row in logits.grad] == pytest.approx(expected, rel=1e-12, abs=0.)
    assert output.data[-1] == (0., 0.) and tangent.data[-1] == (0., 0.)


def test_softmax_with_random_extreme_tails_matches_decimal():
    rng = Random(78)
    for _ in range(10):
        logits = [rng.uniform(-880., 0.) for _ in range(6)] + [0.]
        seed = [rng.uniform(-1., 1.) * 1e308 for _ in logits]
        expected = _oracle(logits, seed, [True] * len(logits))
        leaf = n.Tensor(logits, shape=(len(logits),), requires_grad=True)
        leaf.softmax().backward(seed)
        assert leaf.grad == pytest.approx(expected, rel=2e-12, abs=0.)


def test_wide_seed_fallback_does_not_inherit_ambient_decimal_traps():
    smallest = math.ulp(0.)
    leaf = n.Tensor([0., 0., -1e308], shape=(3,), requires_grad=True)
    with localcontext() as user:
        user.traps[Underflow] = True
        user.rounding = ROUND_UP
        leaf.softmax().backward([4 * smallest, 0., 1.7e308])
        assert user.traps[Underflow] and user.rounding == ROUND_UP
    assert leaf.grad == (smallest, -smallest, 0.)
