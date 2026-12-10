"""High-precision oracles for binary and categorical logit losses."""

from decimal import Decimal, localcontext
import math
from random import Random

import pytest

from nil import native as n


def _binary_oracle(logits, targets, seed):
    with localcontext() as context:
        context.prec = 1200
        loss, gradients = Decimal(0), []
        weight = Decimal.from_float(seed) / len(logits)
        for score, target in zip(logits, targets):
            x, y = Decimal.from_float(score), Decimal.from_float(target)
            tail = (-abs(x)).exp()
            probability = 1 / (1 + tail) if x >= 0 else tail / (1 + tail)
            loss += (max(x, 0) - x * y) + (1 + tail).ln()
            gradients.append(float(weight * (probability - y)))
        return float(loss / len(logits)), gradients


def _categorical_oracle(logits, targets, seed):
    with localcontext() as context:
        context.prec = 1200
        loss, gradients = Decimal(0), []
        weight = Decimal.from_float(seed) / len(logits)
        for values, label in zip(logits, targets):
            row = list(map(Decimal.from_float, values))
            maximum = max(row)
            exps = [(value - maximum).exp() for value in row]
            normalizer = sum(exps)
            loss += (maximum - row[label]) + normalizer.ln()
            gradients.append([
                float(weight * (term / normalizer - (index == label)))
                for index, term in enumerate(exps)
            ])
        return float(loss / len(logits)), gradients


@pytest.mark.parametrize(("values", "labels", "seed"), [
    ([40., -40.], [1., 0.], 1.),
    ([750., -750.], [1., 0.], -1e308),
    ([1e308, -1e308], [0., 1.], 1e308),
    ([math.ulp(0.), -math.ulp(0.)], [.5, .5], 1e308),
    ([-1000., 0.], [math.ulp(0.), .5], 1e308),
    ([-20., -.1, .1, 7.], [.3, .74, .51, .69], -17.),
    ([.5], [0.], math.ulp(0.)),
])
def test_binary_loss_and_seeded_vjp_match_decimal(values, labels, seed):
    leaf = n.Tensor([values], requires_grad=True)
    outcome = n.binary_cross_entropy(leaf, n.Tensor([labels]))
    outcome.backward(seed)
    loss, gradient = _binary_oracle(values, labels, seed)
    assert outcome.shape == (1, 1)
    assert outcome.item() == pytest.approx(loss, rel=1e-12, abs=0)
    assert leaf.grad[0] == pytest.approx(gradient, rel=1e-12, abs=0)


@pytest.mark.parametrize(("values", "labels", "seed"), [
    ([[40., 0.], [-40., 0.]], [0, 1], 1.),
    ([[750., 0., 0.], [-760., -10., -710.]], [0, 1], -1e308),
    ([[1e308, -1e308], [0., 0.]], [1, 0], 1.),
    ([[1e308, -1e308, 1e308]], [0], 1e308),
    ([[0., -745., -745., -745.]], [0], 1.),
    ([[0., -746., -746., -746., -746.]], [0], 1.),
    ([[0.], [-40.]], [0, 0], 3.),
])
def test_categorical_loss_and_seeded_vjp_match_decimal(values, labels, seed):
    leaf = n.Tensor(values, requires_grad=True)
    outcome = n.cross_entropy(leaf, labels)
    outcome.backward(seed)
    loss, gradients = _categorical_oracle(values, labels, seed)
    assert outcome.shape == (1, 1)
    assert outcome.item() == pytest.approx(loss, rel=1e-12, abs=0)
    for actual, expected in zip(leaf.grad, gradients):
        assert actual == pytest.approx(expected, rel=1e-12, abs=0)


def test_rank_three_labels_and_randomized_seeded_categorical_vjp():
    rng = Random(310)
    count, classes = 6, 4
    values = [[rng.uniform(-40, 40) for _ in range(classes)] for _ in range(count)]
    labels = [rng.randrange(classes) for _ in range(count)]
    leaf = n.Tensor(values, shape=(2, 3, classes), requires_grad=True)
    outcome = n.cross_entropy(leaf, [labels[:3], labels[3:]])
    outcome.backward(-3.)
    loss, gradients = _categorical_oracle(values, labels, -3.)
    assert outcome.shape == ()
    assert outcome.item() == pytest.approx(loss, rel=1e-12, abs=0)
    for actual, expected in zip(leaf.grad[0] + leaf.grad[1], gradients):
        assert actual == pytest.approx(expected, rel=1e-12, abs=0)


@pytest.mark.parametrize(("operation", "targets"), [
    (n.binary_cross_entropy, [[1., 0.]]),
    (n.cross_entropy, [0]),
])
def test_native_losses_check_for_mutated_logits_before_updating_gradient(operation, targets):
    leaf = n.Tensor([[40., 0.]], requires_grad=True)
    leaf.backward([[2., -3.]])
    loss = operation(leaf * 2, targets)
    leaf.assign([[0., 40.]])
    with pytest.raises(RuntimeError, match="changed"):
        loss.backward(-7.)
    assert leaf.grad == ((2., -3.),)
