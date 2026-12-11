"""Native forward-mode checks using independent numerical derivatives."""

import math
from random import Random
import shutil
import sys

import pytest

from nil import native as n
from nil._native_tensor import unpack


def _flat(tensor):
    return unpack(tensor.data)[1]


def _check_difference(function, primals, directions, epsilon=1e-5):
    value, tangent = n.jvp(function, primals, directions)

    def shifted(sign):
        shifted_inputs = [
            n.Tensor([a + sign * epsilon * b for a, b in zip(_flat(primal), _flat(direction))],
                     shape=primal.shape)
            for primal, direction in zip(primals, directions)
        ]
        return _flat(function(*shifted_inputs))

    numerical = [(plus - minus) / (2 * epsilon) for plus, minus in zip(shifted(1), shifted(-1))]
    assert tangent.shape == value.shape
    assert _flat(tangent) == pytest.approx(numerical, rel=1e-6, abs=1e-9)
    return value, tangent


def test_jvp_runs_once_and_leaves_reverse_gradients_unchanged():
    weight = n.Tensor([3., 5.], shape=(2,), requires_grad=True)
    source = n.Tensor([1., 2.], shape=(2,), requires_grad=True)
    weight.backward([7., 9.])
    source.backward([2., -3.])
    calls = []

    def loss(x):
        calls.append(x.shape)
        return (x * weight).sum()

    value, derivative = n.jvp(loss, (source,), ([.5, -1.],))
    assert calls == [(2,)]
    assert (value.item(), derivative.item()) == (13., -3.5)
    assert not value.requires_grad and not derivative.requires_grad
    assert weight.grad == (7., 9.) and source.grad == (2., -3.)


def test_same_primal_in_two_positions_gets_independent_tangents():
    scalar = n.Tensor(2., shape=())
    value, derivative = n.jvp(lambda x, y: (x * y) + x, (scalar, scalar), (9., -2.))
    assert (value.item(), derivative.item()) == (6., 23.)


def test_broadcast_layout_reductions_and_activation_duality():
    rng = Random(193)
    base = n.Tensor([rng.uniform(.3, 1.2) for _ in range(12)], shape=(2, 2, 3), requires_grad=True)
    bias = n.Tensor([.6, .8, 1.], shape=(1, 1, 3), requires_grad=True)
    tx = n.Tensor([rng.uniform(-1., 1.) for _ in range(12)], shape=base.shape)
    ty = n.Tensor([.6, -.3, .2], shape=bias.shape)

    def evaluate(x, y):
        t = ((3. / (x + y)).log().exp() + (x - y).relu().sigmoid()) ** 1.5
        t = t.tanh().transpose(0, 1)[:, ::-1, :].take([2, 0, 2], axis=-1)
        return t.mean(axis=1, keepdims=True).reshape(2, 3).sum(axis=0)

    value, derivative = _check_difference(evaluate, (base, bias), (tx, ty))
    output_seed = [.2, -.7, .4]
    evaluate(base, bias).backward(output_seed)
    inner = math.fsum(a * b for a, b in zip(output_seed, _flat(derivative)))
    source_inner = math.fsum(a * b for a, b in zip(unpack(base.grad)[1], _flat(tx)))
    bias_inner = math.fsum(a * b for a, b in zip(unpack(bias.grad)[1], _flat(ty)))
    assert inner == pytest.approx(source_inner + bias_inner, rel=1e-12, abs=1e-12)
    assert value.shape == (3,)


def test_batched_matmul_and_log_softmax_match_torch_forward_mode():
    torch = pytest.importorskip('torch')
    rng = Random(11)
    shapes = (2, 1, 3, 4), (3, 4, 2)
    raw = [[rng.uniform(-1., 1.) for _ in range(math.prod(shape))] for shape in shapes]
    directions = [[rng.uniform(-1., 1.) for _ in range(math.prod(shape))] for shape in shapes]
    native_inputs = tuple(n.Tensor(values, shape=shape) for values, shape in zip(raw, shapes))
    native_seeds = tuple(n.Tensor(values, shape=shape) for values, shape in zip(directions, shapes))
    torch_inputs = tuple(torch.tensor(values, dtype=torch.float64).reshape(shape)
                         for values, shape in zip(raw, shapes))
    torch_seeds = tuple(torch.tensor(values, dtype=torch.float64).reshape(shape)
                        for values, shape in zip(directions, shapes))

    actual, tangent = n.jvp(lambda a, b: ((a @ b).tanh() ** 2).log_softmax(axis=-1),
                            native_inputs, native_seeds)
    expected, reference = torch.func.jvp(
        lambda a, b: ((a @ b).tanh() ** 2).log_softmax(dim=-1), torch_inputs, torch_seeds)
    assert _flat(actual) == pytest.approx(expected.flatten().tolist(), rel=1e-12, abs=1e-12)
    assert _flat(tangent) == pytest.approx(reference.flatten().tolist(), rel=1e-12, abs=1e-12)


def test_causal_attention_and_einsum_forward_derivatives():
    rng = Random(9)
    shapes = (1, 2, 3, 2), (1, 1, 3, 2), (1, 2, 3, 4)

    def tensors():
        return tuple(n.Tensor([rng.uniform(-1., 1.) for _ in range(math.prod(shape))],
                              shape=shape) for shape in shapes)

    def model(q, k, v):
        attended = n.scaled_dot_product_attention(q, k, v, causal=True)
        return n.einsum('...tf,...tf->...f', attended, v)

    _check_difference(model, tensors(), tensors())


def test_sparse_jvp_coalesces_duplicates_without_implicit_densification():
    values = n.Tensor([2., 3., 4.], shape=(3,))
    dense = n.Tensor([[1.], [2.]])

    def model(weights, x):
        sparse = n.SparseCOO([(0, 1), (0, 1), (1, 0)], weights, (2, 2)).to_csr()
        return sparse @ x

    value, tangent = n.jvp(model, (values, dense), ([.1, .2, .3], [[.5], [-.25]]))
    assert _flat(value) == (10., 4.)
    assert _flat(tangent) == pytest.approx((-.65, 2.3), abs=1e-12)

    _, tangent = n.jvp(lambda weights: n.SparseCSR([0, 1, 3], [0, 1, 1], weights, (2, 2)).to_dense(),
                       (values,), ([.1, .2, .3],))
    assert _flat(tangent) == pytest.approx((.1, 0., 0., .5))
    _, zero = n.jvp(lambda x: n.SparseCOO([], [], (2, 2)) @ x, (dense,), ([[1.], [2.]],))
    assert zero.data == ((0.,), (0.,))


def test_forward_losses_against_finite_differences_and_saturated_tails():
    logits = n.Tensor([[.2, -.3, 1.], [.1, .8, -.7]])
    tangent = n.Tensor([[.3, -.6, .1], [-.4, .2, .6]])
    _check_difference(lambda x: n.cross_entropy(x, [1, 0]), (logits,), (tangent,))
    _check_difference(lambda x: n.binary_cross_entropy(x, [[.2, 1., 0.], [.9, 0., 1.]]),
                      (logits,), (tangent,))
    tail_logits = n.Tensor([[40., 0.]])
    _, ce = n.jvp(lambda x: n.cross_entropy(x, [0]), (tail_logits,), ([[1., 0.]],))
    _, bce = n.jvp(lambda x: n.binary_cross_entropy(x, [[1., .5]]), (tail_logits,), ([[1., 0.]],))
    assert ce.item() == pytest.approx(-math.exp(-40), rel=1e-12, abs=0)
    assert bce.item() == pytest.approx(-math.exp(-40) / 2, rel=1e-12, abs=0)
    with pytest.raises(ValueError, match='targets are constant'):
        n.jvp(n.binary_cross_entropy, (tail_logits, n.Tensor([[1., .5]])),
              (None, [[1., 0.]]))


def test_custom_pushforward_and_unsupported_rule():
    x = n.Tensor(3., shape=())

    def evaluate(value, pushforward=None):
        return n.custom_vjp(value, forward=lambda a: a**3,
                            pullback=lambda seed, saved, output: (seed * 3 * saved[0]**2,),
                            pushforward=pushforward)

    p, t = n.jvp(lambda value: evaluate(
        value, lambda directions, saved, output: 3 * saved[0]**2 * directions[0]),
        (x,), (2.,))
    assert (p.item(), t.item()) == (27., 54.)
    with pytest.raises(NotImplementedError, match='needs a pushforward'):
        n.jvp(evaluate, (x,), (2.,))
    with pytest.raises(ValueError, match='shape'):
        n.jvp(lambda value: evaluate(value, lambda *args: [3.]), (x,), (2.,))


def test_extreme_division_and_products_can_cancel_overflowing_partials():
    x = n.Tensor(1e-309, shape=())
    quotient, derivative = n.jvp(lambda a, b: a / b, (x, x), (1., 1.))
    assert quotient.item() == 1. and derivative.item() == 0.
    x = n.Tensor(math.ldexp(1., 600), shape=())
    y = n.Tensor(math.ldexp(1., 400), shape=())
    _, derivative = n.jvp(lambda a, b: a * b, (x, y), (math.ldexp(1., 700), -math.ldexp(1., 500)))
    # Both exact partials have magnitude 2**1100.
    assert derivative.item() == 0.


def test_jvp_can_detach_but_refuses_scalar_escape_mutation_and_nested_derivatives():
    x = n.Tensor(2., shape=(), requires_grad=True)
    _, zero = n.jvp(lambda value: value.detach() * 3, (x,), (1.,))
    assert zero.item() == 0.
    for unpack_value in (lambda a: a.item(), lambda a: a.data, lambda a: a.tolist()):
        with pytest.raises(RuntimeError, match='Cannot read values'):
            n.jvp(unpack_value, (x,), (1.,))
    with pytest.raises(RuntimeError, match='without tensor mutations'):
        n.jvp(lambda a: x.assign(3.), (x,), (1.,))
    with pytest.raises(RuntimeError, match='nested differentiation'):
        n.jvp(lambda a: n.jvp(lambda y: y, (a,), (1.,))[0], (x,), (1.,))
    with pytest.raises(ValueError, match='tangent shape'):
        n.jvp(lambda a: a, (x,), ([1.],))
    (x**2).backward()
    assert x.grad == 4.


@pytest.mark.skipif(sys.platform not in ('linux', 'darwin') or not shutil.which('cc'),
                    reason='requires supported native C compiler')
def test_jvp_uses_explicit_native_c_matmul(tmp_path):
    kernel = n.load_cpu_kernel(n.build_cpu_kernel(tmp_path / 'kernel'))
    a, b = n.Tensor([[2., 3.]]), n.Tensor([[4.], [5.]])
    p, t = n.jvp(lambda x, y: x.matmul(y, kernel=kernel), (a, b), ([[1., -2.]], [[2.], [3.]]))
    assert (p.item(), t.item()) == (23., 7.)
