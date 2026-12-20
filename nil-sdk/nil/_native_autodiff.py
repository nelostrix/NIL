"""Functional first-order reverse derivatives and bounded native Jacobians."""

from collections.abc import Callable
from contextlib import contextmanager
from weakref import WeakSet

from . import _native_tensor as engine
from ._native_tensor import Tensor


def _check_inputs(function, primals):
    if (engine._forward_tangents.get() is not None or engine._reverse_activity.get() is not None
            or engine._custom_callback_active.get()):
        raise RuntimeError('Native transforms do not support nested differentiation')
    if not callable(function):
        raise TypeError('Differentiated function must be callable')
    if not isinstance(primals, (tuple, list)) or not primals or not all(
            isinstance(primal, Tensor) for primal in primals):
        raise TypeError('Primals must be a nonempty sequence of native tensors')
    if any(primal.dtype != 'float64' for primal in primals):
        raise NotImplementedError('Native reverse transforms require float64 tensors')


@contextmanager
def _record(function, primals):
    inputs = tuple(Tensor(primal._flat, shape=primal.shape, requires_grad=True) for primal in primals)
    active = WeakSet(inputs)
    token = engine._reverse_activity.set(active)
    try:
        output = function(*inputs)
        if not isinstance(output, Tensor):
            raise TypeError('Differentiated function must return one native Tensor')
        order = engine._reverse_order(output, active) if output in active else ()
        assignment_marker = engine._assignment_marker
        engine._check_saved_versions(order)
        yield inputs, output, active, order
        if engine._assignment_marker is not assignment_marker:
            engine._check_saved_versions(order)
    finally:
        engine._reverse_activity.reset(token)


def vjp(
    function: Callable[..., Tensor],
    primals: tuple[Tensor, ...] | list[Tensor],
    cotangent: object,
) -> tuple[Tensor, tuple[Tensor, ...]]:
    """Return the detached output and gradients for explicit arguments only."""
    _check_inputs(function, primals)
    with _record(function, primals) as (inputs, output, active, order):
        seed = engine._backward_seed(output, cotangent)
        gradients = engine._reverse_gradients(output, seed, order, active) if order else {}
        return output.detach(), tuple(
            Tensor(gradients[primal], shape=primal.shape) if primal in gradients
            else Tensor([0.] * primal.numel(), shape=primal.shape)
            for primal in inputs
        )


def _block_shapes(output, primals, flatten):
    if output.numel() * sum(primal.numel() for primal in primals) > engine.MAX_ELEMENTS:
        raise ValueError('Jacobian exceeds the 100,000-element total output budget')
    if flatten:
        return tuple((output.numel(), primal.numel()) for primal in primals)
    if any(output.ndim + primal.ndim > engine.MAX_RANK for primal in primals):
        raise ValueError('Jacobian block rank exceeds eight; use flatten=True')
    return tuple(output.shape + primal.shape for primal in primals)


def _identity_seed(size, index):
    seed = [0.] * size
    seed[index] = 1.
    return seed


def _reverse_jacobian(function, primals, flatten):
    with _record(function, primals) as (inputs, output, active, order):
        shapes = _block_shapes(output, primals, flatten)
        zeros = tuple((0.,) * primal.numel() for primal in inputs)
        blocks = [[] for _ in inputs]
        if order:
            for row in range(output.numel()):
                seed = _identity_seed(output.numel(), row)
                gradients = engine._reverse_gradients(output, seed, order, active)
                for block, primal, zero in zip(blocks, inputs, zeros):
                    block.extend(gradients.get(primal, zero))
        else:
            blocks = [zero * output.numel() for zero in zeros]
        return output.detach(), tuple(Tensor(block, shape=shape) for block, shape in zip(blocks, shapes))


def _forward_jacobian(function, primals, flatten):
    output = None
    shapes = ()
    blocks = []
    for input_index, primal in enumerate(primals):
        width = primal.numel()
        for column in range(width):
            tangents = [None] * len(primals)
            tangents[input_index] = Tensor(_identity_seed(width, column), shape=primal.shape)
            value, direction = engine.jvp(function, primals, tangents)
            if output is None:
                output = value
                shapes = _block_shapes(output, primals, flatten)
                blocks = [[0.] * (output.numel() * item.numel()) for item in primals]
            elif value.shape != output.shape or value._flat != output._flat:
                raise RuntimeError('Forward Jacobian requires a deterministic primal result')
            block = blocks[input_index]
            for row, derivative in enumerate(direction._flat):
                block[row * width + column] = derivative
    return output, tuple(Tensor(block, shape=shape) for block, shape in zip(blocks, shapes))


def jacobian(
    function: Callable[..., Tensor],
    primals: tuple[Tensor, ...] | list[Tensor],
    *,
    mode: str = 'reverse',
    flatten: bool = False,
) -> tuple[Tensor, tuple[Tensor, ...]]:
    """Return the detached result and one first-order Jacobian block per input."""
    _check_inputs(function, primals)
    if type(flatten) is not bool:
        raise TypeError('Jacobian flatten must be boolean')
    if mode not in ('reverse', 'forward'):
        raise ValueError("Jacobian mode must be 'reverse' or 'forward'")
    if sum(primal.numel() for primal in primals) > engine.MAX_ELEMENTS:
        raise ValueError('Jacobian exceeds the 100,000-element total output budget')
    evaluate = _reverse_jacobian if mode == 'reverse' else _forward_jacobian
    return evaluate(function, tuple(primals), flatten)
