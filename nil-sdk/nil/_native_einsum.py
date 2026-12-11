"""Bounded CPU FP64 Einstein summation with first-order pullbacks."""

from collections import Counter
from itertools import product
import math
import re
from sys import float_info

from ._native_tensor import Tensor, _tracks_grad, checked_shape


_MAX_OPERANDS = 8
_MAX_WORK = 20_000_000
_SUBSCRIPTS = re.compile(r"(?:[a-zA-Z]|\.\.\.)*")


def _labels(subscripts):
    if not _SUBSCRIPTS.fullmatch(subscripts) or subscripts.count("...") > 1:
        raise ValueError("Invalid einsum subscript")
    return re.findall(r"[a-zA-Z]|\.\.\.", subscripts)


def _expand(labels, ellipsis):
    return tuple(axis for label in labels for axis in (ellipsis if label == "..." else (label,)))


def _axes(equation, operands):
    if not isinstance(equation, str):
        raise TypeError("Einsum equation must be a string")
    if len(equation) > 4096:
        raise ValueError("Einsum equation exceeds the reference length limit")
    inputs, arrow, output = "".join(equation.split()).partition("->")
    terms = inputs.split(",")
    if len(terms) != len(operands):
        raise ValueError("Einsum equation must name each operand")
    labels = [_labels(term) for term in terms]
    widths = [tensor.ndim - len(term) + term.count("...") for term, tensor in zip(labels, operands)]
    if any(width < 0 or (width and "..." not in term) for term, width in zip(labels, widths)):
        raise ValueError("Einsum subscript rank differs from operand")
    ellipsis = tuple(range(max(widths)))
    inputs = [_expand(term, ellipsis[len(ellipsis)-width:]) for term, width in zip(labels, widths)]
    occurrences = Counter(label for term in inputs for label in term)
    if arrow:
        output = _expand(_labels(output), ellipsis)
        if len(set(output)) != len(output) or any(label not in occurrences for label in output):
            raise ValueError("Einsum output labels must be unique and appear in the inputs")
    else:
        output = ellipsis + tuple(sorted(label for label, count in occurrences.items()
                                         if isinstance(label, str) and count == 1))
    return inputs, output


def _dimensions(inputs, operands):
    dimensions = {}
    for labels, tensor in zip(inputs, operands):
        local = {}
        for label, size in zip(labels, tensor.shape):
            if label in local and local[label] != size:
                raise ValueError("Einsum diagonal dimensions must be equal")
            local[label] = size
            existing = dimensions.get(label, 1)
            if existing != size and existing != 1 and size != 1:
                raise ValueError("Einsum dimensions cannot broadcast")
            dimensions[label] = max(size, existing)
    return dimensions


def _product(factors, start=1.):
    value = start
    for factor in factors:
        value *= factor
        if not float_info.min <= abs(value) <= float_info.max:
            # A final product can fit even when an intermediate one cannot.
            if not start or 0. in factors:
                return 0.
            fraction, exponent = math.frexp(start)
            for item in factors:
                part, shift = math.frexp(item)
                fraction *= part
                exponent += shift
            try:
                return math.ldexp(fraction, exponent)
            except OverflowError as error:
                raise ValueError("Einsum product exceeds float64 range") from error
    return value


def einsum(equation, *operands):
    """Contract up to eight nonempty native FP64 CPU tensors with first-order gradients."""
    if not 1 <= len(operands) <= _MAX_OPERANDS:
        raise ValueError("Einsum requires one to eight operands")
    if any(not isinstance(tensor, Tensor) for tensor in operands):
        raise TypeError("Einsum operands must be native Tensor objects")
    inputs, output = _axes(equation, operands)
    dimensions = _dimensions(inputs, operands)
    reduced = tuple(label for label in dimensions if label not in output)
    output_shape = checked_shape(tuple(dimensions[label] for label in output))
    reduction_shape = tuple(dimensions[label] for label in reduced)
    # Count index and product work before allocating outputs or iterating.
    arity = len(operands)
    cost = len(output) + len(reduced) + sum(tensor.ndim for tensor in operands) + arity**2 + 1
    if math.prod(output_shape + reduction_shape) * cost > _MAX_WORK:
        raise ValueError("Einsum exceeds the reference work limit")

    axes = {label: index for index, label in enumerate(output + reduced)}
    offsets = [tuple((axes[label], step) for label, size, step
                     in zip(labels, tensor.shape, tensor.strides) if size != 1)
               for labels, tensor in zip(inputs, operands)]
    data = tuple(tensor._flat for tensor in operands)
    output_ranges = tuple(map(range, output_shape))
    reduction_ranges = tuple(map(range, reduction_shape))

    def terms(coordinate):
        for suffix in product(*reduction_ranges):
            index = coordinate + suffix
            positions = tuple(sum(index[axis] * step for axis, step in layout) for layout in offsets)
            yield positions, tuple(values[position] for values, position in zip(data, positions))

    values = [math.fsum(_product(factors) for _, factors in terms(coordinate))
              for coordinate in product(*output_ranges)]

    def backward(seed):
        gradients = {index: [0.] * tensor.numel() for index, tensor in enumerate(operands)
                     if _tracks_grad(tensor)}
        for coordinate, gradient in zip(product(*output_ranges), seed):
            if not gradient:
                continue
            for positions, factors in terms(coordinate):
                for index, target in gradients.items():
                    target[positions[index]] += _product(factors[:index] + factors[index+1:], gradient)
        return [(operands[index], values) for index, values in gradients.items()]

    def propagate(*directions):
        active = [(index, tangent) for index, tangent in enumerate(directions) if tangent is not None]
        return [math.fsum(
            _product(factors[:index] + factors[index+1:], tangent[positions[index]])
            for positions, factors in terms(coordinate)
            for index, tangent in active
        ) for coordinate in product(*output_ranges)]

    return Tensor._op_flat(values, output_shape, operands, backward, jvp=propagate)
