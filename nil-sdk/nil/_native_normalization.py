"""Stable trailing-axis normalization for native CPU tensors."""

import math
from sys import float_info

from ._native_tensor import Tensor, _has_tangent, _tracks_grad, checked_shape


def _normalization_config(normalized_shape, eps):
    shape = checked_shape((normalized_shape,) if type(normalized_shape) is int else normalized_shape)
    if not shape:
        raise ValueError('Layer normalization requires at least one normalized axis')
    if type(eps) not in (int, float) or not math.isfinite(eps) or eps <= 0:
        raise ValueError('Layer normalization epsilon must be finite and positive')
    return shape, float(eps)


def _normalize_row(row, sqrt_eps):
    low, high = min(row), max(row)
    if low >= high * .5 or high <= low * .5:
        # Subtract a common offset exactly when the inputs are close.
        anchor = row[0]
        row = [value - anchor for value in row]
        low, high = low - anchor, high - anchor
    # Scale before subtraction when opposite-sign inputs could overflow.
    scale = max(sqrt_eps, -low, high)
    values = [value / scale for value in row]
    mean = math.fsum(values) / len(row)
    centered = [value - mean for value in values]
    if mean and any(abs(value) <= abs(mean) * 2.**-32 for value in centered):
        # A rounded mean can hide a small but representable centered value.
        from fractions import Fraction

        exact = list(map(Fraction, row))
        exact_mean = sum(exact) / len(row)
        divisor = Fraction(scale)
        centered = [float((value - exact_mean) / divisor) for value in exact]
    variance = math.fsum(value * value for value in centered) / len(row)
    denominator = math.hypot(math.sqrt(variance), sqrt_eps / scale)
    return [value / denominator for value in centered], scale, denominator


def _precise_row_derivative(row, direction, eps):
    # Variance and positive epsilon can differ by about 940 decimal orders.
    from decimal import Context, Decimal, ROUND_HALF_EVEN, localcontext

    with localcontext(Context(prec=1150, rounding=ROUND_HALF_EVEN, Emin=-999999,
                              Emax=999999, traps=[])):
        values = list(map(Decimal.from_float, row))
        seeds = list(map(Decimal.from_float, direction))
        size = len(row)
        mean = sum(values) / size
        centered = [value - mean for value in values]
        variance = sum(value * value for value in centered) / size
        denominator = (variance + Decimal.from_float(eps)).sqrt()
        avg_seed = sum(seeds) / size
        correlation = sum(v * g for v, g in zip(centered, seeds)) / size / denominator
        return [float((seed - avg_seed - value / denominator * correlation) / denominator)
                for seed, value in zip(seeds, centered)]


def _row_derivative(row, normalized, scale, denominator, direction, eps):
    low, high = min(direction), max(direction)
    if not math.isfinite(low) or not math.isfinite(high):
        raise ValueError('Layer normalization requires a finite derivative direction')
    if low == high:
        return [0.] * len(row)
    magnitude = max(-low, high)
    exponent = 0
    if magnitude > 1e290 or magnitude < 1e-290:
        exponent = -math.frexp(magnitude)[1]
    scaled = [math.ldexp(seed, exponent) for seed in direction] if exponent else direction
    if exponent < 0 and any(seed and abs(value) < float_info.min for seed, value in zip(direction, scaled)):
        return _precise_row_derivative(row, direction, eps)
    mean = math.fsum(scaled) / len(row)
    correlation = math.fsum(z * g for z, g in zip(normalized, scaled)) / len(row)
    residual = []
    for z, g in zip(normalized, scaled):
        projection = z * correlation
        delta = (g - mean) - projection
        reference = max(abs(g), abs(mean), abs(projection))
        if reference and abs(delta) <= reference * 2.**-36:
            return _precise_row_derivative(row, direction, eps)
        residual.append(delta)
    scale_fraction, scale_exponent = math.frexp(scale)
    return [math.ldexp(value / denominator / scale_fraction, -scale_exponent - exponent)
            for value in residual]


def layer_norm(values: Tensor, normalized_shape: int | tuple[int, ...] | list[int],
               weight: Tensor | None = None, bias: Tensor | None = None, *,
               eps: float = 1e-5) -> Tensor:
    """Normalize trailing dimensions with population variance and optional affine tensors."""
    shape, eps = _normalization_config(normalized_shape, eps)
    if not isinstance(values, Tensor):
        raise TypeError('Layer normalization requires a native Tensor')
    if values.ndim < len(shape) or values.shape[-len(shape):] != shape:
        raise ValueError('Layer normalization shape must match the trailing input dimensions')
    for name, parameter in (('weight', weight), ('bias', bias)):
        if parameter is not None and (not isinstance(parameter, Tensor) or parameter.shape != shape):
            raise ValueError(f'Layer normalization {name} must be a native Tensor of the normalized shape')
        if parameter is not None and parameter.dtype != values.dtype:
            raise ValueError(f'Layer normalization {name} must match the input dtype')

    width = math.prod(shape)
    sqrt_eps = math.sqrt(eps)
    source = values._flat
    active = _tracks_grad(values) or _has_tangent(values)
    normalized, factors = [], []
    for start in range(0, len(source), width):
        row = source[start:start + width]
        result, scale, denominator = _normalize_row(row, sqrt_eps)
        normalized.extend(result)
        if active:
            factors.append((scale, denominator))

    def propagate(direction):
        output = []
        for index, (scale, denominator) in enumerate(factors):
            start = index * width
            end = start + width
            output.extend(_row_derivative(source[start:end], normalized[start:end], scale,
                                          denominator, direction[start:end], eps))
        return output

    result = Tensor._op_flat(normalized, values.shape, (values,),
                             lambda g: [(values, propagate(g))], jvp=propagate, fp32=True)
    if weight is not None:
        result = result * weight
    if bias is not None:
        result = result + bias
    return result
