"""Owned CPU tensors and first-order gradients. No optional imports or implicit views."""
from array import array
from contextlib import contextmanager
from contextvars import ContextVar
import itertools
import math
from sys import float_info
from weakref import WeakKeyDictionary

MAX_ELEMENTS = 100000
MAX_RANK = 8
_custom_callback_active = ContextVar('nil_native_custom_callback', default=False)
_forward_tangents = ContextVar('nil_native_forward_tangents', default=None)
_reverse_activity = ContextVar('nil_native_reverse_activity', default=None)
_assignment_marker = object()
_released_vjp = object()


def checked_shape(shape):
    if not isinstance(shape, (list, tuple)) or len(shape) > MAX_RANK:
        raise ValueError('Shape must have at most eight dimensions')
    shape = tuple(shape)
    if any(type(size) is not int or size <= 0 for size in shape):
        raise ValueError('Dimensions must be positive integers; empty tensors are unsupported')
    if math.prod(shape) > MAX_ELEMENTS:
        raise ValueError('Tensor exceeds 100,000-element reference limit')
    return shape


def unpack(data, depth=0):
    if type(data) in (int, float):
        if not math.isfinite(data):
            raise ValueError('Tensor values must be finite numbers')
        return (), (float(data),)
    if not isinstance(data, (list, tuple)) or not data or depth >= MAX_RANK:
        raise ValueError('Use nonempty rectangular built-in arrays, rank <=8')
    if type(data) in (list, tuple) and type(data[0]) in (float, int) and len(data) <= MAX_ELEMENTS:
        # Native operations usually produce flat FP64 arrays. Validate and copy
        # these without recursively inferring the shape of every scalar.
        flat = []
        for value in data:
            kind = type(value)
            if kind is int:
                value = float(value)
            elif kind is not float:
                break
            if not math.isfinite(value):
                raise ValueError('Tensor values must be finite numbers')
            flat.append(value)
        else:
            return (len(flat),), tuple(flat)
    shape = None
    flat = []
    for child in data:
        child_shape, values = unpack(child, depth + 1)
        if shape is None:
            shape = child_shape
        if child_shape != shape:
            raise ValueError('Ragged tensor input')
        flat.extend(values)
        if len(flat) > MAX_ELEMENTS:
            raise ValueError('Tensor exceeds 100,000-element reference limit')
    return (len(data),) + shape, tuple(flat)


def nest(flat, shape):
    if not shape:
        return flat[0]
    if len(shape) == 1:
        return tuple(flat)
    width = math.prod(shape[1:])
    return tuple(nest(flat[start:start + width], shape[1:]) for start in range(0, len(flat), width))


def strides(shape):
    return tuple(math.prod(shape[index + 1:]) for index in range(len(shape)))


def coordinates(shape):
    return itertools.product(*(range(size) for size in shape))


def _matrix_product(left, right, rows, inner, columns, kernel):
    if isinstance(left, array):
        return _matrix_product_f32(left, right, rows, inner, columns, kernel)
    if kernel is not None:
        return kernel.matmul(left, right, rows, inner, columns)
    return [sum(left[i*inner+p]*right[p*columns+j] for p in range(inner))
            for i in range(rows) for j in range(columns)]


def _transpose_matrix(values, rows, columns):
    transposed = (values[row * columns + column] for column in range(columns) for row in range(rows))
    return array('f', transposed) if isinstance(values, array) else list(transposed)


def _require_fp32_kernel(kernel):
    if not callable(getattr(kernel, 'matmul_f32', None)) or not callable(getattr(kernel, 'add_f32', None)):
        raise ValueError('Float32 matmul requires a newly built native CPU kernel')


def _matrix_product_f32(left, right, rows, inner, columns, kernel, *, transpose_a=False, transpose_b=False):
    output = array('f', [0]) * (rows * columns)
    kernel.matmul_f32(left, right, output, rows, inner, columns, transpose_a, transpose_b)
    return output


def _float32(values):
    flat = array('f', values)
    if flat.itemsize != 4 or not all(map(math.isfinite, flat)):
        raise ValueError('Expected finite values representable in native float32')
    return flat


def _copy_float32_buffer(data):
    view = memoryview(data)
    if view.format != 'f' or view.itemsize != 4 or view.ndim != 1 or not view.c_contiguous:
        raise ValueError('Expected a contiguous, flat native float32 buffer')
    if not 1 <= len(view) <= MAX_ELEMENTS:
        raise ValueError('Float32 buffer must contain 1 to 100,000 elements')
    flat = array('f')
    flat.frombytes(view.cast('B'))
    if not all(map(math.isfinite, flat)):
        raise ValueError('Expected finite values representable in native float32')
    return flat


def broadcast_shape(left, right):
    width = max(len(left), len(right))
    a = (1,) * (width - len(left)) + left
    b = (1,) * (width - len(right)) + right
    if any(x != y and x != 1 and y != 1 for x, y in zip(a, b)):
        raise ValueError('Incompatible broadcast shape')
    return checked_shape(tuple(max(x, y) for x, y in zip(a, b)))


def broadcast_map(shape, target):
    offset = len(target) - len(shape)
    steps = strides(shape)
    return [sum((0 if size == 1 else coordinate[offset + i]) * steps[i]
                for i, size in enumerate(shape)) for coordinate in coordinates(target)]


def same_shape_values(data, shape):
    inferred, flat = unpack(data)
    if len(shape) == 2:
        if not inferred:
            inferred = (1, 1)
        elif len(inferred) == 1:
            inferred = (1,) + inferred
    if inferred != shape:
        raise ValueError('Assigned or gradient shape differs')
    return flat


def _mean_values(values):
    count = len(values)
    try:
        return math.fsum(values) / count
    except OverflowError:
        # A finite mean may have an unrepresentable intermediate sum.
        from fractions import Fraction

        return float(sum(map(Fraction, values)) / count)


def _divisor_vjp(gradient, numerator, denominator):
    if not gradient or not numerator:
        return 0.0
    grad_fraction, grad_exponent = math.frexp(gradient)
    num_fraction, num_exponent = math.frexp(numerator)
    den_fraction, den_exponent = math.frexp(denominator)
    # Compute -g*a/b² without squaring or inverting b at its original scale.
    mantissa = -(grad_fraction * num_fraction) / (den_fraction * den_fraction)
    try:
        return math.ldexp(mantissa, grad_exponent + num_exponent - 2 * den_exponent)
    except OverflowError as error:
        raise ValueError('Division gradient exceeds float64 range') from error


def _division_jvp(da, db, a, b):
    if not db:
        return da / b
    if not da:
        return _divisor_vjp(db, a, b)
    correction = (a / b) * db
    remainder = da - correction
    derivative = remainder / b
    if math.isfinite(derivative) and abs(remainder) > max(abs(da), abs(correction)) * 1e-8:
        return derivative
    from fractions import Fraction

    da, db, a, b = map(Fraction, (da, db, a, b))
    return float((da * b - a * db) / (b * b))


def _multiplication_jvp(da, db, a, b):
    derivative = da * b + a * db
    if math.isfinite(derivative):
        return derivative
    from fractions import Fraction

    return float(Fraction(da) * Fraction(b) + Fraction(a) * Fraction(db))


def _weighted_exp(gradient, exponent, scale=1.):
    if not gradient:
        return gradient
    if exponent == -math.inf:
        return math.copysign(0., gradient)
    if exponent >= -700:
        return gradient * (math.exp(exponent) * scale)
    # Apply the seed before narrowing a tiny derivative to FP64.
    return math.copysign(math.exp(exponent + math.log(abs(gradient)) + math.log(scale)), gradient)


def _activation_vjp(gradient, exponent, scale):
    if exponent < -700:
        return _weighted_exp(gradient, exponent, scale)
    tail = math.exp(exponent)
    return gradient * (scale * tail / (1 + tail) ** 2)


def _log_normalizer(scores):
    pivot = max(range(len(scores)), key=scores.__getitem__)
    peak = scores[pivot]
    shifts = [score - peak for score in scores]
    competitors = shifts[:pivot] + shifts[pivot + 1:]
    tail_peak = max(competitors, default=-math.inf)
    if tail_peak >= -700.:
        tail = math.fsum(math.exp(shift) for shift in competitors)
        return shifts, pivot, 0., tail, tail
    tail_mass = (math.fsum(math.exp(shift - tail_peak) for shift in competitors)
                 if tail_peak != -math.inf else 1.)
    tail = _weighted_exp(1., tail_peak, tail_mass)
    return shifts, pivot, tail_peak, tail_mass, tail


@contextmanager
def _decimal_normalization(seeds, scores, peak):
    # The full FP64 range spans 632 decimal digits. Keep both ends when
    # restoring a shared scale would discard the smallest directions.
    from decimal import Context, Decimal, ROUND_HALF_EVEN, localcontext

    with localcontext(Context(prec=800, rounding=ROUND_HALF_EVEN, Emin=-999999,
                              Emax=999999, traps=[])):
        peak = Decimal.from_float(peak)
        weights = [(Decimal.from_float(score) - peak).exp() for score in scores]
        total = sum(weights)
        directions = list(map(Decimal.from_float, seeds))
        yield directions, weights, total


def _softmax_decimal_derivative(seeds, indexes, pivot, logits, output):
    with _decimal_normalization(seeds, (logits[i] for i in indexes), logits[pivot]) as row:
        directions, weights, total = row
        mean = sum(value * weight for value, weight in zip(directions, weights)) / total
        for i, direction, weight in zip(indexes, directions, weights):
            output[i] = float((direction - mean) * (weight / total))


def _softmax_rows(logits, groups):
    """Normalize specified groups of flat logits and retain derivative metadata."""
    probabilities = [0.] * len(logits)
    normalizers = []
    for group in groups:
        if not group:
            raise ValueError('Every softmax group must retain at least one element')
        pivot = max(group, key=logits.__getitem__)
        peak = logits[pivot]
        exps = [math.exp(logits[i] - peak) for i in group]
        total = math.fsum(exps)
        normalizers.append((pivot, 1. / total, min(exps) >= float_info.min * total))
        for i, exp_value in zip(group, exps):
            probabilities[i] = exp_value / total

    return probabilities, normalizers


def _softmax_pullback(gradient, groups, logits, probabilities, normalizers):
    output = [0.] * len(probabilities)
    for group, (pivot, inverse, normal) in zip(groups, normalizers):
        _softmax_row_derivative(gradient, group, pivot, logits, probabilities, inverse, normal, output)
    return output


def _softmax_row_derivative(gradient, indexes, pivot, logits, probabilities, inverse, normal, output):
    if len(indexes) == 1:
        return
    seeds = [gradient[i] for i in indexes]
    low, high = min(seeds), max(seeds)
    magnitude = max(abs(low), abs(high))
    if not math.isfinite(magnitude):
        raise ValueError('Softmax derivative requires a finite direction')
    if low == high:
        return
    # Reserve headroom for subtracting opposite-sign directions. Lift a
    # uniformly tiny direction before products narrow it to subnormal FP64.
    exponent = -2 if magnitude > float_info.max / 4 else 64 if magnitude < 2**-958 else 0
    if exponent < 0 and any(0 < abs(seed) <= 4 * float_info.min for seed in seeds):
        _softmax_decimal_derivative(seeds, indexes, pivot, logits, output)
        return
    scaled = [math.ldexp(seed, exponent) for seed in seeds] if exponent else seeds
    pivot_seed = math.ldexp(gradient[pivot], exponent)
    # If the directions are close, centering removes a common offset
    # without losing low bits in the subtraction.
    anchor = pivot_seed if low >= high * .5 or high <= low * .5 else 0.
    centered = [value - anchor for value in scaled] if anchor else scaled
    if normal and inverse < .5 and not exponent:
        mean = math.fsum(value * probabilities[i] for i, value in zip(indexes, centered))
        threshold = abs(mean) * 2.**-40
        for i, value in zip(indexes, centered):
            delta = value - mean
            if threshold and abs(delta) <= threshold:
                _softmax_decimal_derivative(seeds, indexes, pivot, logits, output)
                return
            output[i] = probabilities[i] * delta
        return
    peak = logits[pivot]

    def weighted(index, value, scale=1.):
        probability = probabilities[index]
        if probability >= float_info.min:
            return value * (probability * scale)
        return _weighted_exp(value, logits[index] - peak, inverse * scale)

    restore = math.ldexp(1., -exponent)
    if len(indexes) == 2:
        other = 1 if indexes[0] == pivot else 0
        derivative = weighted(indexes[other], scaled[other] - pivot_seed, inverse * restore)
        output[indexes[other]], output[pivot] = derivative, -derivative
        return

    mean = math.fsum(weighted(i, value) for i, value in zip(indexes, centered))
    threshold = abs(mean) * 2.**-40
    for i, value in zip(indexes, centered):
        delta = value - mean
        if threshold and abs(delta) <= threshold:
            _softmax_decimal_derivative(seeds, indexes, pivot, logits, output)
            return
        output[i] = weighted(i, delta, restore)
    if inverse >= .5:
        # Compute the peak's complementary mass term directly so a
        # rounded-to-one probability cannot erase its derivative.
        differences = [value - pivot_seed for value in scaled]
        terms = [weighted(i, value) for i, value in zip(indexes, differences)]
        if all(abs(term) < float_info.min for term in terms):
            # Tiny terms can round away individually but still sum to a
            # representable pivot derivative. Lift them before summation.
            lifted = math.fsum(weighted(i, value, 2.**64) for i, value in zip(indexes, differences))
            output[pivot] = math.ldexp(-lifted * inverse, -64 - exponent)
        else:
            output[pivot] = weighted(pivot, -math.fsum(terms), restore)


def _log_softmax_decimal_derivative(seeds, scores, pivot, transpose):
    with _decimal_normalization(seeds, scores, scores[pivot]) as row:
        directions, weights, total = row
        if transpose:
            direction_sum = sum(directions)
            return [float(g - direction_sum * (w / total)) for g, w in zip(directions, weights)]
        mean = sum(g * w for g, w in zip(directions, weights)) / total
        return [float(g - mean) for g in directions]


def _log_softmax_row_derivative(seeds, indexes, logits, normalization, transpose):
    shifts, pivot, tail_peak, tail_mass, tail = normalization
    width = len(seeds)
    low, high = min(seeds), max(seeds)
    magnitude = max(abs(low), abs(high))
    if not math.isfinite(magnitude):
        raise ValueError('Log-softmax derivative requires a finite direction')
    if width == 1 or not magnitude or (not transpose and low == high):
        return [0.] * width

    def precise():
        return _log_softmax_decimal_derivative(seeds, [logits[i] for i in indexes], pivot, transpose)

    # Reserve space for the unweighted reverse sum or the centered forward
    # differences. Lift tiny seeds so the final scaling does the rounding.
    limit = float_info.max / (4 * width if transpose else 4)
    exponent = 0
    if magnitude > limit:
        exponent = -2 - ((width - 1).bit_length() if transpose else 0)
        if any(0 < abs(seed) < math.ldexp(float_info.min, -exponent) for seed in seeds):
            return precise()
    elif magnitude < 2**-958:
        exponent = 64
    scaled = [math.ldexp(seed, exponent) for seed in seeds] if exponent else seeds
    inverse = 1 / (1 + tail)
    restore = math.ldexp(1., -exponent)
    probabilities = [math.exp(shift) * inverse for shift in shifts]
    centered = None
    if not transpose:
        # Sterbenz subtraction removes a large common offset in close seeds.
        anchor = scaled[pivot] if low >= high * .5 or high <= low * .5 else 0.
        centered = [direction - anchor for direction in scaled] if anchor else scaled

    if not exponent and tail > 1. and min(shifts) >= -680.:
        if transpose:
            total = math.fsum(scaled)
            expected = [p * total for p in probabilities]
            residual = [g - weight for g, weight in zip(scaled, expected)]
            cancelled = any(weight and abs(delta) <= abs(weight) * 2.**-40
                            for delta, weight in zip(residual, expected))
        else:
            mean = math.fsum(direction * p for direction, p in zip(centered, probabilities))
            residual = [direction - mean for direction in centered]
            threshold = abs(mean) * 2.**-40
            cancelled = threshold and any(abs(delta) <= threshold for delta in residual)
        return precise() if cancelled else residual

    def weighted(i, value, scale=1.):
        p = probabilities[i]
        if p >= float_info.min:
            return value * (p * scale)
        return _weighted_exp(value, shifts[i], inverse * scale)

    if transpose:
        total = math.fsum(scaled)
        result = []
        for i, value in enumerate(scaled):
            if i == pivot:
                # (1 - p_max) * g_max - p_max * sum(other g), retaining
                # the first term even when the dominant p rounds to one.
                others = math.fsum(scaled[:pivot] + scaled[pivot + 1:])
                if not others:
                    result.append(_weighted_exp(value, tail_peak, tail_mass * inverse * restore))
                    continue
                left = _weighted_exp(value, tail_peak, tail_mass * inverse)
                right = inverse * others
            elif not value:
                result.append(-weighted(i, total, restore))
                continue
            else:
                left, right = value, weighted(i, total)
            delta = left - right
            if ((right and abs(delta) <= abs(right) * 2.**-40)
                    or (exponent < 0 and abs(left) < float_info.min and abs(right) < float_info.min)):
                return precise()
            result.append(math.ldexp(delta, -exponent))
        return result

    mean = math.fsum(weighted(i, direction) for i, direction in enumerate(centered))
    threshold = abs(mean) * 2.**-40
    deltas = [direction - mean for direction in centered]
    if ((threshold and any(abs(delta) <= threshold for delta in deltas))
            or (abs(mean) < float_info.min and min(shifts) < -700)):
        return precise()
    if inverse >= .5:
        # The peak's direction can be close to the weighted mean even
        # when the remaining directions span a wide range.
        anchor = scaled[pivot]
        terms = [weighted(i, anchor - direction) for i, direction in enumerate(scaled) if i != pivot]
        complement = math.fsum(terms)
        low, high = min(terms), max(terms)
        if low < 0. < high and abs(complement) <= max(-low, high) * 2.**-40:
            return precise()
        deltas[pivot] = complement
    return [math.ldexp(delta, -exponent) for delta in deltas]


def _check_saved_versions(nodes):
    for node in nodes:
        if node._vjp is _released_vjp:
            raise RuntimeError('A tensor in this graph has released its backward history')
        if tuple(parent._version for parent in node._parents) != node._versions:
            raise RuntimeError('A tensor changed after this graph was constructed')


def _backward_seed(output, gradient):
    if gradient is None:
        if output.numel() != 1:
            raise ValueError('backward requires an explicit gradient seed for multiple elements')
        return (1.,)
    if isinstance(gradient, Tensor):
        if gradient.requires_grad:
            raise ValueError('The gradient seed must be constant')
        shape, seed = gradient.shape, gradient._flat
    else:
        shape, seed = unpack(gradient)
    if shape != output.shape and not (shape == () and output.numel() == 1):
        raise ValueError('The gradient seed shape must match the output')
    return seed


def _reverse_order(output, active=None):
    order, seen, stack = [], set(), [(output, False)]
    while stack:
        node, visited = stack.pop()
        if visited:
            order.append(node)
        elif node not in seen:
            seen.add(node)
            stack.append((node, True))
            parents = reversed(node._parents)
            if active is not None:
                parents = (parent for parent in parents if parent in active)
            stack.extend((parent, False) for parent in parents)
    return order


class _IndexedGradient:
    """A built-in pullback with one contribution per unique flat index."""

    __slots__ = ('indices', 'values')

    def __init__(self, indices, values):
        self.indices = indices
        self.values = values


def _reverse_gradients(output, seed, order, active=None, add=None):
    """Propagate cotangents and keep only the accumulated leaf gradients."""
    gradients = {output: list(seed) if add is None else seed}
    for node in reversed(order):
        if node._vjp is None:
            continue
        gradient = gradients.pop(node, None)
        if gradient is None:
            continue
        if node._vjp is _released_vjp:
            raise RuntimeError('A tensor in this graph has released its backward history')
        # All uses of this node precede it in reverse topological order.
        for parent, values in node._vjp(gradient):
            if parent not in node._parents:
                raise ValueError('Backward contribution must target a declared parent')
            if not (parent.requires_grad if active is None else parent in active):
                continue
            current = gradients.get(parent)
            if add is not None:
                if isinstance(values, _IndexedGradient):
                    scattered = array('f', [0]) * parent.numel()
                    for index, value in zip(values.indices, values.values, strict=True):
                        scattered[index] = value
                    values = scattered
                elif not isinstance(values, array):
                    values = _float32(values)
                if len(values) != parent.numel():
                    raise ValueError('Invalid backward shape')
                gradients[parent] = values if current is None else add(current, values)
                continue
            if current is None:
                current = [0.] * parent.numel()
                gradients[parent] = current
            if isinstance(values, _IndexedGradient):
                for index, value in zip(values.indices, values.values, strict=True):
                    current[index] += value
            else:
                if len(values) != parent.numel():
                    raise ValueError('Invalid backward shape')
                for index, value in enumerate(values):
                    current[index] += value
    return gradients


def _tracks_grad(tensor):
    active = _reverse_activity.get()
    return tensor.requires_grad if active is None else tensor in active


@contextmanager
def _custom_callback():
    token = _custom_callback_active.set(True)
    try:
        yield
    finally:
        _custom_callback_active.reset(token)


def _has_tangent(tensor):
    tangents = _forward_tangents.get()
    return tangents is not None and tensor in tangents


def jvp(function, primals, tangents):
    """Evaluate a native Tensor function once and propagate a forward derivative."""
    if (_forward_tangents.get() is not None or _reverse_activity.get() is not None
            or _custom_callback_active.get()):
        raise RuntimeError('Native JVP does not support nested differentiation')
    if not callable(function):
        raise TypeError('JVP function must be callable')
    if not isinstance(primals, (tuple, list)) or not primals or not all(
            isinstance(primal, Tensor) for primal in primals):
        raise TypeError('JVP primals must be a nonempty sequence of native tensors')
    if any(primal.dtype != 'float64' for primal in primals):
        raise NotImplementedError('Native JVP requires float64 tensors')
    if not isinstance(tangents, (tuple, list)) or len(tangents) != len(primals):
        raise ValueError('Provide one JVP tangent per primal')
    state = WeakKeyDictionary()
    inputs = tuple(primal.detach() for primal in primals)
    for primal, tangent in zip(inputs, tangents):
        if tangent is None:
            continue
        if isinstance(tangent, Tensor):
            if tangent.requires_grad:
                raise ValueError('JVP tangents must be constant')
            shape, values = tangent.shape, tangent._flat
        else:
            shape, values = unpack(tangent)
        if shape != primal.shape:
            raise ValueError('JVP tangent shape must match its primal')
        state[primal] = values

    token = _forward_tangents.set(state)
    try:
        result = function(*inputs)
        if not isinstance(result, Tensor):
            raise TypeError('JVP function must return one native Tensor')
        derivative = state.get(result)
    finally:
        _forward_tangents.reset(token)
    values = derivative if derivative is not None else (0.,) * result.numel()
    return result.detach(), Tensor(values, shape=result.shape)


def custom_vjp(*inputs, forward, pullback, pushforward=None):
    """Apply a first-order operator to immutable snapshots of native tensors.

    forward(*values) returns a numeric scalar or rectangular array.
    pullback(seed, values, output) returns one exact-shape gradient or None
    for each input. All callback values and seeds have the original ranks.
    """
    if not inputs or any(not isinstance(tensor, Tensor) for tensor in inputs):
        raise TypeError('Custom VJP requires one or more native Tensor inputs')
    if any(tensor.dtype != 'float64' for tensor in inputs):
        raise NotImplementedError('Native custom VJP requires float64 tensors')
    if not callable(forward) or not callable(pullback) or (
            pushforward is not None and not callable(pushforward)):
        raise TypeError('Custom operator callbacks must be callable')
    versions = tuple((tensor._version, tensor.requires_grad) for tensor in inputs)
    snapshots = tuple(tensor._data for tensor in inputs)
    with _custom_callback():
        shape, flat = unpack(forward(*snapshots))
    if versions != tuple((tensor._version, tensor.requires_grad) for tensor in inputs):
        raise RuntimeError('A custom forward callback changed an input tensor')
    output = nest(flat, shape)

    def backward(gradient):
        if not all(math.isfinite(value) for value in gradient):
            raise ValueError('Custom pullback requires a finite output seed')
        flags = tuple(tensor.requires_grad for tensor in inputs)
        with _custom_callback():
            contributions = pullback(nest(gradient, shape), snapshots, output)
            if type(contributions) not in (tuple, list) or len(contributions) != len(inputs):
                raise ValueError('Custom pullback must return one contribution per input')
            result = []
            for tensor, contribution in zip(inputs, contributions):
                if contribution is None:
                    continue
                contribution_shape, values = unpack(contribution)
                if contribution_shape != tensor.shape:
                    raise ValueError('Custom pullback contribution shape must match its input')
                result.append((tensor, values))
        if tuple(tensor.requires_grad for tensor in inputs) != flags:
            raise RuntimeError('A custom pullback changed an input gradient flag')
        return result

    def propagate(*directions):
        if pushforward is None:
            raise NotImplementedError('Custom operator needs a pushforward callback for JVP')
        seeds = tuple(nest(tangent, tensor.shape) if tangent is not None else None
                      for tensor, tangent in zip(inputs, directions))
        with _custom_callback():
            tangent_shape, derivative = unpack(pushforward(seeds, snapshots, output))
        if tangent_shape != shape:
            raise ValueError('Custom pushforward result shape must match its output')
        return derivative

    return Tensor._op_flat(flat, shape, inputs, backward, jvp=propagate)


class Tensor:
    def __init__(self, data, *, shape=None, requires_grad=False, dtype='float64', device='cpu'):
        if dtype not in ('float64', 'float32') or device != 'cpu':
            raise ValueError('Native tensors support float64 and float32 on CPU')
        if type(requires_grad) is not bool:
            raise TypeError('requires_grad must be boolean')
        if dtype == 'float32' and shape is not None:
            shape = checked_shape(shape)
        from_buffer = dtype == 'float32' and isinstance(data, (array, memoryview))
        if from_buffer:
            flat = _copy_float32_buffer(data)
            inferred = (len(flat),)
        else:
            inferred, flat = unpack(data)
        if shape is None:
            shape = (1, 1) if not inferred else (1,) + inferred if len(inferred) == 1 else inferred
        shape = checked_shape(shape)
        if math.prod(shape) != len(flat):
            raise ValueError('Shape does not match element count')
        if dtype == 'float32' and not from_buffer:
            flat = _float32(flat)
        self._initialize(flat, shape, requires_grad)

    def _initialize(self, flat, shape, requires_grad):
        self._shape = shape
        self._flat = flat
        self._data = None if self.dtype == 'float32' else nest(flat, shape)
        self.requires_grad, self._grad = requires_grad, None
        self._parents, self._versions, self._vjp, self._version = (), (), None, 0
        self._kernel32 = None

    def _check_value_access(self):
        if _has_tangent(self):
            raise RuntimeError('Cannot read values from an active JVP tensor. Use detach() to stop its tangent')
        active = _reverse_activity.get()
        if active is not None and self in active:
            raise RuntimeError('Cannot read values from an active reverse transform tensor. Use detach()')

    @property
    def data(self):
        self._check_value_access()
        return nest(self._flat, self.shape) if self.dtype == 'float32' else self._data

    @property
    def grad(self):
        if self.dtype == 'float32' and self._grad is not None:
            return nest(self._grad, self.shape)
        return self._grad

    @grad.setter
    def grad(self, values):
        self._grad = (_float32(same_shape_values(values, self.shape))
                      if values is not None and self.dtype == 'float32' else values)

    @property
    def dtype(self): return 'float32' if isinstance(self._flat, array) else 'float64'
    @property
    def device(self): return 'cpu'
    @property
    def shape(self): return self._shape
    @property
    def ndim(self): return len(self.shape)
    @property
    def strides(self): return strides(self.shape)
    def numel(self): return len(self._flat)

    def tolist(self):
        def lists(value):
            return [lists(child) for child in value] if isinstance(value, tuple) else value
        return lists(self.data)

    def item(self):
        if self.numel() != 1:
            raise ValueError('item requires one element')
        self._check_value_access()
        return self._flat[0]

    def assign(self, data):
        global _assignment_marker
        if _forward_tangents.get() is not None or _reverse_activity.get() is not None:
            raise RuntimeError('Native differentiation requires a function without tensor mutations')
        if not self._is_leaf():
            raise RuntimeError('Assign requires a leaf tensor; intermediate graph values are immutable')
        flat = same_shape_values(data, self.shape)
        if self.dtype == 'float32':
            self._flat = _float32(flat)
        else:
            self._flat, self._data = flat, nest(flat, self.shape)
        self._version += 1
        _assignment_marker = object()

    def _assign_owned_float32(self, values):
        global _assignment_marker
        if (self.dtype != 'float32' or not self._is_leaf() or not isinstance(values, array)
                or values.typecode != 'f' or len(values) != self.numel()
                or not all(map(math.isfinite, values))):
            raise ValueError('Expected a finite owned FP32 leaf buffer with the matching size')
        self._flat = values
        self._version += 1
        _assignment_marker = object()

    def _mark_mutated(self):
        global _assignment_marker
        if self.dtype != 'float32' or _forward_tangents.get() is not None or _reverse_activity.get() is not None:
            raise RuntimeError('Only owned FP32 leaves can be mutated by the native optimizer')
        self._version += 1
        _assignment_marker = object()

    def zero_grad(self):
        if _forward_tangents.get() is not None or _reverse_activity.get() is not None:
            raise RuntimeError('Native differentiation requires a function without tensor mutations')
        self.grad = None

    def detach(self):
        """Return an independent constant copy without gradient history."""
        return Tensor(self._flat, shape=self.shape, dtype=self.dtype)

    def _is_leaf(self):
        return not self._parents and self._vjp is not _released_vjp

    def release_graph(self):
        """Drop this tensor's saved backward edges, retaining its value."""
        if (_forward_tangents.get() is not None or _reverse_activity.get() is not None
                or _custom_callback_active.get()):
            raise RuntimeError('Native differentiation requires a function without graph mutations')
        self._release_graph()

    def _release_graph(self):
        global _assignment_marker
        if self._parents:
            self._parents, self._versions, self._vjp = (), (), _released_vjp
            self._version += 1
            _assignment_marker = object()

    @classmethod
    def _op_flat(cls, values, shape, parents, vjp, *, jvp=None, fp32=False, kernel32=None):
        state = _forward_tangents.get()
        active = _reverse_activity.get()
        is_fp32 = any(parent.dtype == 'float32' for parent in parents)
        if is_fp32:
            if not fp32 or state is not None or active is not None or _custom_callback_active.get():
                raise NotImplementedError('This operation does not support float32 in this differentiation mode')
            if any(parent.dtype != 'float32' for parent in parents):
                raise ValueError('Native operations require matching tensor dtypes')
            if kernel32 is None:
                kernel32 = next((p._kernel32 for p in parents if p._kernel32 is not None), None)
        if state is not None:
            result = cls(values, shape=shape)
            directions = tuple(state.get(parent) for parent in parents)
            if any(direction is not None for direction in directions):
                if jvp is None:
                    raise NotImplementedError('This native operation has no forward derivative rule')
                _, derivative = unpack(jvp(*directions))
                if len(derivative) != result.numel():
                    raise ValueError('Native forward derivative changed the output element count')
                state[result] = derivative
            return result
        needs_grad = any(p.requires_grad for p in parents) if active is None else any(p in active for p in parents)
        if is_fp32:
            result = cls.__new__(cls)
            result._initialize(values if isinstance(values, array) else _float32(values), shape, needs_grad)
            result._kernel32 = kernel32
        else:
            result = cls(values, shape=shape, requires_grad=needs_grad)
        if result.requires_grad:
            result._parents = tuple(parents)
            result._versions = tuple(p._version for p in parents)
            result._vjp = vjp
            if active is not None:
                active.add(result)
        return result

    @classmethod
    def _op(cls, data, parents, vjp):
        # Compatibility for existing public native losses and extension code.
        if any(parent.dtype == 'float32' for parent in parents):
            raise NotImplementedError('This operation does not support float32')
        if _forward_tangents.get() is not None:
            if any(_has_tangent(tensor) for tensor in parents):
                raise NotImplementedError('This native operation has no forward derivative rule')
            return cls(data)
        active = _reverse_activity.get()
        needs_grad = any(p.requires_grad for p in parents) if active is None else any(p in active for p in parents)
        result = cls(data, requires_grad=needs_grad)
        if result.requires_grad:
            result._parents = tuple(parents)
            result._versions = tuple(p._version for p in parents)
            result._vjp = lambda gradient: [(p, same_shape_values(g, p.shape))
                                           for p, g in vjp(nest(gradient, result.shape))]
            if active is not None:
                active.add(result)
        return result

    def _binary(self, other, function, left_vjp, right_vjp, direction=None, *, fp32=False):
        if not isinstance(other, Tensor):
            shape, values = unpack(other)
            other = Tensor(values, shape=shape, dtype=self.dtype)
        if self.dtype != other.dtype:
            raise ValueError('Native operations require matching tensor dtypes')
        shape = broadcast_shape(self.shape, other.shape)
        left, right = broadcast_map(self.shape, shape), broadcast_map(other.shape, shape)
        values = [function(self._flat[a], other._flat[b]) for a, b in zip(left, right)]
        a_values, b_values = self._flat, other._flat

        def accumulate(g, mapping, size, derivative):
            result = [0.] * size
            for value, a, b, target in zip(g, left, right, mapping):
                result[target] += derivative(value, a_values[a], b_values[b])
            return result

        def backward(g):
            contributions = []
            if _tracks_grad(self):
                contributions.append((self, accumulate(g, left, self.numel(), left_vjp)))
            if _tracks_grad(other):
                contributions.append((other, accumulate(g, right, other.numel(), right_vjp)))
            return contributions
        def propagate(da, db):
            if da is None:
                return [right_vjp(db[b], a_values[a], b_values[b]) for a, b in zip(left, right)]
            if db is None:
                return [left_vjp(da[a], a_values[a], b_values[b]) for a, b in zip(left, right)]
            if direction is not None:
                return [direction(da[a], db[b], a_values[a], b_values[b]) for a, b in zip(left, right)]
            return [left_vjp(da[a], a_values[a], b_values[b]) +
                    right_vjp(db[b], a_values[a], b_values[b]) for a, b in zip(left, right)]

        return Tensor._op_flat(values, shape, (self, other), backward, jvp=propagate, fp32=fp32)

    def __add__(self, other):
        return self._binary(other, lambda a, b: a + b, lambda g, a, b: g, lambda g, a, b: g, fp32=True)
    __radd__ = __add__
    def __neg__(self): return self * -1
    def __sub__(self, other):
        return self._binary(other, lambda a, b: a - b, lambda g, a, b: g, lambda g, a, b: -g)
    def __rsub__(self, other): return -self + other
    def __mul__(self, other):
        return self._binary(other, lambda a, b: a * b, lambda g, a, b: g * b, lambda g, a, b: g * a,
                            _multiplication_jvp, fp32=True)
    __rmul__ = __mul__
    def __truediv__(self, other):
        return self._binary(other, lambda a, b: a / b, lambda g, a, b: g / b, _divisor_vjp,
                            _division_jvp, fp32=True)
    def __rtruediv__(self, other):
        shape, values = unpack(other)
        return Tensor(values, shape=shape, dtype=self.dtype) / self

    def __pow__(self, power):
        if type(power) not in (int, float) or not math.isfinite(power):
            raise ValueError('Power must be a finite scalar')
        return self._unary(lambda x: x**power,
                           lambda g, x: g * (power * x**(power-1)) if g and power else 0.)

    def _unary(self, function, pullback, *, fp32=False):
        data = self._flat
        def propagate(direction):
            return [pullback(v, x) for v, x in zip(direction, data)]
        return Tensor._op_flat([function(x) for x in data], self.shape, (self,),
                               lambda g: [(self, propagate(g))], jvp=propagate, fp32=fp32)

    def relu(self): return self._unary(lambda x: max(0, x), lambda g, x: g if x > 0 else 0.)
    def tanh(self): return self._unary(math.tanh, lambda g, x: _activation_vjp(g, -2*abs(x), 4), fp32=True)
    def sigmoid(self):
        def sigmoid(x): return 1/(1+math.exp(-x)) if x >= 0 else math.exp(x)/(1+math.exp(x))
        return self._unary(sigmoid, lambda g, x: _activation_vjp(g, -abs(x), 1))
    def exp(self): return self._unary(math.exp, _weighted_exp)
    def log(self): return self._unary(math.log, lambda g, x: g / x)

    def _axes(self, axis):
        axes = tuple(range(self.ndim)) if axis is None else (axis,) if type(axis) is int else axis
        if not isinstance(axes, (tuple, list)) or any(type(a) is not int or not -self.ndim <= a < self.ndim for a in axes):
            raise ValueError('Invalid reduction axis')
        normalized = tuple(a % self.ndim for a in axes)
        if len(set(normalized)) != len(normalized): raise ValueError('Duplicate reduction axes')
        return normalized

    def _reduction(self, axes, keepdims):
        shape = tuple(1 if i in axes else size for i, size in enumerate(self.shape)) if keepdims else tuple(size for i, size in enumerate(self.shape) if i not in axes)
        steps = strides(shape)
        mapping = []
        for coordinate in coordinates(self.shape):
            reduced = tuple(0 if i in axes else index for i, index in enumerate(coordinate)) if keepdims else tuple(index for i, index in enumerate(coordinate) if i not in axes)
            mapping.append(sum(a*b for a, b in zip(reduced, steps)))
        return shape, mapping

    def sum(self, axis=None, keepdims=False):
        if type(keepdims) is not bool: raise TypeError('keepdims must be boolean')
        shape, mapping = self._reduction(self._axes(axis), keepdims)
        if axis is None and self.ndim == 2 and not keepdims: shape = (1, 1)
        def reduce(flat):
            values = [0.] * math.prod(shape)
            for index, value in zip(mapping, flat):
                values[index] += value
            return values
        return Tensor._op_flat(reduce(self._flat), shape, (self,),
                               lambda g: [(self, [g[i] for i in mapping])], jvp=reduce)

    def mean(self, axis=None, keepdims=False):
        if type(keepdims) is not bool: raise TypeError('keepdims must be boolean')
        axes = self._axes(axis)
        shape, mapping = self._reduction(axes, keepdims)
        if axis is None and self.ndim == 2 and not keepdims: shape = (1, 1)
        count = math.prod(self.shape[a] for a in axes)
        def reduce(flat):
            groups = [[] for _ in range(math.prod(shape))]
            for index, value in zip(mapping, flat):
                groups[index].append(value)
            return [_mean_values(group) for group in groups]
        return Tensor._op_flat(reduce(self._flat), shape, (self,),
                               lambda g: [(self, [g[i] / count for i in mapping])], jvp=reduce)

    def _axis_groups(self, axis):
        axes = self._axes(axis)
        if len(axes) != 1: raise ValueError('Softmax requires one axis')
        if axes[0] == self.ndim - 1:
            width = self.shape[-1]
            return [range(start, start + width) for start in range(0, self.numel(), width)]
        shape, mapping = self._reduction(axes, False)
        groups = [[] for _ in range(math.prod(shape))]
        for i, group in enumerate(mapping): groups[group].append(i)
        return groups

    def log_softmax(self, axis=-1):
        groups = self._axis_groups(axis)
        logits = self._flat
        values = [0.] * len(logits)
        needs_derivative = _tracks_grad(self) or _has_tangent(self)
        rows = []
        for group in groups:
            scores = logits[group.start:group.stop] if isinstance(group, range) else [logits[i] for i in group]
            normalization = _log_normalizer(scores)
            shifts, _, _, _, tail = normalization
            normalizer = math.log1p(tail)
            if isinstance(group, range):
                values[group.start:group.stop] = [shift - normalizer for shift in shifts]
            else:
                for i, shift in zip(group, shifts):
                    values[i] = shift - normalizer
            if needs_derivative:
                rows.append(normalization)

        def propagate(gradient, *, transpose=False):
            output = [0.] * len(values)
            for group, normalization in zip(groups, rows):
                seeds = gradient[group.start:group.stop] if isinstance(group, range) else [gradient[i] for i in group]
                row = _log_softmax_row_derivative(seeds, group, logits, normalization, transpose)
                if isinstance(group, range):
                    output[group.start:group.stop] = row
                else:
                    for i, value in zip(group, row):
                        output[i] = value
            return output

        return Tensor._op_flat(values, self.shape, (self,),
                               lambda g: [(self, propagate(g, transpose=True))], jvp=propagate)

    def softmax(self, axis=-1, *, mask=None):
        """Normalize along one axis. A flat row-major bool mask uses True to retain a value."""
        groups = self._axis_groups(axis)
        if mask is not None:
            if (not isinstance(mask, (list, tuple)) or len(mask) != self.numel()
                    or any(type(active) is not bool for active in mask)):
                raise ValueError('Softmax mask must contain one boolean per element')
            groups = [[i for i in group if mask[i]] for group in groups]
        logits = self._flat
        probabilities, normalizers = _softmax_rows(logits, groups)

        def propagate(gradient):
            return _softmax_pullback(gradient, groups, logits, probabilities, normalizers)

        return Tensor._op_flat(probabilities, self.shape, (self,),
                               lambda g: [(self, propagate(g))], jvp=propagate, fp32=True)

    def take(self, indices, axis=0):
        """Gather a nonempty list of integer indices along an axis. Duplicate gradients sum."""
        if type(axis) is not int:
            raise TypeError('Gather requires one integer axis')
        (axis,) = self._axes(axis)
        if not isinstance(indices, (tuple, list)) or not indices:
            raise ValueError('Gather requires a nonempty list or tuple of indices')
        shape = checked_shape(self.shape[:axis] + (len(indices),) + self.shape[axis+1:])
        size = self.shape[axis]
        if any(type(index) is not int or not -size <= index < size for index in indices):
            raise IndexError('Gather indices must be integers within the selected axis')
        width = math.prod(self.shape[axis+1:])
        outer = math.prod(self.shape[:axis])
        offsets = [(index % size) * width for index in indices]
        mapping = [start * size * width + offset + i
                   for start in range(outer) for offset in offsets for i in range(width)]

        def backward(gradient):
            values = [0.] * self.numel()
            for index, value in zip(mapping, gradient):
                values[index] += value
            return [(self, values)]

        return Tensor._op_flat([self._flat[i] for i in mapping], shape, (self,), backward,
                               jvp=lambda direction: [direction[i] for i in mapping], fp32=True)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)): shape = tuple(shape[0])
        if any(type(size) is not int for size in shape) or shape.count(-1) > 1:
            raise ValueError('Invalid reshape dimensions')
        if -1 in shape:
            known = math.prod(size for size in shape if size != -1)
            if known <= 0 or self.numel() % known: raise ValueError('Cannot infer reshape dimension')
            shape = tuple(self.numel()//known if size == -1 else size for size in shape)
        shape = checked_shape(shape)
        if math.prod(shape) != self.numel(): raise ValueError('Reshape element count differs')
        flat = self._flat[:] if self.dtype == 'float32' else self._flat
        return Tensor._op_flat(flat, shape, (self,), lambda g: [(self, g)],
                               jvp=lambda direction: direction, fp32=True)

    def permute(self, *axes):
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)): axes = tuple(axes[0])
        if len(axes) != self.ndim or any(type(a) is not int or not -self.ndim <= a < self.ndim for a in axes):
            raise ValueError('Provide a complete axis permutation')
        axes = tuple(a % self.ndim for a in axes)
        if len(set(axes)) != self.ndim: raise ValueError('Duplicate permutation axes')
        shape = tuple(self.shape[a] for a in axes)
        source_steps = self.strides
        mapping = [sum(index*source_steps[a] for a, index in zip(axes, coordinate)) for coordinate in coordinates(shape)]
        return self._select_unique(mapping, shape)

    def _select_unique(self, mapping, shape):
        if isinstance(mapping, range) and mapping.step == 1:
            def select(values):
                return values[mapping.start:mapping.stop]
        else:
            def select(values):
                return [values[index] for index in mapping]

        def backward(gradient):
            return [(self, _IndexedGradient(mapping, gradient))]

        return Tensor._op_flat(select(self._flat), shape, (self,), backward, jvp=select, fp32=True)

    def transpose(self, first, second):
        if any(type(a) is not int or not -self.ndim <= a < self.ndim for a in (first, second)):
            raise ValueError('Invalid transpose axes')
        axes = list(range(self.ndim));first %= self.ndim;second %= self.ndim
        axes[first], axes[second] = axes[second], axes[first]
        return self.permute(axes)

    @property
    def T(self): return self.permute(tuple(reversed(range(self.ndim))))

    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        if sum(item is Ellipsis for item in key) > 1: raise IndexError('Only one ellipsis is supported')
        if any(item is Ellipsis for item in key):
            at = next(i for i, item in enumerate(key) if item is Ellipsis)
            key = key[:at] + (slice(None),) * (self.ndim-len(key)+1) + key[at+1:]
        if len(key) > self.ndim: raise IndexError('Too many tensor indices')
        key += (slice(None),) * (self.ndim-len(key))
        selections, shape = [], []
        for item, size in zip(key, self.shape):
            if type(item) is int:
                index = item+size if item < 0 else item
                if not 0 <= index < size: raise IndexError('Tensor index out of bounds')
                selections.append((index,))
            elif isinstance(item, slice):
                selected = range(*item.indices(size))
                if not selected: raise ValueError('Empty tensors are unsupported')
                selections.append(selected);shape.append(len(selected))
            else: raise TypeError('Use integer/slice indices; advanced indexing is unsupported')
        steps = self.strides
        # A prefix of integer indices followed by full axes selects a contiguous block.
        prefix = self.ndim - len(shape)
        if all(isinstance(item, tuple) for item in selections[:prefix]) and all(
                item == range(size) for item, size in zip(selections[prefix:], self.shape[prefix:])):
            start = sum(item[0] * stride for item, stride in zip(selections[:prefix], steps))
            mapping = range(start, start + math.prod(shape))
        else:
            mapping = [sum(a*b for a, b in zip(coordinate, steps)) for coordinate in itertools.product(*selections)]
        return self._select_unique(mapping, tuple(shape))

    def matmul(self, other, *, kernel=None):
        if not isinstance(other, Tensor) or not self.ndim or not other.ndim:
            raise ValueError('Matmul requires tensors of rank >=1')
        if self.dtype != other.dtype:
            raise ValueError('Matmul requires matching tensor dtypes')
        if self.dtype == 'float32':
            _require_fp32_kernel(kernel)
            if self.ndim == other.ndim == 2:
                return self._matmul_f32(other, kernel)
        a_shape = (1,) + self.shape if self.ndim == 1 else self.shape
        b_shape = other.shape + (1,) if other.ndim == 1 else other.shape
        m, k = a_shape[-2:];bk, n = b_shape[-2:]
        if k != bk: raise ValueError('Matrix multiplication dimensions differ')
        batch = broadcast_shape(a_shape[:-2], b_shape[:-2])
        if math.prod(batch)*m*n > MAX_ELEMENTS:
            raise ValueError('Matrix multiplication output exceeds 100,000-element reference limit')
        shape = batch + (() if self.ndim == 1 else (m,)) + (() if other.ndim == 1 else (n,))
        a_batches, b_batches = broadcast_map(a_shape[:-2], batch), broadcast_map(b_shape[:-2], batch)
        a, b = self._flat, other._flat
        def batched_product(left, right):
            values = array('f') if isinstance(left, array) else []
            for ai, bi in zip(a_batches, b_batches):
                values.extend(_matrix_product(left[ai*m*k:(ai+1)*m*k], right[bi*k*n:(bi+1)*k*n],
                                              m, k, n, kernel))
            return values

        def propagate(da, db):
            if da is None:
                return batched_product(a, db)
            if db is None:
                return batched_product(da, b)
            return [left + right for left, right in zip(batched_product(da, b), batched_product(a, db))]
        def backward(g):
            ga = [0.] * self.numel() if _tracks_grad(self) else None
            gb = [0.] * other.numel() if _tracks_grad(other) else None
            for batch_index, (ai, bi) in enumerate(zip(a_batches, b_batches)):
                gradient = g[batch_index*m*n:(batch_index+1)*m*n]
                if ga is not None:
                    right = b[bi*k*n:(bi+1)*k*n]
                    bt = _transpose_matrix(right, k, n)
                    for index, value in enumerate(_matrix_product(gradient, bt, m, n, k, kernel)):
                        ga[ai*m*k+index] += value
                if gb is not None:
                    left = a[ai*m*k:(ai+1)*m*k]
                    at = _transpose_matrix(left, m, k)
                    for index, value in enumerate(_matrix_product(at, gradient, k, m, n, kernel)):
                        gb[bi*k*n+index] += value
            return [(parent, result) for parent, result in ((self, ga), (other, gb))
                    if result is not None]
        return Tensor._op_flat(batched_product(a, b), shape, (self, other), backward, jvp=propagate,
                               fp32=True, kernel32=kernel)

    __matmul__ = matmul

    def _matmul_f32(self, other, kernel):
        m, k = self.shape
        inner, n = other.shape
        if k != inner:
            raise ValueError('Matrix multiplication dimensions differ')
        shape = checked_shape((m, n))
        a, b = self._flat, other._flat

        def backward(gradient):
            if self.requires_grad:
                yield self, _matrix_product_f32(gradient, b, m, n, k, kernel, transpose_b=True)
            if other.requires_grad:
                yield other, _matrix_product_f32(a, gradient, k, m, n, kernel, transpose_a=True)

        return Tensor._op_flat(_matrix_product_f32(a, b, m, k, n, kernel), shape, (self, other),
                               backward, fp32=True, kernel32=kernel)

    def backward(self, gradient=None, *, retain_graph=True):
        """Accumulate a first-order VJP and optionally release this result's graph."""
        if _custom_callback_active.get():
            raise RuntimeError('Custom operator callbacks cannot run backward')
        if _forward_tangents.get() is not None:
            raise RuntimeError('Native JVP does not support nested differentiation')
        if _reverse_activity.get() is not None:
            raise RuntimeError('Native differentiation does not support nested backward')
        if type(retain_graph) is not bool:
            raise TypeError('retain_graph must be boolean')
        if not self.requires_grad:
            raise ValueError('backward requires a differentiable tensor')
        seed = _backward_seed(self, gradient)
        order = _reverse_order(self)
        assignment_marker = _assignment_marker
        _check_saved_versions(order)
        add = None
        if self.dtype == 'float32':
            def add(left, right):
                if self._kernel32 is None:
                    return _float32(a + b for a, b in zip(left, right, strict=True))
                output = array('f', [0]) * len(left)
                self._kernel32.add_f32(left, right, output, len(left))
                return output

            if not isinstance(seed, array):
                seed = _float32(seed)
        gradients = _reverse_gradients(self, seed, order, add=add)
        updates = []
        for node, values in gradients.items():
            if not node._is_leaf() or not node.requires_grad: continue
            if add is not None:
                updates.append((node, values if node._grad is None else add(values, node._grad)))
                continue
            previous = same_shape_values(node.grad, node.shape) if node.grad is not None else [0.] * node.numel()
            combined = [a+b for a, b in zip(values, previous)]
            # Validate every accumulated leaf before committing any gradients.
            _, checked = unpack(combined)
            updates.append((node, nest(checked, node.shape)))
        # Recheck edges if a pullback performed an assignment after preflight.
        if _assignment_marker is not assignment_marker:
            _check_saved_versions(order)
        for node, values in updates: node._grad = values
        if not retain_graph:
            self._release_graph()
