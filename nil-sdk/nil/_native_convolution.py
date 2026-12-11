"""Bounded CPU convolution lowered to native differentiable matrix products."""

import math
from random import Random
from types import ModuleType

from ._native_module import Module
from ._native_tensor import (
    MAX_ELEMENTS, Tensor, _matrix_product, _tracks_grad, _transpose_matrix, checked_shape,
)

_SpatialPair = int | tuple[int, int] | list[int]
# A filter wider than this budget still needs one complete row.
_PATCH_TILE_ELEMENTS = 16_384
_MAX_FORWARD_MACS = 64_000_000


def _spatial_pair(value: _SpatialPair, name: str, minimum: int = 1) -> tuple[int, int]:
    if type(value) is int:
        value = (value, value)
    if (not isinstance(value, (tuple, list)) or len(value) != 2
            or any(type(item) is not int or item < minimum for item in value)):
        raise ValueError(f'{name} must be an integer or pair of integers >= {minimum}')
    return tuple(value)


def _patch_indices(start, stop, input_shape, output_hw, kernel_size, stride, padding, dilation,
                   channel_offset, channel_count):
    channels, height, width = input_shape
    out_height, out_width = output_hw
    kh, kw = kernel_size
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    plane = height * width
    indices = []
    for position in range(start, stop):
        row, column = divmod(position, out_width)
        image, row = divmod(row, out_height)
        window = []
        for y in range(kh):
            iy = row * sh - ph + y * dh
            for x in range(kw):
                ix = column * sw - pw + x * dw
                window.append(iy * width + ix if 0 <= iy < height and 0 <= ix < width else -1)
        first = (image * channels + channel_offset) * plane
        for channel in range(channel_count):
            base = first + channel * plane
            indices.extend(base + offset if offset >= 0 else -1 for offset in window)
    return indices


def _gather_patches(values, indices):
    return [values[index] if index >= 0 else 0. for index in indices]


def conv2d(
    inputs: Tensor, weight: Tensor, bias: Tensor | None = None, *,
    stride: _SpatialPair = 1, padding: _SpatialPair = 0, dilation: _SpatialPair = 1,
    groups: int = 1, kernel: ModuleType | None = None,
) -> Tensor:
    """Cross-correlate CHW or NCHW inputs with OIHW filters and symmetric zero padding."""
    if not isinstance(inputs, Tensor) or inputs.ndim not in (3, 4):
        raise ValueError('conv2d input must be a native CHW or NCHW tensor')
    if not isinstance(weight, Tensor) or weight.ndim != 4:
        raise ValueError('conv2d weight must be a native OIHW tensor')
    stride = _spatial_pair(stride, 'stride')
    padding = _spatial_pair(padding, 'padding', 0)
    dilation = _spatial_pair(dilation, 'dilation')
    channels, height, width = inputs.shape[-3:]
    out_channels, channels_per_group, kh, kw = weight.shape
    if (type(groups) is not int or groups <= 0 or channels_per_group * groups != channels
            or out_channels % groups):
        raise ValueError('conv2d groups must match the input and output channel dimensions')
    if bias is not None and (not isinstance(bias, Tensor) or bias.shape != (out_channels,)):
        raise ValueError('conv2d bias must have shape (out_channels,)')
    batch = inputs.shape[0] if inputs.ndim == 4 else 1
    output_hw = tuple(
        (extent + 2 * pad - rate * (size - 1) - 1) // step + 1
        for extent, size, step, pad, rate in zip((height, width), (kh, kw), stride, padding, dilation)
    )
    if min(output_hw) <= 0:
        raise ValueError('conv2d effective kernel exceeds the padded input')
    output_shape = checked_shape((batch, out_channels, *output_hw)
                                 if inputs.ndim == 4 else (out_channels, *output_hw))
    patch_width = channels_per_group * kh * kw
    if math.prod(output_shape) * patch_width > _MAX_FORWARD_MACS:
        raise ValueError('conv2d exceeds the 64-million multiply-accumulate reference limit')
    filters_per_group = out_channels // groups
    output_area = math.prod(output_hw)
    positions = batch * output_area
    tile_rows = max(1, _PATCH_TILE_ELEMENTS // patch_width)
    weights_per_group = filters_per_group * patch_width
    parents = (inputs, weight) if bias is None else (inputs, weight, bias)
    data, filters = inputs._flat, weight._flat

    def tiles(group):
        first_channel = group * filters_per_group
        for start in range(0, positions, tile_rows):
            stop = min(start + tile_rows, positions)
            # Packed products use position-major rows. The public result is NCHW.
            destinations = []
            for position in range(start, stop):
                image, spatial = divmod(position, output_area)
                base = (image * out_channels + first_channel) * output_area + spatial
                destinations.extend(base + channel * output_area for channel in range(filters_per_group))
            yield start, stop, destinations

    def patches(start, stop, group):
        return _patch_indices(start, stop, (channels, height, width), output_hw, (kh, kw),
                              stride, padding, dilation, group * channels_per_group, channels_per_group)

    def add_bias(result, offsets):
        if offsets is not None:
            for index, value in enumerate(result):
                result[index] = value + offsets[index // output_area % out_channels]
        return result

    def forward(values, weights):
        result = [0.] * (positions * out_channels)
        for group in range(groups):
            base = group * weights_per_group
            matrix = _transpose_matrix(weights[base:base + weights_per_group], filters_per_group, patch_width)
            for start, stop, destinations in tiles(group):
                packed = _gather_patches(values, patches(start, stop, group))
                product = _matrix_product(packed, matrix, stop - start, patch_width, filters_per_group, kernel)
                for index, value in zip(destinations, product):
                    result[index] = value
        return result

    def pushforward(dinputs, dweights, dbias=None):
        if dinputs is None:
            tangent = forward(data, dweights) if dweights is not None else [0.] * (positions * out_channels)
        else:
            tangent = forward(dinputs, filters)
            if dweights is not None:
                other = forward(data, dweights)
                tangent = [left + right for left, right in zip(tangent, other)]
        return add_bias(tangent, dbias)

    def backward(gradient):
        dinputs = [0.] * inputs.numel() if _tracks_grad(inputs) else None
        dweights = [0.] * weight.numel() if _tracks_grad(weight) else None
        corrections = [0.] * weight.numel() if dweights is not None and positions > tile_rows else None
        dbias = [0.] * out_channels if bias is not None and _tracks_grad(bias) else None
        if dbias is not None:
            for index, value in enumerate(gradient):
                dbias[index // output_area % out_channels] += value
        if dinputs is None and dweights is None:
            return [] if dbias is None else [(bias, dbias)]
        for group in range(groups):
            base = group * weights_per_group
            matrix = filters[base:base + weights_per_group] if dinputs is not None else None
            for start, stop, destinations in tiles(group):
                seed = [gradient[index] for index in destinations]
                rows = stop - start
                indices = patches(start, stop, group)
                if dinputs is not None:
                    patch_grad = _matrix_product(seed, matrix, rows, filters_per_group, patch_width, kernel)
                    for index, contribution in zip(indices, patch_grad):
                        if index >= 0:
                            dinputs[index] += contribution
                if dweights is not None:
                    packed = _gather_patches(data, indices)
                    seed_t = _transpose_matrix(seed, rows, filters_per_group)
                    filter_grad = _matrix_product(seed_t, packed, filters_per_group, rows, patch_width, kernel)
                    if corrections is None:
                        dweights[base:base + weights_per_group] = filter_grad
                    else:
                        for index, contribution in enumerate(filter_grad, start=base):
                            previous = dweights[index]
                            total = previous + contribution
                            # Preserve small partials when different tiles cancel.
                            if abs(previous) >= abs(contribution):
                                corrections[index] += (previous - total) + contribution
                            else:
                                corrections[index] += (contribution - total) + previous
                            dweights[index] = total
        if corrections is not None:
            for index, correction in enumerate(corrections):
                dweights[index] += correction
        return [(parent, values) for parent, values in zip(parents, (dinputs, dweights, dbias)) if values is not None]

    output = add_bias(forward(data, filters), bias._flat if bias is not None else None)
    return Tensor._op_flat(output, output_shape, parents, backward, jvp=pushforward)


class Conv2d(Module):
    """Trainable native 2D convolution with PyTorch-compatible filter layout."""

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: _SpatialPair, *,
        stride: _SpatialPair = 1, padding: _SpatialPair = 0, dilation: _SpatialPair = 1,
        groups: int = 1, bias: bool = True, seed: int = 0,
    ) -> None:
        super().__init__()
        if any(type(value) is not int or value <= 0 for value in (in_channels, out_channels, groups)):
            raise ValueError('Conv2d channel counts and groups must be positive integers')
        if in_channels % groups or out_channels % groups:
            raise ValueError('Conv2d groups must divide both channel counts')
        if type(bias) is not bool or type(seed) is not int:
            raise TypeError('Conv2d requires a boolean bias flag and integer seed')
        kernel_size = _spatial_pair(kernel_size, 'kernel_size')
        stride = _spatial_pair(stride, 'stride')
        padding = _spatial_pair(padding, 'padding', 0)
        dilation = _spatial_pair(dilation, 'dilation')
        weight_shape = (out_channels, in_channels // groups, *kernel_size)
        weight_size = math.prod(weight_shape)
        if weight_size + (out_channels if bias else 0) > MAX_ELEMENTS:
            raise ValueError('Conv2d exceeds the native parameter budget')
        self._spec = dict(in_channels=in_channels, out_channels=out_channels, kernel_size=list(kernel_size),
                          stride=list(stride), padding=list(padding), dilation=list(dilation), groups=groups, bias=bias)
        self._options = dict(stride=stride, padding=padding, dilation=dilation, groups=groups)
        rng = Random(seed)
        bound = 1 / math.sqrt(math.prod(weight_shape[1:]))
        self.register_parameter('weight', Tensor([rng.uniform(-bound, bound) for _ in range(weight_size)],
                                                 shape=weight_shape, requires_grad=True))
        if bias:
            self.register_parameter('bias', Tensor([0.] * out_channels, shape=(out_channels,), requires_grad=True))
        else:
            self.bias = None

    def __call__(self, inputs: Tensor, *, kernel: ModuleType | None = None) -> Tensor:
        return conv2d(inputs, self.weight, self.bias, kernel=kernel, **self._options)

    def _config(self):
        return self._spec

    def state_dict(self):
        config = {name: list(value) if isinstance(value, list) else value for name, value in self._spec.items()}
        return {'format': 'nil-native-conv2d-v1', 'dtype': 'float64', 'device': 'cpu',
                'config': config, 'parameters': self.parameter_state_dict()}

    def load_state_dict(self, state):
        if (not isinstance(state, dict) or state.get('format') != 'nil-native-conv2d-v1'
                or state.get('dtype') != 'float64' or state.get('device') != 'cpu'):
            raise ValueError('Unsupported native Conv2d format, dtype or device')
        config = state.get('config')
        if (not isinstance(config, dict) or config != self._spec
                or any(type(config[name]) is not type(value)
                       or (isinstance(value, list) and any(type(item) is not int for item in config[name]))
                       for name, value in self._spec.items())):
            raise ValueError('Native Conv2d configuration differs')
        self.load_parameter_state_dict(state.get('parameters'))

    @classmethod
    def _from_state(cls, state):
        config = state.get('config')
        if not isinstance(config, dict) or config.keys() != {
            'in_channels', 'out_channels', 'kernel_size', 'stride', 'padding', 'dilation', 'groups', 'bias',
        }:
            raise ValueError('Invalid native Conv2d checkpoint configuration')
        layer = cls(**config)
        layer.load_state_dict(state)
        return layer
