"""Bounded CPU convolution lowered to native differentiable matrix products."""

import math
from random import Random
from types import ModuleType

from ._native_module import Module
from ._native_tensor import MAX_ELEMENTS, Tensor, _tracks_grad, checked_shape

_SpatialPair = int | tuple[int, int] | list[int]


def _spatial_pair(value: _SpatialPair, name: str, minimum: int = 1) -> tuple[int, int]:
    if type(value) is int:
        value = (value, value)
    if (not isinstance(value, (tuple, list)) or len(value) != 2
            or any(type(item) is not int or item < minimum for item in value)):
        raise ValueError(f'{name} must be an integer or pair of integers >= {minimum}')
    return tuple(value)


def _patches(inputs, shape, kernel_size, stride, padding, dilation):
    batch, channels, height, width = inputs.shape
    groups, out_height, out_width, patch_width = shape
    kh, kw = kernel_size
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    channels_per_group = channels // groups
    plane = height * width
    spatial = []
    for row in range(out_height):
        for column in range(out_width):
            window = []
            for y in range(kh):
                iy = row * sh - ph + y * dh
                for x in range(kw):
                    ix = column * sw - pw + x * dw
                    window.append(iy * width + ix if 0 <= iy < height and 0 <= ix < width else -1)
            spatial.append(window)
    mapping = []
    for group in range(groups):
        first_channel = group * channels_per_group
        for image in range(batch):
            first = (image * channels + first_channel) * plane
            for window in spatial:
                for channel in range(channels_per_group):
                    start = first + channel * plane
                    mapping.extend(start + offset if offset >= 0 else -1 for offset in window)

    def gather(values):
        return [values[index] if index >= 0 else 0. for index in mapping]

    def backward(gradient):
        if not _tracks_grad(inputs):
            return []
        values = [0.] * inputs.numel()
        for index, contribution in zip(mapping, gradient):
            if index >= 0:
                values[index] += contribution
        return [(inputs, values)]

    return Tensor._op_flat(gather(inputs._flat), (groups, batch * out_height * out_width, patch_width),
                           (inputs,), backward, jvp=gather)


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
    checked_shape((batch, out_channels, *output_hw))
    patch_width = channels_per_group * kh * kw
    if groups * batch * math.prod(output_hw) * patch_width > MAX_ELEMENTS:
        raise ValueError('conv2d patch workspace exceeds the 100,000-element native limit')

    unbatched = inputs.ndim == 3
    if unbatched:
        inputs = inputs.reshape(1, *inputs.shape)
    patches = _patches(inputs, (groups, *output_hw, patch_width), (kh, kw), stride, padding, dilation)
    filters = weight.reshape(groups, out_channels // groups, patch_width).transpose(-2, -1)
    product = patches.matmul(filters, kernel=kernel)
    if bias is not None:
        product = product + bias.reshape(groups, 1, out_channels // groups)
    result = product.reshape(groups, batch, *output_hw, out_channels // groups)
    result = result.permute(1, 0, 4, 2, 3).reshape(batch, out_channels, *output_hw)
    return result.reshape(out_channels, *output_hw) if unbatched else result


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
