"""Dependency-free gated recurrent cells and bounded sequence evaluation."""

import math
from random import Random
from types import ModuleType

from ._native_module import Module
from ._native_tensor import MAX_ELEMENTS, Tensor, _tracks_grad, checked_shape

_State = Tensor | tuple[Tensor, Tensor]
_MAX_STEPS = 256
_MAX_FORWARD_MACS = 64_000_000


def _stack_time(states):
    first = states[0]
    if len(states) == 1:
        return first.reshape(1, *first.shape)
    size = first.numel()
    shape = (len(states), *first.shape)

    def backward(gradient):
        return [(state, gradient[index * size:(index + 1) * size])
                for index, state in enumerate(states) if _tracks_grad(state)]

    def pushforward(*directions):
        zero = (0.,) * size
        return [value for direction in directions for value in (zero if direction is None else direction)]

    return Tensor._op_flat([value for state in states for value in state._flat],
                           shape, tuple(states), backward, jvp=pushforward)


class _RecurrentCell(Module):
    def __init__(self, input_size: int, hidden_size: int, *, bias: bool = True, seed: int = 0) -> None:
        super().__init__()
        if any(type(size) is not int or size <= 0 for size in (input_size, hidden_size)):
            raise ValueError('Recurrent input_size and hidden_size must be positive integers')
        if type(bias) is not bool or type(seed) is not int:
            raise TypeError('Recurrent cells require a boolean bias flag and integer seed')
        gates = self._gate_count * hidden_size
        if gates * (input_size + hidden_size + (2 if bias else 0)) > MAX_ELEMENTS:
            raise ValueError('Recurrent cell exceeds the native parameter budget')
        self._spec = dict(input_size=input_size, hidden_size=hidden_size, bias=bias)
        rng = Random(seed)
        bound = 1 / math.sqrt(hidden_size)

        def parameter(name, shape):
            values = [rng.uniform(-bound, bound) for _ in range(math.prod(shape))]
            self.register_parameter(name, Tensor(values, shape=shape, requires_grad=True))

        parameter('weight_ih', (gates, input_size))
        parameter('weight_hh', (gates, hidden_size))
        if bias:
            parameter('bias_ih', (gates,))
            parameter('bias_hh', (gates,))
        else:
            self.bias_ih = self.bias_hh = None

    @property
    def input_size(self) -> int:
        return self._spec['input_size']

    @property
    def hidden_size(self) -> int:
        return self._spec['hidden_size']

    def _initial_state(self, state, shape):
        def checked(value):
            if not isinstance(value, Tensor) or value.shape != shape:
                raise ValueError(f'Recurrent state tensors must have shape {shape}')
            return value

        def zero():
            return Tensor([0.] * math.prod(shape), shape=shape)

        if self._uses_cell_state:
            if state is None:
                return zero(), zero()
            if not isinstance(state, tuple) or len(state) != 2:
                raise ValueError('LSTM state must be a (hidden, cell) tuple')
            return checked(state[0]), checked(state[1])
        return zero() if state is None else checked(state)

    @staticmethod
    def _project(values, matrix, bias, kernel):
        result = values.matmul(matrix, kernel=kernel)
        return result if bias is None else result + bias

    def _hidden(self, state):
        return state[0] if self._uses_cell_state else state

    def _gates(self, values):
        width = self.hidden_size
        return tuple(values[..., index * width:(index + 1) * width] for index in range(self._gate_count))

    def _check_work(self, positions):
        if positions * self._gate_count * self.hidden_size * (self.input_size + self.hidden_size) > _MAX_FORWARD_MACS:
            raise ValueError('Recurrent cell exceeds the 64-million multiply-accumulate reference limit')

    def __call__(self, inputs: Tensor, state: _State | None = None, *, kernel: ModuleType | None = None) -> _State:
        """Advance a single step on a feature vector or a batch of feature vectors."""
        if not isinstance(inputs, Tensor) or inputs.ndim not in (1, 2) or inputs.shape[-1] != self.input_size:
            raise ValueError('Recurrent step input must have shape (input_size,) or (batch, input_size)')
        self._check_work(math.prod(inputs.shape[:-1]))
        checked_shape((*inputs.shape[:-1], self._gate_count * self.hidden_size))
        state = self._initial_state(state, (*inputs.shape[:-1], self.hidden_size))
        inputs_projected = self._project(inputs, self.weight_ih.T, self.bias_ih, kernel)
        hidden_projected = self._project(self._hidden(state), self.weight_hh.T, self.bias_hh, kernel)
        return self._step(inputs_projected, hidden_projected, state)

    def scan(self, inputs: Tensor, state: _State | None = None, *,
             kernel: ModuleType | None = None) -> tuple[Tensor, _State]:
        """Return every hidden value and the final state for a batch-first sequence."""
        if not isinstance(inputs, Tensor) or inputs.ndim not in (2, 3) or inputs.shape[-1] != self.input_size:
            raise ValueError('Recurrent scan input must have shape (steps, input_size) or (batch, steps, input_size)')
        steps = inputs.shape[-2]
        if steps > _MAX_STEPS:
            raise ValueError('Recurrent scan supports up to 256 steps per call')
        self._check_work(math.prod(inputs.shape[:-1]))
        checked_shape((*inputs.shape[:-1], self._gate_count * self.hidden_size))
        state = self._initial_state(state, (*inputs.shape[:-2], self.hidden_size))
        # Project all input steps once. The recurrent projection still follows the state dependency.
        projected = self._project(inputs.reshape(-1, self.input_size), self.weight_ih.T, self.bias_ih, kernel)
        projected = projected.reshape(*inputs.shape[:-1], projected.shape[-1])
        batched = inputs.ndim == 3
        if batched:
            projected = projected.transpose(0, 1)
        recurrent = self.weight_hh.T
        outputs = []
        for index in range(steps):
            hidden_projected = self._project(self._hidden(state), recurrent, self.bias_hh, kernel)
            state = self._step(projected[index], hidden_projected, state)
            outputs.append(self._hidden(state))
        sequence = _stack_time(outputs)
        return (sequence.transpose(0, 1) if batched else sequence), state

    def state_dict(self):
        return {'format': self._format, 'dtype': 'float64', 'device': 'cpu',
                'config': dict(self._spec), 'parameters': self.parameter_state_dict()}

    def load_state_dict(self, state):
        if (not isinstance(state, dict) or state.get('format') != self._format
                or state.get('dtype') != 'float64' or state.get('device') != 'cpu'):
            raise ValueError('Unsupported native recurrent format, dtype or device')
        config = state.get('config')
        if (not isinstance(config, dict) or config != self._spec
                or any(type(config[key]) is not type(value) for key, value in self._spec.items())):
            raise ValueError('Native recurrent configuration differs')
        self.load_parameter_state_dict(state.get('parameters'))

    @classmethod
    def _from_state(cls, state):
        config = state.get('config')
        if not isinstance(config, dict) or config.keys() != {'input_size', 'hidden_size', 'bias'}:
            raise ValueError('Invalid native recurrent checkpoint configuration')
        layer = cls(**config)
        layer.load_state_dict(state)
        return layer


class GRUCell(_RecurrentCell):
    """Gated recurrent unit with reset, update and new gate packing."""

    _gate_count = 3
    _uses_cell_state = False
    _format = 'nil-native-grucell-v1'

    def _step(self, x, h, state):
        xr, xz, xn = self._gates(x)
        hr, hz, hn = self._gates(h)
        reset = (xr + hr).sigmoid()
        update = xz + hz
        candidate = (xn + reset * hn).tanh()
        # Evaluate complementary gates independently to preserve small update tails.
        return (-update).sigmoid() * candidate + update.sigmoid() * state


class LSTMCell(_RecurrentCell):
    """Long short-term memory cell with input, forget, cell and output gate packing."""

    _gate_count = 4
    _uses_cell_state = True
    _format = 'nil-native-lstmcell-v1'

    def _step(self, x, h, state):
        ingate, forget, candidate, outgate = self._gates(x + h)
        memory = forget.sigmoid() * state[1] + ingate.sigmoid() * candidate.tanh()
        return outgate.sigmoid() * memory.tanh(), memory
