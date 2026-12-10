"""Dependency-free minibatch training with resumable data and rate state."""

from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
from types import ModuleType

from ._native_artifact import load_json, save_json

_FORMAT = 'nil-native-sequence-training-v1'


def _kernel_digest(kernel):
    if kernel is None:
        return None
    if not isinstance(kernel, ModuleType) or getattr(kernel, 'abi_version', None) != 1:
        raise TypeError('Pass a kernel returned by nil.native.load_cpu_kernel')
    return sha256(Path(kernel.__file__).read_bytes()).hexdigest()


class SequenceTrainer:
    """Train a native CausalLM with deterministic shuffled minibatches."""

    def __init__(self, model, optimizer, tokens, targets, *, batch_size: int, seed: int = 0,
                 decay_every: int = 1, decay_factor: float = 1., kernel: ModuleType | None = None):
        self._initialize(model, optimizer, tokens, targets, batch_size, seed, decay_every,
                         decay_factor, getattr(optimizer, 'lr', None), 0, kernel)

    def _initialize(self, model, optimizer, tokens, targets, batch_size, seed,
                    decay_every, decay_factor, base_lr, steps, kernel):
        from . import native as n

        if not isinstance(model, n.CausalLM) or type(optimizer) not in (n.Adam, n.SGD):
            raise TypeError('SequenceTrainer needs a native CausalLM and Adam or SGD')
        if type(batch_size) is not int or batch_size <= 0 or type(seed) is not int:
            raise ValueError('SequenceTrainer needs a positive integer batch_size and integer seed')
        if (type(decay_every) is not int or decay_every <= 0 or type(decay_factor) not in (int, float)
                or not 0 < decay_factor <= 1 or type(base_lr) not in (int, float)
                or not math.isfinite(base_lr) or base_lr <= 0):
            raise ValueError('Invalid native sequence learning-rate configuration')
        if type(steps) is not int or steps < 0:
            raise ValueError('Invalid native sequence update count')
        count, length, flat_tokens = model._prepare_tokens(tokens, batch_limit=batch_size)
        target_count, target_length, flat_targets = model._prepare_tokens(targets, batch_limit=batch_size)
        if (count, length) != (target_count, target_length):
            raise ValueError('Training tokens and targets must have the same shape')
        self._tokens = tuple(tuple(flat_tokens[i:i + length]) for i in range(0, len(flat_tokens), length))
        self._targets = tuple(tuple(flat_targets[i:i + length]) for i in range(0, len(flat_targets), length))
        self._dataset = sha256(json.dumps([self._tokens, self._targets], separators=(',', ':')).encode()).hexdigest()
        self._config = dict(batch_size=batch_size, seed=seed, decay_every=decay_every,
                            decay_factor=decay_factor, base_lr=base_lr)
        self._kernel = kernel
        self._kernel_digest = _kernel_digest(kernel)
        self.model, self.optimizer = model, optimizer
        self._batches = (count + batch_size - 1) // batch_size
        self._steps = steps
        self._epoch_order = None
        self._check_boundary()

    @property
    def steps(self) -> int:
        return self._steps

    def _rate(self, update):
        base, factor = self._config['base_lr'], self._config['decay_factor']
        if factor == 1:
            return base
        try:
            value = base * factor ** (update // self._config['decay_every'])
        except OverflowError as error:
            raise ValueError('Native sequence learning rate is outside FP64 range') from error
        if value <= 0:
            raise ValueError('Native sequence learning rate underflowed')
        return value

    def _check_boundary(self):
        if ([id(item) for item in self.optimizer.parameters] != [id(item) for item in self.model.parameters()]
                or self.optimizer.steps != self._steps
                or self.optimizer.lr != self._rate(max(0, self._steps - 1))):
            raise ValueError('Native sequence checkpoint and optimizer are at different update boundaries')

    def _indices(self):
        epoch, batch = divmod(self._steps, self._batches)
        if self._epoch_order is None or self._epoch_order[0] != epoch:
            order = list(range(len(self._tokens)))
            Random(self._config['seed'] + epoch).shuffle(order)
            self._epoch_order = (epoch, order)
        size = self._config['batch_size']
        return self._epoch_order[1][batch * size:(batch + 1) * size]

    def step(self) -> float:
        """Run one update and advance the cursor only after optimizer success."""
        from .native import cross_entropy

        self._check_boundary()
        rate = self._rate(self._steps)
        indices = self._indices()
        tokens = [self._tokens[index] for index in indices]
        targets = [self._targets[index] for index in indices]
        self.optimizer.zero_grad()
        loss = cross_entropy(self.model(tokens, kernel=self._kernel), targets)
        loss.backward(retain_graph=False)
        previous_rate = self.optimizer.lr
        self.optimizer.lr = rate
        try:
            self.optimizer.step()
        except Exception:
            self.optimizer.lr = previous_rate
            raise
        self._steps += 1
        return loss.item()

    def save(self, path) -> Path:
        """Publish the complete training state at a new path."""
        from .native import _model_payload

        self._check_boundary()
        return save_json(path, {'format': _FORMAT, 'checkpoint': _model_payload(self.model, self.optimizer),
                                'data_sha256': self._dataset, 'kernel_sha256': self._kernel_digest,
                                'steps': self._steps, 'configuration': self._config}, label='Sequence training')

    @classmethod
    def load(cls, path, tokens, targets, *, kernel: ModuleType | None = None):
        """Restore training against the caller's original token and target rows."""
        from .native import _restore_model

        state = load_json(path, label='sequence training')
        if (not isinstance(state, dict) or state.get('format') != _FORMAT
                or state.keys() != {'format', 'checkpoint', 'data_sha256', 'kernel_sha256', 'steps', 'configuration'}):
            raise ValueError('Unsupported native sequence training artifact')
        config = state['configuration']
        if not isinstance(config, dict) or config.keys() != {
            'batch_size', 'seed', 'decay_every', 'decay_factor', 'base_lr',
        }:
            raise ValueError('Invalid native sequence training configuration')
        model, optimizer = _restore_model(state['checkpoint'])
        trainer = cls.__new__(cls)
        trainer._initialize(model, optimizer, tokens, targets, config['batch_size'], config['seed'],
                            config['decay_every'], config['decay_factor'], config['base_lr'], state['steps'], kernel)
        if trainer._dataset != state['data_sha256']:
            raise ValueError('Native sequence training data differs from the saved token and target rows')
        if trainer._kernel_digest != state['kernel_sha256']:
            raise ValueError('Native sequence training requires the saved execution kernel')
        return trainer
