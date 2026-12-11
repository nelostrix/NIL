"""Dependency-free minibatch training with resumable data and rate state."""

from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
from types import ModuleType

from ._native_artifact import load_json, save_json
from ._native_attention import _check_tile_rows
from ._native_tensor import MAX_ELEMENTS

_FORMAT = 'nil-native-sequence-training-v1'
_BUCKET_FORMAT = 'nil-native-sequence-training-v2'
_TILED_FORMAT = 'nil-native-sequence-training-v3'


def _kernel_digest(kernel):
    if kernel is None:
        return None
    if not isinstance(kernel, ModuleType) or getattr(kernel, 'abi_version', None) != 1:
        raise TypeError('Pass a kernel returned by nil.native.load_cpu_kernel')
    return sha256(Path(kernel.__file__).read_bytes()).hexdigest()


def _freeze_dataset(model, tokens, targets):
    if (not isinstance(tokens, (list, tuple)) or not tokens
            or not isinstance(targets, (list, tuple)) or len(tokens) != len(targets)):
        raise ValueError('Training tokens and targets must have the same shape and row count')
    if len(tokens) > MAX_ELEMENTS:
        raise ValueError('Training token array exceeds the 100,000-token limit')
    inputs, labels = [], []
    total = 0
    for token_row, target_row in zip(tokens, targets):
        if (not isinstance(token_row, (list, tuple)) or not isinstance(target_row, (list, tuple))
                or len(token_row) != len(target_row)):
            raise ValueError('Training tokens and targets must have the same shape within each row')
        length = len(token_row)
        if not 0 < length <= model._config['max_length']:
            raise ValueError('Token row length must be within the configured maximum')
        total += length
        if total > MAX_ELEMENTS:
            raise ValueError('Training token array exceeds the 100,000-token limit')
        model._check_token_ids(token_row)
        model._check_token_ids(target_row)
        inputs.append(tuple(token_row))
        labels.append(tuple(target_row))
    return tuple(inputs), tuple(labels)


def _check_batch_budget(model, tokens, size, bucket_by_length, attention_tile_rows):
    lengths = [len(row) for row in tokens]
    if not bucket_by_length:
        model._check_activation_budget(min(size, len(tokens)), max(lengths), attention_tile_rows=attention_tile_rows)
        return
    # Every epoch has the same sorted length groups, even if examples
    # within ties and the order of completed batches change.
    lengths.sort()
    for start in range(0, len(lengths), size):
        stop = min(start + size, len(lengths))
        model._check_activation_budget(stop - start, lengths[stop - 1], attention_tile_rows=attention_tile_rows)


class SequenceTrainer:
    """Train a native CausalLM with deterministic shuffled minibatches."""

    def __init__(self, model, optimizer, tokens, targets, *, batch_size: int, seed: int = 0,
                 decay_every: int = 1, decay_factor: float = 1., bucket_by_length: bool = False,
                 attention_tile_rows: int | None = None, kernel: ModuleType | None = None):
        self._initialize(model, optimizer, tokens, targets, batch_size, seed, decay_every,
                         decay_factor, getattr(optimizer, 'lr', None), 0, bucket_by_length, attention_tile_rows, kernel)

    def _initialize(self, model, optimizer, tokens, targets, batch_size, seed,
                    decay_every, decay_factor, base_lr, steps, bucket_by_length, attention_tile_rows, kernel):
        from . import native as n

        if not isinstance(model, n.CausalLM) or type(optimizer) not in (n.Adam, n.SGD):
            raise TypeError('SequenceTrainer needs a native CausalLM and Adam or SGD')
        if type(batch_size) is not int or batch_size <= 0 or type(seed) is not int:
            raise ValueError('SequenceTrainer needs a positive integer batch_size and integer seed')
        if type(bucket_by_length) is not bool:
            raise TypeError('SequenceTrainer bucket_by_length must be boolean')
        if (type(decay_every) is not int or decay_every <= 0 or type(decay_factor) not in (int, float)
                or not 0 < decay_factor <= 1 or type(base_lr) not in (int, float)
                or not math.isfinite(base_lr) or base_lr <= 0):
            raise ValueError('Invalid native sequence learning-rate configuration')
        if type(steps) is not int or steps < 0:
            raise ValueError('Invalid native sequence update count')
        self._tokens, self._targets = _freeze_dataset(model, tokens, targets)
        _check_batch_budget(model, self._tokens, batch_size, bucket_by_length, attention_tile_rows)
        self._dataset = sha256(json.dumps([self._tokens, self._targets], separators=(',', ':')).encode()).hexdigest()
        self._config = dict(batch_size=batch_size, seed=seed, decay_every=decay_every,
                            decay_factor=decay_factor, base_lr=base_lr)
        self._bucket_by_length = bucket_by_length
        if bucket_by_length:
            self._config['bucket_by_length'] = True
        self._forward_options = {'kernel': kernel}
        if attention_tile_rows is not None:
            self._config['bucket_by_length'] = bucket_by_length
            self._config['attention_tile_rows'] = attention_tile_rows
            self._forward_options['attention_tile_rows'] = attention_tile_rows
        self._kernel_digest = _kernel_digest(kernel)
        self.model, self.optimizer = model, optimizer
        self._batches = (len(self._tokens) + batch_size - 1) // batch_size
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
        size = self._config['batch_size']
        if self._epoch_order is None or self._epoch_order[0] != epoch:
            order = list(range(len(self._tokens)))
            rng = Random(self._config['seed'] + epoch)
            rng.shuffle(order)
            if self._bucket_by_length:
                order.sort(key=lambda index: len(self._tokens[index]))
                batches = [order[start:start + size] for start in range(0, len(order), size)]
                partial = batches.pop() if len(batches[-1]) < size else None
                rng.shuffle(batches)
                if partial is not None:
                    batches.append(partial)
                order = [index for group in batches for index in group]
            self._epoch_order = (epoch, order)
        return self._epoch_order[1][batch * size:(batch + 1) * size]

    def _batch_loss(self, indices):
        from .native import cross_entropy

        tokens = [self._tokens[index] for index in indices]
        targets = [self._targets[index] for index in indices]
        length = max(map(len, tokens))
        if all(len(row) == length for row in tokens):
            return cross_entropy(self.model(tokens, **self._forward_options), targets)
        # Right padding is in the future of every real token under the causal mask.
        padded = [row + (0,) * (length - len(row)) for row in tokens]
        positions = [index * length + position for index, row in enumerate(tokens) for position in range(len(row))]
        flat_targets = [target for row in targets for target in row]
        logits = self.model(padded, **self._forward_options)
        selected = logits.reshape(-1, logits.shape[-1]).take(positions)
        return cross_entropy(selected, flat_targets)

    def step(self) -> float:
        """Run one update and advance the cursor only after optimizer success."""
        self._check_boundary()
        rate = self._rate(self._steps)
        indices = self._indices()
        self.optimizer.zero_grad()
        loss = self._batch_loss(indices)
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
        format_name = _BUCKET_FORMAT if self._bucket_by_length else _FORMAT
        if 'attention_tile_rows' in self._config:
            format_name = _TILED_FORMAT
        return save_json(path, {'format': format_name, 'checkpoint': _model_payload(self.model, self.optimizer),
                                'data_sha256': self._dataset, 'kernel_sha256': self._kernel_digest,
                                'steps': self._steps, 'configuration': self._config}, label='Sequence training')

    @classmethod
    def load(cls, path, tokens, targets, *, kernel: ModuleType | None = None):
        """Restore training against the caller's original token and target rows."""
        from .native import _restore_model

        state = load_json(path, label='sequence training')
        if (not isinstance(state, dict) or state.get('format') not in (_FORMAT, _BUCKET_FORMAT, _TILED_FORMAT)
                or state.keys() != {'format', 'checkpoint', 'data_sha256', 'kernel_sha256', 'steps', 'configuration'}):
            raise ValueError('Unsupported native sequence training artifact')
        config = state['configuration']
        bucket_by_length = state['format'] == _BUCKET_FORMAT
        tiled = state['format'] == _TILED_FORMAT
        fields = {'batch_size', 'seed', 'decay_every', 'decay_factor', 'base_lr'}
        if bucket_by_length or tiled:
            fields.add('bucket_by_length')
        if tiled:
            fields.add('attention_tile_rows')
        if (not isinstance(config, dict) or config.keys() != fields
                or (bucket_by_length and config['bucket_by_length'] is not True)):
            raise ValueError('Invalid native sequence training configuration')
        attention_tile_rows = None
        if tiled:
            bucket_by_length = config['bucket_by_length']
            attention_tile_rows = config['attention_tile_rows']
            _check_tile_rows(attention_tile_rows)
        model, optimizer = _restore_model(state['checkpoint'])
        trainer = cls.__new__(cls)
        trainer._initialize(model, optimizer, tokens, targets, config['batch_size'], config['seed'],
                            config['decay_every'], config['decay_factor'], config['base_lr'], state['steps'],
                            bucket_by_length, attention_tile_rows, kernel)
        if trainer._dataset != state['data_sha256']:
            raise ValueError('Native sequence training data differs from the saved token and target rows')
        if trainer._kernel_digest != state['kernel_sha256']:
            raise ValueError('Native sequence training requires the saved execution kernel')
        return trainer
