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
from .data.native_tokens import TokenShardDataset

_FORMAT = 'nil-native-sequence-training-v1'
_BUCKET_FORMAT = 'nil-native-sequence-training-v2'
_TILED_FORMAT = 'nil-native-sequence-training-v3'
_SHARD_FORMAT = 'nil-native-sequence-training-v4'
_SHARD_TILED_FORMAT = 'nil-native-sequence-training-v5'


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
                 attention_tile_rows: int | None = None, kernel: ModuleType | None = None,
                 memory_budget_bytes: int | None = None):
        self._initialize(model, optimizer, tokens, targets, batch_size, seed, decay_every,
                         decay_factor, getattr(optimizer, 'lr', None), 0, bucket_by_length, attention_tile_rows,
                         kernel, memory_budget_bytes)

    def _initialize(self, model, optimizer, tokens, targets, batch_size, seed,
                    decay_every, decay_factor, base_lr, steps, bucket_by_length, attention_tile_rows, kernel,
                    memory_budget_bytes=None):
        from . import native as n

        if not isinstance(model, n.CausalLM) or type(optimizer) not in (n.Adam, n.SGD, n.FileBackedAdam):
            raise TypeError('SequenceTrainer needs a native CausalLM and Adam, FileBackedAdam or SGD')
        if type(batch_size) is not int or batch_size <= 0 or type(seed) is not int:
            raise ValueError('SequenceTrainer needs a positive integer batch_size and integer seed')
        if type(bucket_by_length) is not bool:
            raise TypeError('SequenceTrainer bucket_by_length must be boolean')
        if memory_budget_bytes is not None and (type(memory_budget_bytes) is not int or memory_budget_bytes <= 0):
            raise ValueError('memory_budget_bytes must be a positive integer')
        if (type(decay_every) is not int or decay_every <= 0 or type(decay_factor) not in (int, float)
                or not 0 < decay_factor <= 1 or type(base_lr) not in (int, float)
                or not math.isfinite(base_lr) or base_lr <= 0):
            raise ValueError('Invalid native sequence learning-rate configuration')
        if type(steps) is not int or steps < 0:
            raise ValueError('Invalid native sequence update count')
        sharded = isinstance(tokens, TokenShardDataset)
        if (not sharded and (not isinstance(tokens, (list, tuple)) or not tokens
                or not isinstance(targets, (list, tuple)) or len(tokens) != len(targets)
                or any(not isinstance(row, (list, tuple)) or not row for row in tokens))):
            _freeze_dataset(model, tokens, targets)
        if sharded:
            if targets is not None or bucket_by_length:
                raise ValueError('Token shard training takes targets=None and does not combine with length bucketing')
            if (tokens.manifest['vocab_size'] != model._config['vocab_size']
                    or tokens.manifest['max_sequence_length'] > model._config['max_length']):
                raise ValueError('Token shard vocabulary or sequence length differs from model')
            dataset_tokens = min(tokens.sequence_count, tokens.shuffle_buffer + batch_size) * tokens.manifest['max_sequence_length']
            effective_batch = min(batch_size, tokens.sequence_count)
            effective_length = tokens.manifest['max_sequence_length']
        else:
            dataset_tokens = sum(map(len, tokens)) if isinstance(tokens, (list, tuple)) else 0
            effective_batch = min(batch_size, len(tokens)) if isinstance(tokens, (tuple, list)) else batch_size
            effective_length = model._config['max_length']
        if (not sharded and isinstance(tokens, (list, tuple)) and tokens
                and all(isinstance(row, (list, tuple)) for row in tokens)):
            lengths = [len(row) for row in tokens]
            if bucket_by_length:
                lengths.sort()
                effective_batch, effective_length = max(
                    (min(batch_size, len(lengths) - start), lengths[min(start + batch_size, len(lengths)) - 1])
                    for start in range(0, len(lengths), batch_size))
            else:
                effective_length = max(lengths)
        estimate = model.estimate_training_bytes(
            effective_batch, effective_length,
            optimizer='adam' if type(optimizer) in (n.Adam, n.FileBackedAdam) else 'sgd',
            dataset_tokens=dataset_tokens, attention_tile_rows=attention_tile_rows)
        if memory_budget_bytes is not None and estimate > memory_budget_bytes:
            raise ValueError(f'Native training estimate {estimate} bytes exceeds memory budget {memory_budget_bytes}')
        self._memory_estimate_bytes = estimate
        self._memory_budget_bytes = memory_budget_bytes
        if sharded:
            self._tokens = self._targets = None
            self._shard_dataset = tokens
            self._shard_iterator = None
            self._shard_epoch = None
            self._shard_next_batch = 0
            self._shard_current_step = None
            self._shard_current_batch = None
            self._dataset = tokens.digest
        else:
            self._shard_dataset = None
            self._tokens, self._targets = _freeze_dataset(model, tokens, targets)
            _check_batch_budget(model, self._tokens, batch_size, bucket_by_length, attention_tile_rows)
            self._dataset = sha256(json.dumps([self._tokens, self._targets], separators=(',', ':')).encode()).hexdigest()
        self._config = dict(batch_size=batch_size, seed=seed, decay_every=decay_every,
                            decay_factor=decay_factor, base_lr=base_lr)
        self._bucket_by_length = bucket_by_length
        if bucket_by_length:
            self._config['bucket_by_length'] = True
        if sharded:
            self._config['sharded'] = True
        self._forward_options = {'kernel': kernel}
        if attention_tile_rows is not None:
            self._config['bucket_by_length'] = bucket_by_length
            self._config['attention_tile_rows'] = attention_tile_rows
            self._forward_options['attention_tile_rows'] = attention_tile_rows
        self._kernel_digest = _kernel_digest(kernel)
        self.model, self.optimizer = model, optimizer
        count = tokens.sequence_count if sharded else len(self._tokens)
        self._batches = (count + batch_size - 1) // batch_size
        self._steps = steps
        self._epoch_order = None
        self._check_boundary()

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def estimated_training_bytes(self) -> int:
        return self._memory_estimate_bytes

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

    def _shard_batch(self):
        if self._shard_current_step == self._steps:
            return self._shard_current_batch
        epoch, batch = divmod(self._steps, self._batches)
        if self._shard_iterator is None or self._shard_epoch != epoch:
            self._shard_iterator = iter(self._shard_dataset.iter_batches(
                self._config['batch_size'], seed=self._config['seed'], epoch=epoch))
            self._shard_epoch, self._shard_next_batch = epoch, 0
        while self._shard_next_batch < batch:
            next(self._shard_iterator)
            self._shard_next_batch += 1
        result = next(self._shard_iterator)
        self._shard_next_batch += 1
        self._shard_current_step, self._shard_current_batch = self._steps, result
        return result

    def _batch_loss(self, indices):
        from .native import cross_entropy

        if isinstance(indices, list) and indices and isinstance(indices[0], tuple):
            tokens, targets = [row[0] for row in indices], [row[1] for row in indices]
        else:
            tokens = [self._tokens[index] for index in indices]
            targets = [self._targets[index] for index in indices]
        length = max(map(len, tokens))
        if all(len(row) == length for row in tokens):
            return cross_entropy(self.model(tokens, **self._forward_options), targets)
        # Right padding is in the future of every real token under the causal mask.
        padded = [list(row) + [0] * (length - len(row)) for row in tokens]
        positions = [index * length + position for index, row in enumerate(tokens) for position in range(len(row))]
        flat_targets = [target for row in targets for target in row]
        logits = self.model(padded, **self._forward_options)
        selected = logits.reshape(-1, logits.shape[-1]).take(positions)
        return cross_entropy(selected, flat_targets)

    def step(self) -> float:
        """Run one update and advance the cursor only after optimizer success."""
        if getattr(self.optimizer, '_failed', False):
            raise RuntimeError('Optimizer update failed; restore the last committed checkpoint before continuing')
        self._check_boundary()
        rate = self._rate(self._steps)
        indices = self._shard_batch() if self._shard_dataset is not None else self._indices()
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
        if self._shard_dataset is not None:
            self._shard_current_step = self._shard_current_batch = None
        return loss.item()

    def save(self, path) -> Path:
        """Publish the complete training state at a new path."""
        from .native import _model_payload

        self._check_boundary()
        format_name = (_SHARD_FORMAT if self._shard_dataset is not None else
                       _BUCKET_FORMAT if self._bucket_by_length else _FORMAT)
        if 'attention_tile_rows' in self._config:
            format_name = _SHARD_TILED_FORMAT if self._shard_dataset is not None else _TILED_FORMAT
        return save_json(path, {'format': format_name, 'checkpoint': _model_payload(self.model, self.optimizer),
                                'data_sha256': self._dataset, 'kernel_sha256': self._kernel_digest,
                                'steps': self._steps, 'configuration': self._config}, label='Sequence training')

    def save_binary(self, path) -> Path:
        """Publish bounded binary shards with a versioned manifest."""
        from ._native_binary import save_binary
        from .native import _model_payload

        self._check_boundary()
        format_name = (_SHARD_FORMAT if self._shard_dataset is not None else
                       _BUCKET_FORMAT if self._bucket_by_length else _FORMAT)
        if 'attention_tile_rows' in self._config:
            format_name = _SHARD_TILED_FORMAT if self._shard_dataset is not None else _TILED_FORMAT
        state = {'format': format_name, 'checkpoint': _model_payload(self.model, self.optimizer),
                 'data_sha256': self._dataset, 'kernel_sha256': self._kernel_digest,
                 'steps': self._steps, 'configuration': self._config}
        metadata = {'data_sha256': self._dataset, 'kernel_sha256': self._kernel_digest,
                    'cursor': self._steps, 'configuration': self._config}
        return save_binary(path, state, metadata)

    @classmethod
    def load(cls, path, tokens, targets, *, kernel: ModuleType | None = None,
             offload_options: dict | None = None):
        """Restore training against the caller's original token and target rows."""
        from .native import _restore_model

        from pathlib import Path
        if Path(path).is_dir():
            from ._native_binary import load_binary
            state, metadata = load_binary(path)
            if (metadata != {'data_sha256': state.get('data_sha256'),
                             'kernel_sha256': state.get('kernel_sha256'),
                             'cursor': state.get('steps'), 'configuration': state.get('configuration')}):
                raise ValueError('Binary sequence checkpoint metadata differs')
        else:
            state = load_json(path, label='sequence training')
        if (not isinstance(state, dict) or state.get('format') not in
                (_FORMAT, _BUCKET_FORMAT, _TILED_FORMAT, _SHARD_FORMAT, _SHARD_TILED_FORMAT)
                or state.keys() != {'format', 'checkpoint', 'data_sha256', 'kernel_sha256', 'steps', 'configuration'}):
            raise ValueError('Unsupported native sequence training artifact')
        config = state['configuration']
        bucket_by_length = state['format'] == _BUCKET_FORMAT
        sharded = state['format'] in (_SHARD_FORMAT, _SHARD_TILED_FORMAT)
        tiled = state['format'] in (_TILED_FORMAT, _SHARD_TILED_FORMAT)
        fields = {'batch_size', 'seed', 'decay_every', 'decay_factor', 'base_lr'}
        if bucket_by_length or tiled:
            fields.add('bucket_by_length')
        if tiled:
            fields.add('attention_tile_rows')
        if sharded:
            fields.add('sharded')
        if (not isinstance(config, dict) or config.keys() != fields
                or (bucket_by_length and config['bucket_by_length'] is not True)
                or (sharded and config['sharded'] is not True)):
            raise ValueError('Invalid native sequence training configuration')
        attention_tile_rows = None
        if tiled:
            bucket_by_length = config['bucket_by_length']
            attention_tile_rows = config['attention_tile_rows']
            _check_tile_rows(attention_tile_rows)
        model, optimizer = _restore_model(state['checkpoint'])
        if offload_options is not None:
            from . import native as n
            if type(optimizer) is not n.Adam or not isinstance(offload_options, dict):
                raise ValueError('File-backed resume needs saved Adam state and an options dictionary')
        trainer = cls.__new__(cls)
        trainer._initialize(model, optimizer, tokens, targets, config['batch_size'], config['seed'],
                            config['decay_every'], config['decay_factor'], config['base_lr'], state['steps'],
                            bucket_by_length, attention_tile_rows, kernel)
        if trainer._dataset != state['data_sha256']:
            raise ValueError('Native sequence training data differs from the saved token and target rows')
        if trainer._kernel_digest != state['kernel_sha256']:
            raise ValueError('Native sequence training requires the saved execution kernel')
        if offload_options is not None:
            from . import native as n
            file_optimizer = n.FileBackedAdam(model.parameters(), **offload_options)
            try:
                file_optimizer.load_state_dict(optimizer.state_dict())
            except BaseException:
                file_optimizer.cleanup()
                raise
            trainer.optimizer = file_optimizer
            trainer._check_boundary()
        return trainer
