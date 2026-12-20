"""Versioned, dependency-free JSONL shards for native sequence training."""
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import tempfile

_FORMAT = 'nil-token-shards-jsonl-v1'
_MAX_LINE_BYTES = 1 << 20


def _digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()


def write_token_shards(path, samples, *, tokenizer_id, split, vocab_size,
                       max_sequence_length, shard_size=4096):
    """Write immutable fixed-vocabulary token/target rows as versioned JSONL shards."""
    destination = Path(path).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    if (not isinstance(tokenizer_id, str) or not tokenizer_id.strip()
            or split not in ('train', 'validation', 'test')
            or type(vocab_size) is not int or vocab_size <= 1
            or type(max_sequence_length) is not int or max_sequence_length <= 0
            or type(shard_size) is not int or shard_size <= 0):
        raise ValueError('Invalid token shard metadata')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.nil-token-shards-', dir=destination.parent))
    try:
        shards, sequence_count, token_count = [], 0, 0
        stream = None
        shard_count = 0
        for index, sample in enumerate(samples):
            if (not isinstance(sample, (tuple, list)) or len(sample) != 2
                    or not isinstance(sample[0], (tuple, list)) or not isinstance(sample[1], (tuple, list))):
                raise ValueError(f'Invalid token sample {index}')
            tokens, targets = sample
            if (not tokens or len(tokens) != len(targets) or len(tokens) > max_sequence_length
                    or any(type(value) is not int or not 0 <= value < vocab_size for value in (*tokens, *targets))):
                raise ValueError(f'Invalid token or target values in sample {index}')
            if sequence_count % shard_size == 0:
                if stream is not None:
                    stream.close()
                    shards.append({'file': filename, 'sha256': _digest(temporary / filename),
                                   'sequence_count': shard_count})
                filename = f'tokens-{len(shards):05d}.jsonl'
                stream = (temporary / filename).open('wb')
                shard_count = 0
            encoded = (json.dumps({'tokens': tokens, 'targets': targets}, separators=(',', ':')) + '\n').encode()
            if len(encoded) > _MAX_LINE_BYTES:
                raise ValueError('Token shard row exceeds 1 MiB')
            stream.write(encoded)
            sequence_count += 1
            shard_count += 1
            token_count += len(tokens)
        if stream is not None:
            stream.close()
            shards.append({'file': filename, 'sha256': _digest(temporary / filename),
                           'sequence_count': shard_count})
        if not sequence_count:
            raise ValueError('Token shard dataset must contain at least one sample')
        manifest = {'schema_version': 1, 'format': _FORMAT, 'tokenizer_id': tokenizer_id,
                    'split': split, 'vocab_size': vocab_size, 'max_sequence_length': max_sequence_length,
                    'sequence_count': sequence_count, 'token_count': token_count, 'shards': shards}
        (temporary / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        os.replace(temporary, destination)
        return destination / 'manifest.json'
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


class TokenShardDataset:
    """Validated bounded-memory reader; one JSONL example is decoded at a time."""
    def __init__(self, manifest_path, *, expected_split=None, vocab_size=None,
                 max_sequence_length=None, shuffle_buffer=256):
        self.manifest_path = Path(manifest_path).absolute()
        if self.manifest_path.is_symlink() or not self.manifest_path.is_file() or self.manifest_path.stat().st_size > 1 << 20:
            raise ValueError('Token shard manifest must be a small regular file, not a symlink')
        try:
            self.manifest = json.loads(self.manifest_path.read_text(encoding='utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError('Invalid token shard manifest') from error
        m = self.manifest
        required = {'schema_version', 'format', 'tokenizer_id', 'split', 'vocab_size',
                    'max_sequence_length', 'sequence_count', 'token_count', 'shards'}
        if (not isinstance(m, dict) or m.keys() != required or m['schema_version'] != 1
                or m['format'] != _FORMAT or not isinstance(m['tokenizer_id'], str)
                or not m['tokenizer_id'] or m['split'] not in ('train', 'validation', 'test')
                or type(m['vocab_size']) is not int or m['vocab_size'] <= 1
                or type(m['max_sequence_length']) is not int or m['max_sequence_length'] <= 0
                or type(m['sequence_count']) is not int or m['sequence_count'] <= 0
                or type(m['token_count']) is not int or m['token_count'] <= 0
                or not isinstance(m['shards'], list) or not m['shards']):
            raise ValueError('Unsupported token shard manifest')
        if expected_split is not None and m['split'] != expected_split:
            raise ValueError('Token shard split differs from requested split')
        if vocab_size is not None and m['vocab_size'] != vocab_size:
            raise ValueError('Token shard vocabulary differs from model')
        if max_sequence_length is not None and m['max_sequence_length'] > max_sequence_length:
            raise ValueError('Token shard sequence length exceeds model maximum')
        if type(shuffle_buffer) is not int or not 0 <= shuffle_buffer <= 100_000:
            raise ValueError('shuffle_buffer must be between 0 and 100,000')
        self.shuffle_buffer = shuffle_buffer
        self.path = self.manifest_path.parent
        self.digest = _digest(self.manifest_path)
        count, tokens = 0, 0
        self._shards = []
        for shard in m['shards']:
            if (not isinstance(shard, dict) or shard.keys() != {'file', 'sha256', 'sequence_count'}
                    or not isinstance(shard['file'], str) or Path(shard['file']).name != shard['file']
                    or not isinstance(shard['sha256'], str) or len(shard['sha256']) != 64
                    or type(shard['sequence_count']) is not int or shard['sequence_count'] <= 0):
                raise ValueError('Invalid token shard entry')
            file_path = self.path / shard['file']
            if file_path.is_symlink() or not file_path.is_file() or _digest(file_path) != shard['sha256']:
                raise ValueError('Token shard is missing or fails its SHA-256 check')
            shard_count = shard_tokens = 0
            with file_path.open('rb') as stream:
                while line := stream.readline(_MAX_LINE_BYTES + 1):
                    if len(line) > _MAX_LINE_BYTES:
                        raise ValueError('Token shard row exceeds 1 MiB')
                    try:
                        row = json.loads(line)
                    except (UnicodeDecodeError, json.JSONDecodeError) as error:
                        raise ValueError('Truncated or malformed token shard row') from error
                    self._check_row(row)
                    shard_count += 1
                    shard_tokens += len(row['tokens'])
            if shard_count != shard['sequence_count']:
                raise ValueError('Token shard sequence count differs from manifest')
            count += shard_count
            tokens += shard_tokens
            self._shards.append((file_path, shard['sha256']))
        if count != m['sequence_count'] or tokens != m['token_count']:
            raise ValueError('Token shard totals differ from manifest')
        self.sequence_count, self.token_count = count, tokens

    def _check_row(self, row):
        m = self.manifest
        if (not isinstance(row, dict) or row.keys() != {'tokens', 'targets'}
                or not isinstance(row['tokens'], list) or not isinstance(row['targets'], list)
                or not row['tokens'] or len(row['tokens']) != len(row['targets'])
                or len(row['tokens']) > m['max_sequence_length']
                or any(type(value) is not int or not 0 <= value < m['vocab_size']
                       for value in (*row['tokens'], *row['targets']))):
            raise ValueError('Invalid token shard row or token ID')

    def _rows(self):
        if _digest(self.manifest_path) != self.digest:
            raise ValueError('Token shard manifest changed after validation')
        for path, digest in self._shards:
            if _digest(path) != digest:
                raise ValueError('Token shard changed after validation')
            with path.open('rb') as stream:
                for line in stream:
                    row = json.loads(line)
                    self._check_row(row)
                    yield row['tokens'], row['targets']

    def iter_batches(self, batch_size, *, seed=0, epoch=0):
        if type(batch_size) is not int or batch_size <= 0 or type(seed) is not int or type(epoch) is not int or epoch < 0:
            raise ValueError('Invalid token shard batch cursor')
        rows = self._rows()
        rng = random.Random(seed + epoch)
        buffer = []
        if self.shuffle_buffer:
            for _ in range(min(self.shuffle_buffer, self.sequence_count)):
                buffer.append(next(rows))
            source = rows
            def shuffled_rows(source):
                for incoming in source:
                    index = rng.randrange(len(buffer))
                    yield buffer[index]
                    buffer[index] = incoming
                rng.shuffle(buffer)
                yield from buffer
            rows = shuffled_rows(source)
        batch = []
        for row in rows:
            batch.append(row)
            if len(batch) == batch_size:
                yield batch
                batch = []
        if batch:
            yield batch
