"""Loaded only when a caller explicitly constructs an optional Torch stream."""
import copy
import json
from pathlib import Path
import random
from typing import Any, Callable

from nil._classical_common import positive_int
from nil.lifecycle import sha256
from nil.runtime import require

torch = require('torch', 'torch')

_MAX_STREAM_LINE_BYTES = 8 * 1024 * 1024
_MAX_SHUFFLE_BUFFER = 100_000


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f'Non-finite JSON constant in stream: {token}')


def _decode_json_line(raw: bytes, offset: int) -> Any:
    try:
        return json.loads(raw.decode('utf-8'), parse_constant=_reject_nonfinite)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f'Corrupt JSONL record at byte offset {offset}: {exc}') from exc


class JsonlStream(torch.utils.data.IterableDataset):
    def __init__(
        self,
        path: str | Path,
        transform: Callable[[Any], Any] | None = None,
        *,
        max_line_bytes: int = _MAX_STREAM_LINE_BYTES,
    ) -> None:
        raw_path = Path(path)
        if raw_path.is_symlink() or not raw_path.is_file():
            raise ValueError('JSONL stream requires an existing regular file, not a symlink')
        if transform is not None and not callable(transform):
            raise TypeError('transform must be callable')
        positive_int(max_line_bytes, 'max_line_bytes')
        if max_line_bytes > 64 * 1024 * 1024:
            raise ValueError('max_line_bytes must be <= 64 MiB')
        self.path = raw_path.resolve()
        self.transform = transform
        self.max_line_bytes = max_line_bytes
        self.offset = 0
        self.digest = sha256(self.path)
        self.size = self.path.stat().st_size

    def __iter__(self):
        if torch.utils.data.get_worker_info() is not None:
            raise ValueError('JSONL cursor requires a single worker, num_workers=0')
        self.validate_state_dict(self.state_dict())
        with self.path.open('rb') as stream:
            stream.seek(self.offset)
            while line := stream.readline(self.max_line_bytes + 1):
                if len(line) > self.max_line_bytes:
                    raise ValueError(f'JSONL record exceeds {self.max_line_bytes} bytes')
                if not line.strip():
                    self.offset = stream.tell()
                    continue
                record = _decode_json_line(line, self.offset)
                value = self.transform(record) if self.transform else record
                self.offset = stream.tell()
                yield value

    def state_dict(self) -> dict[str, Any]:
        if self.path.stat().st_size != self.size or sha256(self.path) != self.digest:
            raise ValueError('JSONL source changed; use an immutable source')
        return {'schema_version': 1, 'sha256': self.digest, 'size': self.size, 'offset': self.offset}

    def validate_state_dict(self, state: Any) -> None:
        if (
            not isinstance(state, dict)
            or state.get('schema_version') != 1
            or state.get('sha256') != self.digest
            or state.get('size') != self.size
            or sha256(self.path) != self.digest
        ):
            raise ValueError('JSONL resume requires the same immutable source')
        offset = state.get('offset')
        if isinstance(offset, bool) or not isinstance(offset, int) or not 0 <= offset <= self.size:
            raise ValueError('Invalid JSONL cursor')
        if offset and offset != self.size:
            with self.path.open('rb') as stream:
                stream.seek(offset - 1)
                if stream.read(1) != b'\n':
                    raise ValueError('JSONL cursor must be at a record boundary')

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.validate_state_dict(state)
        self.offset = state['offset']


class BufferedShuffleStream(torch.utils.data.IterableDataset):
    """Memory-bounded windowed reservoir shuffle over an immutable JSONL file."""

    def __init__(
        self,
        path: str | Path,
        transform: Callable[[Any], Any] | None = None,
        *,
        buffer_size: int = 256,
        seed: int = 0,
        max_line_bytes: int = _MAX_STREAM_LINE_BYTES,
    ) -> None:
        positive_int(buffer_size, 'buffer_size')
        if buffer_size > _MAX_SHUFFLE_BUFFER:
            raise ValueError(f'buffer_size must be <= {_MAX_SHUFFLE_BUFFER}')
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError('seed must be an integer')
        if transform is not None and not callable(transform):
            raise TypeError('transform must be callable')
        self.source = JsonlStream(path, None, max_line_bytes=max_line_bytes)
        self.transform = transform
        self.buffer_size = buffer_size
        self.seed = seed
        self._rng = random.Random(seed)
        self._buffer: list[Any] = []
        self._exhausted = False

    @property
    def offset(self) -> int:
        return self.source.offset

    def _encode_rng(self) -> list[Any]:
        version, state, gauss = self._rng.getstate()
        return [version, list(state), gauss]

    def _decode_rng(self, encoded: Any) -> tuple[int, tuple[int, ...], Any]:
        if (
            not isinstance(encoded, (list, tuple))
            or len(encoded) != 3
            or type(encoded[0]) is not int
            or not isinstance(encoded[1], (list, tuple))
            or any(type(x) is not int for x in encoded[1])
        ):
            raise ValueError('Invalid shuffle RNG state')
        return (encoded[0], tuple(encoded[1]), encoded[2])

    def __iter__(self):
        if torch.utils.data.get_worker_info() is not None:
            raise ValueError('Buffered shuffle stream requires a single worker, num_workers=0')
        self.validate_state_dict(self.state_dict())
        if not self._exhausted:
            for record in self.source:
                if len(self._buffer) < self.buffer_size:
                    self._buffer.append(record)
                    if len(self._buffer) < self.buffer_size:
                        continue
                else:
                    index = self._rng.randrange(len(self._buffer))
                    selected = self._buffer[index]
                    self._buffer[index] = record
                    yield self.transform(selected) if self.transform else selected
            self._exhausted = True
        while self._buffer:
            index = self._rng.randrange(len(self._buffer))
            selected = self._buffer.pop(index)
            yield self.transform(selected) if self.transform else selected

    def state_dict(self) -> dict[str, Any]:
        return {
            'schema_version': 1,
            'buffer_size': self.buffer_size,
            'seed': self.seed,
            'source': self.source.state_dict(),
            'buffer': copy.deepcopy(self._buffer),
            'exhausted': self._exhausted,
            'rng': self._encode_rng(),
        }

    def validate_state_dict(self, state: Any) -> None:
        if not isinstance(state, dict) or state.get('schema_version') != 1:
            raise ValueError('Unsupported buffered shuffle stream state')
        if state.get('buffer_size') != self.buffer_size or state.get('seed') != self.seed:
            raise ValueError('Buffered shuffle configuration differs')
        if type(state.get('exhausted')) is not bool:
            raise ValueError('Invalid buffered shuffle exhaustion flag')
        if not isinstance(state.get('buffer'), list) or len(state['buffer']) > self.buffer_size:
            raise ValueError('Buffered shuffle buffer exceeds declared buffer_size')
        self.source.validate_state_dict(state.get('source'))
        probe = random.Random()
        probe.setstate(self._decode_rng(state.get('rng')))

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.validate_state_dict(state)
        self.source.load_state_dict(state['source'])
        self._buffer = copy.deepcopy(state['buffer'])
        self._exhausted = state['exhausted']
        self._rng.setstate(self._decode_rng(state['rng']))
