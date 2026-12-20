"""Composable local datasets; native PyTorch datasets/loaders are also accepted."""

import builtins
import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Callable, Iterable

from nil.runtime import require
from nil.data.native_tokens import TokenShardDataset, write_token_shards


class Records:
    def __init__(self, records: Iterable[Any]) -> None:
        self.records = list(records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int | slice) -> Any:
        return self.records[index]

    def map(self, transform: Callable[[Any], Any]) -> "Records":
        if not callable(transform):
            raise TypeError("transform must be callable")
        return Records(transform(item) for item in self.records)

    def filter(self, predicate: Callable[[Any], bool]) -> "Records":
        if not callable(predicate):
            raise TypeError("predicate must be callable")
        return Records(item for item in self.records if predicate(item))

    def validate(self, validator: Callable[[Any], bool]) -> "Records":
        if not callable(validator):
            raise TypeError("validator must be callable")
        for index, item in enumerate(self.records):
            if not validator(item):
                raise ValueError(f"Dataset validation failed at record {index}")
        return self

    def split(self, fraction: float = 0.8, seed: int = 0) -> tuple["Records", "Records"]:
        if isinstance(fraction, bool) or not 0 < fraction < 1:
            raise ValueError("fraction must be between zero and one")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        if len(self) < 2:
            raise ValueError("Need at least two records to split")
        indices = list(range(len(self)))
        random.Random(seed).shuffle(indices)
        cut = max(1, min(len(self) - 1, int(len(self) * fraction)))
        return (
            Records(self.records[i] for i in indices[:cut]),
            Records(self.records[i] for i in indices[cut:]),
        )

    def loader(self, batch_size: int = 32, shuffle: bool = False, **kwargs: Any) -> Any:
        return loader(self, batch_size=batch_size, shuffle=shuffle, **kwargs)


def open(path: str | Path, *, max_bytes: int = 64_000_000) -> Records:
    """Read local JSON arrays, JSONL or CSV. Never implicitly download data."""
    from nil._classical_common import positive_int

    positive_int(max_bytes, "max_bytes")
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Dataset path must be a regular file, not a symlink")
    if path.stat().st_size > max_bytes:
        raise ValueError("Dataset file exceeds max_bytes")
    with builtins.open(path, encoding="utf-8", newline="") as stream:
        if path.suffix == ".jsonl":
            return Records(json.loads(line) for line in stream if line.strip())
        if path.suffix == ".csv":
            return Records(csv.DictReader(stream))
        if path.suffix == ".json":
            value = json.load(stream)
            if not isinstance(value, list):
                raise ValueError("JSON dataset must contain an array")
            return Records(value)
    raise ValueError("Supported dataset extensions: .json, .jsonl, .csv")


def tensors(*values: Any) -> Any:
    torch = require("torch", "torch")
    if not values:
        raise ValueError("Provide at least one tensor")
    return torch.utils.data.TensorDataset(*(torch.as_tensor(v) for v in values))


def loader(dataset: Any, batch_size: int = 32, shuffle: bool = False, **kwargs: Any) -> Any:
    return require("torch", "torch").utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, **kwargs
    )


def fingerprint(path: str | Path) -> str:
    """Streaming SHA-256 content identifier for a single local file."""
    digest = hashlib.sha256()
    with builtins.open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot(
    records: Iterable[Any],
    path: str | Path,
    *,
    max_records: int = 1000000,
    max_bytes: int = 100000000,
) -> Path:
    """Publish a new immutable JSONL dataset snapshot; never replace a prior one."""
    import itertools
    import os
    import shutil
    import tempfile
    from nil._classical_common import positive_int

    positive_int(max_records, "max_records")
    positive_int(max_bytes, "max_bytes")
    destination = Path(path).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".nil-data-", dir=destination.parent))
    try:
        count, size = 0, 0
        with builtins.open(temporary / "records.jsonl", "wb") as stream:
            for index, record in enumerate(itertools.islice(records, max_records + 1)):
                if index == max_records:
                    raise ValueError("Snapshot exceeds max_records")
                encoded = (json.dumps(record, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
                size += len(encoded)
                if size > max_bytes:
                    raise ValueError("Snapshot exceeds max_bytes")
                stream.write(encoded)
                count += 1
        if not count:
            raise ValueError("A snapshot needs at least one record")
        manifest = {"schema_version": 1, "format": "nil-jsonl", "record_count": count,
                    "bytes": size, "sha256": fingerprint(temporary / "records.jsonl")}
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        destination.mkdir()
        try:
            os.replace(temporary / "records.jsonl", destination / "records.jsonl")
            os.replace(temporary / "manifest.json", destination / "manifest.json")
        except BaseException:
            (destination / "records.jsonl").unlink(missing_ok=True)
            destination.rmdir()
            raise
        return destination
    finally:
        shutil.rmtree(temporary)


def load_snapshot(
    path: str | Path,
    *,
    max_records: int = 1000000,
    max_bytes: int = 100000000,
) -> Records:
    """Validate an immutable JSON snapshot and return a fresh Records instance."""
    from nil._classical_common import positive_int
    positive_int(max_records, "max_records")
    positive_int(max_bytes, "max_bytes")
    root = Path(path)
    artifact, metadata = root / "records.jsonl", root / "manifest.json"
    if root.is_symlink() or artifact.is_symlink() or metadata.is_symlink():
        raise ValueError("Dataset snapshots must not use symlinks")
    if metadata.stat().st_size > 65536:
        raise ValueError("Snapshot manifest is too large")
    manifest = json.loads(metadata.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int or manifest.get("schema_version") != 1 or manifest.get("format") != "nil-jsonl" or type(manifest.get("record_count")) is not int or type(manifest.get("bytes")) is not int:
        raise ValueError("Unsupported dataset snapshot manifest")
    if not 0 < manifest["record_count"] <= max_records or not 0 < artifact.stat().st_size <= max_bytes:
        raise ValueError("Snapshot exceeds loading limits or is empty")
    if artifact.stat().st_size != manifest["bytes"] or fingerprint(artifact) != manifest.get("sha256"):
        raise ValueError("Snapshot integrity check failed")
    with builtins.open(artifact, encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    if len(records) != manifest["record_count"]:
        raise ValueError("Snapshot record count differs from manifest")
    return Records(records)


def jsonl_stream(
    path: str | Path,
    transform: Callable[[Any], Any] | None = None,
    *,
    shuffle_buffer: int | None = None,
    seed: int = 0,
    max_line_bytes: int = 8 * 1024 * 1024,
) -> Any:
    """Single-worker JSONL iterator with a validated byte cursor, no materialization.

    When shuffle_buffer is given, returns a memory-bounded reservoir shuffle
    stream over the immutable JSONL file. Transform identity/behavior must stay
    the same across resume. Use saved immutable data; source checksums are
    verified at checkpoint/recovery.
    """
    if shuffle_buffer is not None:
        from nil.data._stream import BufferedShuffleStream
        return BufferedShuffleStream(
            path,
            transform,
            buffer_size=shuffle_buffer,
            seed=seed,
            max_line_bytes=max_line_bytes,
        )
    from nil.data._stream import JsonlStream
    return JsonlStream(path, transform, max_line_bytes=max_line_bytes)
