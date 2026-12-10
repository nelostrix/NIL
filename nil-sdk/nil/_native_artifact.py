"""Exclusive publication of bounded native JSON artifacts."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def _sync_parent(path: Path) -> None:
    if os.name == 'posix':
        descriptor = os.open(path, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def save_json(path, state, *, label: str) -> Path:
    payload = json.dumps(state, allow_nan=False).encode('utf-8')
    if len(payload) > 16_000_000:
        raise ValueError(f'{label} artifact exceeds 16 MB')
    path = Path(path)
    # A private directory lets the staged file use the same umask as direct saves.
    with TemporaryDirectory(dir=path.parent, prefix='.nil-native-') as directory:
        staged = Path(directory) / 'artifact'
        with staged.open('xb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        # A POSIX rename could overwrite a competing writer. Windows rename
        # fails if the destination exists, including when it names a link.
        if os.name == 'nt':
            os.rename(staged, path)
        else:
            os.link(staged, path)
    _sync_parent(path.parent)
    return path


def load_json(path, *, label: str):
    path = Path(path)
    if path.is_symlink() or path.stat().st_size > 16_000_000:
        raise ValueError(f'Invalid {label} artifact')
    return json.loads(path.read_text(encoding='utf-8'))
