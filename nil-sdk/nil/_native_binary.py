"""Bounded binary shards for native sequence checkpoints."""
import json
import math
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import hashlib

_SHARD_BYTES = 1 << 20
_FORMAT = 'nil-native-binary-checkpoint-v1'


def _shape(values):
    if not isinstance(values, list) or not values:
        return None
    if all(type(value) in (int, float) and math.isfinite(value) for value in values):
        return (len(values),)
    if all(isinstance(value, list) for value in values):
        children = [_shape(value) for value in values]
        if children and children[0] and all(shape == children[0] for shape in children):
            return (len(values),) + children[0]
    return None


def _flatten(values):
    if not isinstance(values, list):
        return [values]
    return [item for value in values for item in _flatten(value)]


def save_binary(path, state, metadata):
    path = Path(path)
    if path.exists() or path.is_symlink() or not path.parent.is_dir():
        raise FileExistsError(path)
    shards = []

    def encode(value):
        shape = _shape(value)
        if shape:
            raw_values = _flatten(value)
            if any(not math.isfinite(float(item)) for item in raw_values):
                raise ValueError('Checkpoint arrays must contain finite numbers')
            per_shard = _SHARD_BYTES // 8
            refs = []
            for start in range(0, len(raw_values), per_shard):
                number = len(shards)
                name = f'shard-{number:06d}.f64'
                payload = struct.pack('<' + 'd' * len(raw_values[start:start + per_shard]),
                                      *raw_values[start:start + per_shard])
                shards.append((name, payload))
                refs.append({'file': name, 'offset': start, 'count': len(payload) // 8,
                             'sha256': hashlib.sha256(payload).hexdigest()})
            return {'$array': {'shape': shape, 'length': len(raw_values), 'shards': refs}}
        if isinstance(value, dict):
            return {key: encode(item) for key, item in value.items()}
        if isinstance(value, list):
            return [encode(item) for item in value]
        return value

    encoded = encode(state)
    manifest = {'format': _FORMAT, 'metadata': metadata, 'state': encoded,
                'model_format': state['checkpoint']['model']['format'],
                'optimizer_format': state['checkpoint']['optimizer']['format']}
    with TemporaryDirectory(dir=path.parent, prefix='.nil-native-binary-') as temp:
        stage = Path(temp) / 'checkpoint'
        stage.mkdir(mode=0o700)
        for name, payload in shards:
            target = stage / name
            with target.open('xb') as stream:
                stream.write(payload); stream.flush(); os.fsync(stream.fileno())
        with (stage / 'manifest.json').open('xb') as stream:
            stream.write(json.dumps(manifest, allow_nan=False, separators=(',', ':')).encode())
            stream.flush(); os.fsync(stream.fileno())
        if os.name == 'posix':
            descriptor = os.open(stage, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
            try: os.fsync(descriptor)
            finally: os.close(descriptor)
        os.rename(stage, path)
    return path


def load_binary(path):
    path = Path(path)
    if path.is_symlink() or not path.is_dir():
        raise ValueError('Invalid binary sequence checkpoint')
    manifest_path = path / 'manifest.json'
    if manifest_path.is_symlink() or manifest_path.stat().st_size > 16_000_000:
        raise ValueError('Invalid binary sequence manifest')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if not isinstance(manifest, dict) or manifest.get('format') != _FORMAT:
        raise ValueError('Unsupported binary sequence checkpoint')

    def decode(value):
        if isinstance(value, dict) and set(value) == {'$array'}:
            info = value['$array']; values = []
            for ref in info['shards']:
                name = ref['file']
                if (not isinstance(name, str) or Path(name).name != name or not name.endswith('.f64')):
                    raise ValueError('Invalid binary checkpoint shard path')
                shard = path / name
                if shard.is_symlink() or shard.stat().st_size != ref['count'] * 8 or ref['count'] > _SHARD_BYTES // 8:
                    raise ValueError('Invalid binary checkpoint shard size')
                raw = shard.read_bytes()
                if hashlib.sha256(raw).hexdigest() != ref['sha256']:
                    raise ValueError('Binary checkpoint shard digest differs')
                values.extend(struct.unpack('<' + 'd' * ref['count'], raw))
            if len(values) != info['length'] or math.prod(info['shape']) != len(values):
                raise ValueError('Binary checkpoint array length differs')
            def nest(start, shape):
                if len(shape) == 1: return values[start:start + shape[0]]
                width = math.prod(shape[1:])
                return [nest(start + i * width, shape[1:]) for i in range(shape[0])]
            return nest(0, info['shape'])
        if isinstance(value, dict): return {key: decode(item) for key, item in value.items()}
        if isinstance(value, list): return [decode(item) for item in value]
        return value

    return decode(manifest['state']), manifest['metadata']
