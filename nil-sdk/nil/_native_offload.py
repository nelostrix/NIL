"""Capacity proofs and synchronous private FP32 Adam moment storage."""
from array import array
import os
from pathlib import Path
import shutil

_ALIGNMENT = 4096


def _positive(name, value, *, zero=False):
    if type(value) is not int or value < (0 if zero else 1):
        raise ValueError(f'{name} must be a positive integer' if not zero else f'{name} must be a nonnegative integer')


def _align(value):
    return (value + _ALIGNMENT - 1) // _ALIGNMENT * _ALIGNMENT


def aligned_parameter_count(parameter_sizes, chunk_elements):
    _positive('chunk_elements', chunk_elements)
    if not isinstance(parameter_sizes, (tuple, list)) or not parameter_sizes:
        raise ValueError('parameter_sizes must be a nonempty sequence')
    for size in parameter_sizes:
        _positive('parameter size', size)
    return sum((size + chunk_elements - 1) // chunk_elements * chunk_elements
               for size in parameter_sizes)


def plan_capacity(*, parameter_count, training_ram_bytes, chunk_elements,
                  checkpoint_generation_bytes=None, retained_generations=2, headroom_bytes=0,
                  parameter_sizes=None):
    """Return a preallocation RAM/disk proof for FP32 Adam offload."""
    for name, value in (('parameter_count', parameter_count), ('chunk_elements', chunk_elements),
                        ('retained_generations', retained_generations)):
        _positive(name, value)
    _positive('training_ram_bytes', training_ram_bytes, zero=True)
    if parameter_sizes is not None:
        parameter_count = aligned_parameter_count(parameter_sizes, chunk_elements)
    if checkpoint_generation_bytes is None:
        # Reserve space for three decimal FP32 arrays and their JSON separators/metadata.
        checkpoint_generation_bytes = parameter_count * 3 * 24
    _positive('checkpoint_generation_bytes', checkpoint_generation_bytes)
    _positive('headroom_bytes', headroom_bytes, zero=True)
    scratch_bytes = 2 * _align(parameter_count * 4)
    checkpoint_bytes = checkpoint_generation_bytes * (retained_generations + 1)
    return {'schema_version': 1, 'parameter_count': parameter_count,
            'optimizer_scratch_bytes': scratch_bytes,
            'chunk_buffer_bytes': 5 * chunk_elements * 4,
            'checkpoint_staging_ram_bytes': 2 * checkpoint_generation_bytes,
            'ram_required_bytes': training_ram_bytes + 5 * chunk_elements * 4 + 2 * checkpoint_generation_bytes,
            'checkpoint_generation_bytes': checkpoint_generation_bytes,
            'checkpoint_and_staging_bytes': checkpoint_bytes,
            'headroom_bytes': headroom_bytes,
            'disk_required_bytes': scratch_bytes + checkpoint_bytes + headroom_bytes}


class FileMomentStore:
    """Two aligned FP32 moment files with exclusive directory ownership."""
    def __init__(self, path, *, parameter_count, chunk_elements, disk_budget_bytes,
                 training_ram_bytes=0, checkpoint_generation_bytes=None,
                 retained_generations=2, headroom_bytes=0, ram_budget_bytes=None):
        if not all(hasattr(os, name) for name in ('preadv', 'pwrite')):
            raise NotImplementedError('File-backed Adam requires positioned read and write support')
        self.path = Path(path).absolute()
        for name, value in (('parameter_count', parameter_count), ('chunk_elements', chunk_elements),
                            ('disk_budget_bytes', disk_budget_bytes)):
            _positive(name, value)
        if chunk_elements * 4 % _ALIGNMENT:
            raise ValueError('File-backed Adam chunk size must be 4 KiB aligned')
        self.plan = plan_capacity(parameter_count=parameter_count, training_ram_bytes=training_ram_bytes,
                                  chunk_elements=chunk_elements,
                                  checkpoint_generation_bytes=checkpoint_generation_bytes,
                                  retained_generations=retained_generations, headroom_bytes=headroom_bytes)
        if ram_budget_bytes is not None:
            _positive('ram_budget_bytes', ram_budget_bytes)
            if self.plan['ram_required_bytes'] > ram_budget_bytes:
                raise ValueError(f"RAM plan {self.plan['ram_required_bytes']} exceeds budget {ram_budget_bytes}")
        if self.plan['disk_required_bytes'] > disk_budget_bytes:
            raise ValueError(f"Disk plan {self.plan['disk_required_bytes']} exceeds budget {disk_budget_bytes}")
        if self.path.exists() or self.path.is_symlink():
            raise FileExistsError('Optimizer scratch path must be new and exclusively owned')
        if not self.path.parent.is_dir() or self.path.parent.is_symlink():
            raise ValueError('Optimizer scratch parent must be an existing regular directory')
        free = shutil.disk_usage(self.path.parent).free
        if free < self.plan['disk_required_bytes']:
            raise OSError(f"Insufficient free space: need {self.plan['disk_required_bytes']} bytes, have {free}")
        self.parameter_count, self.chunk_elements = parameter_count, chunk_elements
        self.reservation_mode = 'posix_fallocate' if hasattr(os, 'posix_fallocate') else 'ftruncate'
        self._fds = []
        self._closed = False
        self._failed = False
        self.path.mkdir(mode=0o700)
        try:
            for name in ('first.f32', 'second.f32'):
                descriptor = os.open(self.path / name, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
                self._fds.append(descriptor)
                size = _align(parameter_count * 4)
                if self.reservation_mode == 'posix_fallocate':
                    os.posix_fallocate(descriptor, 0, size)
                else:
                    os.ftruncate(descriptor, size)
            self.flush()
        except BaseException:
            self.close()
            shutil.rmtree(self.path, ignore_errors=True)
            raise

    def _check_tile(self, offset, values, count=None):
        if self._closed or self._failed:
            raise RuntimeError('Optimizer scratch is closed or damaged')
        count = len(values) if count is None else count
        if (type(offset) is not int or offset < 0 or not isinstance(values, array)
                or values.typecode != 'f' or type(count) is not int or count < 0
                or count > len(values) or count > self.chunk_elements
                or len(values) > self.chunk_elements
                or offset + count > self.parameter_count):
            raise ValueError('Invalid FP32 optimizer tile')

    def read_tile(self, moment, offset, count, output=None):
        if (self._closed or self._failed or type(moment) is not int or moment not in (0, 1)
                or type(offset) is not int or type(count) is not int or offset < 0 or count < 0
                or offset + count > self.parameter_count or count > self.chunk_elements):
            raise ValueError('Invalid FP32 optimizer read tile')
        if output is None:
            output = array('f', [0]) * count
        if not isinstance(output, array) or output.typecode != 'f' or len(output) < count:
            raise ValueError('Read output must be a reusable FP32 tile buffer')
        remaining, position = count * 4, offset * 4
        try:
            view = memoryview(output).cast('B')[:remaining]
            while remaining:
                read = os.preadv(self._fds[moment], [view], position)
                if not read:
                    raise OSError('Short optimizer moment read')
                view = view[read:]
                position += read
                remaining -= read
            return output
        except BaseException:
            self._failed = True
            raise

    def write_tile(self, moment, offset, values, count=None):
        count = len(values) if count is None else count
        self._check_tile(offset, values, count)
        if (type(moment) is not int or moment not in (0, 1) or type(count) is not int
                or count < 0 or count > len(values) or count > self.chunk_elements
                or offset + count > self.parameter_count):
            raise ValueError('Invalid FP32 optimizer write tile')
        payload = memoryview(values).cast('B')[:count * 4]
        position = offset * 4
        try:
            while payload:
                written = os.pwrite(self._fds[moment], payload, position)
                if written <= 0:
                    raise OSError('Short optimizer moment write')
                position += written
                payload = payload[written:]
        except BaseException:
            self._failed = True
            raise

    def flush(self):
        if self._closed:
            raise RuntimeError('Optimizer scratch is closed')
        try:
            for descriptor in self._fds:
                os.fsync(descriptor)
        except BaseException:
            self._failed = True
            raise

    def close(self):
        if self._closed:
            return
        for descriptor in self._fds:
            try:
                os.close(descriptor)
            except OSError:
                pass
        self._fds.clear()
        self._closed = True

    def cleanup(self):
        self.close()
        if self.path.exists() and not self.path.is_symlink():
            shutil.rmtree(self.path)

    @property
    def high_water_marks(self):
        if not self.path.exists() or self.path.is_symlink():
            return {'logical_scratch_bytes': 0, 'allocated_scratch_bytes': 0,
                    'ram_staging_bytes': 5 * self.chunk_elements * 4,
                    'reservation_mode': self.reservation_mode}
        files = [self.path / 'first.f32', self.path / 'second.f32']
        stats = [path.stat() for path in files]
        return {'logical_scratch_bytes': sum(path.stat().st_size for path in files),
                'allocated_scratch_bytes': sum(stat.st_blocks * 512 if hasattr(stat, 'st_blocks')
                                               else stat.st_size for stat in stats),
                'ram_staging_bytes': 5 * self.chunk_elements * 4,
                'reservation_mode': self.reservation_mode}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
