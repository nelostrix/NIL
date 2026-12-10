"""Internal state and tensor packing for native incremental decoding."""

from contextlib import contextmanager
from dataclasses import dataclass, field
from weakref import ReferenceType

from ._native_tensor import Tensor, _custom_callback_active, _forward_tangents, _reverse_activity


@dataclass(frozen=True, slots=True, eq=False)
class _DecoderCache:
    """A branchable inference snapshot returned by CausalLM.decode."""

    length: int
    batch_size: int
    elements: int
    _model: ReferenceType = field(repr=False, compare=False)
    _versions: tuple = field(repr=False, compare=False)
    _kernel: object = field(repr=False, compare=False)
    _blocks: tuple = field(repr=False, compare=False)


@contextmanager
def _inference():
    if (_forward_tangents.get() is not None or _reverse_activity.get() is not None
            or _custom_callback_active.get()):
        raise RuntimeError('Cached decoder inference cannot run inside differentiation')
    token = _reverse_activity.set(frozenset())
    try:
        yield
    finally:
        _reverse_activity.reset(token)


def _append_cache(previous, current):
    batch, heads, length, width = current.shape
    past = previous.shape[-2]
    left, right = past * width, length * width
    flat = []
    for index in range(batch * heads):
        flat.extend(previous._flat[index * left:(index + 1) * left])
        flat.extend(current._flat[index * right:(index + 1) * right])
    return Tensor(flat, shape=(batch, heads, past + length, width))
