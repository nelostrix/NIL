"""Internal state and tensor packing for native incremental decoding."""

from contextlib import contextmanager
from dataclasses import dataclass, field
from math import sqrt
from weakref import ReferenceType

from ._native_tensor import (
    Tensor, _custom_callback_active, _forward_tangents, _matrix_product, _reverse_activity, _transpose_matrix,
)

_PAGE_SIZE = 16


@dataclass(frozen=True, slots=True, eq=False)
class _KVPage:
    length: int
    keys: tuple[tuple[float, ...], ...]
    values: tuple[tuple[float, ...], ...]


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


def _pack_page(key, value, start, length, tail=None):
    batch, heads, sequence, width = key.shape
    keys, values = [], []
    for stream in range(batch * heads):
        begin = (stream * sequence + start) * width
        end = begin + length * width
        k = tuple(_transpose_matrix(key._flat[begin:end], length, width))
        v = value._flat[begin:end]
        if tail is not None:
            previous = tail.keys[stream]
            k = tuple(entry for feature in range(width) for entry in (
                previous[feature * tail.length:(feature + 1) * tail.length]
                + k[feature * length:(feature + 1) * length]
            ))
            v = tail.values[stream] + v
        keys.append(k)
        values.append(v)
    return _KVPage(length + (tail.length if tail is not None else 0), tuple(keys), tuple(values))


def _append_pages(pages, key, value):
    length = key.shape[-2]
    result = list(pages)
    start = 0
    if result and result[-1].length < _PAGE_SIZE:
        tail = result.pop()
        start = min(length, _PAGE_SIZE - tail.length)
        result.append(_pack_page(key, value, 0, start, tail))
    for begin in range(start, length, _PAGE_SIZE):
        result.append(_pack_page(key, value, begin, min(length - begin, _PAGE_SIZE)))
    return tuple(result)


def _paged_attention(query, pages, past, kv_heads, kernel):
    """Use cached transposed keys and pack one value matrix per KV stream."""
    batch, heads, length, width = query.shape
    total = past + length
    rows = (heads // kv_heads) * length
    stride = rows * total
    score_scale = sqrt(width)
    scores = [0.] * (batch * kv_heads * stride)
    for stream in range(batch * kv_heads):
        queries = query._flat[stream * rows * width:(stream + 1) * rows * width]
        start = 0
        for page in pages:
            product = _matrix_product(queries, page.keys[stream], rows, width, page.length, kernel)
            for row in range(rows):
                begin = stream * stride + row * total + start
                scores[begin:begin + page.length] = [
                    score / score_scale for score in product[row * page.length:(row + 1) * page.length]
                ]
            start += page.length

    mask = None
    if length > 1:
        mask = [position <= past + row for row in range(length) for position in range(total)] * (batch * heads)
    probabilities = Tensor(scores, shape=(batch * heads * length, total)).softmax(mask=mask)
    results = []
    for stream in range(batch * kv_heads):
        values = [entry for page in pages for entry in page.values[stream]]
        weights = probabilities._flat[stream * stride:(stream + 1) * stride]
        results.extend(_matrix_product(weights, values, rows, total, width, kernel))
    return Tensor(results, shape=query.shape)
