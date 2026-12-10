"""Query-tiled attention with first-order recomputation in backward."""

from math import prod, sqrt
from weakref import WeakKeyDictionary, WeakSet

from ._native_tensor import (
    MAX_ELEMENTS, Tensor, _forward_tangents, _reverse_activity, _reverse_gradients,
    _reverse_order, _tracks_grad, broadcast_map, broadcast_shape, checked_shape,
)

_MAX_FORWARD_MACS = 64_000_000


def _check_tile_rows(tile_rows):
    if type(tile_rows) is not int or tile_rows <= 0:
        raise ValueError('Attention tile_rows must be a positive integer')


def _check_attention_work(batches, heads, queries, sources, depth, value_width):
    if batches * heads * queries * sources * (depth + value_width) > _MAX_FORWARD_MACS:
        raise ValueError('Attention tile execution exceeds the 64-million multiply-accumulate reference limit')


def _tile_attention(query, key, value, start, causal, kernel):
    rows, depth = query.shape
    sources = key.shape[0]
    scores = query.matmul(key.T, kernel=kernel) / sqrt(depth)
    mask = None
    if causal:
        mask = [column <= start + row for row in range(rows) for column in range(sources)]
    return scores.softmax(mask=mask).matmul(value, kernel=kernel)


def _recompute_vjp(tile, operands, seed, active_flags):
    active = WeakSet(operand for operand, tracked in zip(operands, active_flags) if tracked)
    token = _reverse_activity.set(active)
    try:
        output = tile(*operands)
        order = _reverse_order(output, active)
        gradients = _reverse_gradients(output, seed, order, active)
        return tuple(gradients.get(operand) for operand in operands)
    finally:
        _reverse_activity.reset(token)


def _tile_jvp(tile, operands, seeds):
    tangents = WeakKeyDictionary((operand, seed) for operand, seed in zip(operands, seeds) if seed is not None)
    token = _forward_tangents.set(tangents)
    try:
        output = tile(*operands)
        direction = tangents.get(output)
        return direction if direction is not None else (0.,) * output.numel()
    finally:
        _forward_tangents.reset(token)


def tiled_grouped_attention(query, key, value, *, causal, kernel, tile_rows):
    """Execute GQA in independent row tiles and retain only the operands."""
    _check_tile_rows(tile_rows)
    if type(causal) is not bool:
        raise TypeError('causal must be boolean')
    heads, queries, depth = query.shape[-3:]
    kv_heads, sources, key_depth = key.shape[-3:]
    _, value_length, value_width = value.shape[-3:]
    if depth != key_depth or sources != value_length:
        raise ValueError('Attention query/key depth and key/value length must match')
    if causal and queries != sources:
        raise ValueError('Native causal attention requires equal query and key lengths')
    leading = broadcast_shape(broadcast_shape(query.shape[:-3], key.shape[:-3]), value.shape[:-3])
    shape = checked_shape((*leading, heads, queries, value_width))
    _check_attention_work(prod(leading), heads, queries, sources, depth, value_width)
    parents = (query, key, value)
    arrays = tuple(operand._flat for operand in parents)
    batches = [broadcast_map(operand.shape[:-3], leading) for operand in parents]
    group_size = heads // kv_heads
    tile_rows = min(tile_rows, MAX_ELEMENTS // sources)

    def tiles():
        for qb, kb, vb in zip(*batches):
            for head in range(heads):
                kv = head // group_size
                q_offset = (qb * heads + head) * queries * depth
                k_offset = (kb * kv_heads + kv) * sources * depth
                v_offset = (vb * kv_heads + kv) * sources * value_width
                for start in range(0, queries, tile_rows):
                    rows = min(tile_rows, queries - start)
                    spans = ((q_offset + start * depth, rows * depth),
                             (k_offset, sources * depth), (v_offset, sources * value_width))
                    yield start, rows, spans

    def tile_inputs(rows, spans):
        shapes = ((rows, depth), (sources, depth), (sources, value_width))
        return [Tensor(data[offset:offset + count], shape=dimensions)
                for data, (offset, count), dimensions in zip(arrays, spans, shapes)]

    def run_tile(start, operands):
        return _tile_attention(*operands, start=start, causal=causal, kernel=kernel)

    values = []
    for start, rows, spans in tiles():
        values.extend(run_tile(start, tile_inputs(rows, spans))._flat)

    def backward(gradient):
        tracked = tuple(_tracks_grad(operand) for operand in parents)
        totals = [[0.] * operand.numel() if active else None for operand, active in zip(parents, tracked)]
        start_out = 0
        for start, rows, spans in tiles():
            stop_out = start_out + rows * value_width
            partials = _recompute_vjp(lambda *operands: run_tile(start, operands), tile_inputs(rows, spans),
                                      gradient[start_out:stop_out], tracked)
            for accumulator, values, (offset, _) in zip(totals, partials, spans):
                if values is not None:
                    for index, contribution in enumerate(values, start=offset):
                        accumulator[index] += contribution
            start_out = stop_out
        return [(parent, total) for parent, total in zip(parents, totals) if total is not None]

    def pushforward(*directions):
        result = []
        for start, rows, spans in tiles():
            seeds = [None if direction is None else direction[offset:offset + count]
                     for direction, (offset, count) in zip(directions, spans)]
            result.extend(_tile_jvp(lambda *operands: run_tile(start, operands), tile_inputs(rows, spans), seeds))
        return result

    return Tensor._op_flat(values, shape, parents, backward, jvp=pushforward)
