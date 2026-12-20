"""Query-tiled attention with first-order recomputation in backward."""

from array import array
from math import isfinite, prod, sqrt

from ._native_tensor import (
    MAX_ELEMENTS, Tensor, _float32, _matrix_product, _require_fp32_kernel, _softmax_pullback, _softmax_rows,
    _tracks_grad, _transpose_matrix, broadcast_map, broadcast_shape, checked_shape,
)

_MAX_FORWARD_MACS = 64_000_000


def _check_tile_rows(tile_rows):
    if type(tile_rows) is not int or tile_rows <= 0:
        raise ValueError('Attention tile_rows must be a positive integer')


def _check_attention_work(batches, heads, queries, sources, depth, value_width):
    if batches * heads * queries * sources * (depth + value_width) > _MAX_FORWARD_MACS:
        raise ValueError('Attention tile execution exceeds the 64-million multiply-accumulate reference limit')


def _add_terms(left, right):
    if left is None:
        return right
    if right is None:
        return left
    return [a + b for a, b in zip(left, right)]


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
    fp32 = query.dtype == 'float32'
    if fp32:
        _require_fp32_kernel(kernel)
    arrays = tuple(operand._flat for operand in parents)
    batches = [broadcast_map(operand.shape[:-3], leading) for operand in parents]
    group_size = heads // kv_heads
    tile_rows = min(tile_rows, MAX_ELEMENTS // sources)
    scale = sqrt(depth)

    def tiles():
        for qb, kb, vb in zip(*batches):
            for head in range(heads):
                kv = head // group_size
                q_offset = (qb * heads + head) * queries * depth
                k_offset = (kb * kv_heads + kv) * sources * depth
                v_offset = (vb * kv_heads + kv) * sources * value_width
                for start in range(0, queries, tile_rows):
                    rows = min(tile_rows, queries - start)
                    columns = start + rows if causal else sources
                    spans = ((q_offset + start * depth, rows * depth),
                             (k_offset, columns * depth), (v_offset, columns * value_width))
                    yield start, rows, columns, spans

    def tile_inputs(spans):
        return [data[offset:offset + count] for data, (offset, count) in zip(arrays, spans)]

    def multiply(left, right, rows, inner, columns):
        if fp32:
            left = left if isinstance(left, array) else _float32(left)
            right = right if isinstance(right, array) else _float32(right)
        return _matrix_product(left, right, rows, inner, columns, kernel)

    def normalize(q, kt, start, rows, columns):
        logits = [score / scale for score in multiply(q, kt, rows, depth, columns)]
        if not all(map(isfinite, logits)):
            raise ValueError('Tensor values must be finite numbers')
        groups = [range(row * columns, row * columns + (start + row + 1 if causal else columns))
                  for row in range(rows)]
        probabilities, normalizers = _softmax_rows(logits, groups)
        return probabilities, groups, logits, normalizers

    values = array('f') if fp32 else []
    for start, rows, columns, spans in tiles():
        q, k, v = tile_inputs(spans)
        probabilities, *_ = normalize(q, _transpose_matrix(k, columns, depth), start, rows, columns)
        values.extend(multiply(probabilities, v, rows, columns, value_width))

    def backward(gradient):
        tracked = tuple(_tracks_grad(operand) for operand in parents)
        totals = [[0.] * operand.numel() if active else None for operand, active in zip(parents, tracked)]
        start_out = 0
        for start, rows, columns, spans in tiles():
            stop_out = start_out + rows * value_width
            seed = gradient[start_out:stop_out]
            q, k, v = tile_inputs(spans)
            probabilities, groups, logits, normalizers = normalize(
                q, _transpose_matrix(k, columns, depth), start, rows, columns)
            dq = dk = dv = None
            if tracked[0] or tracked[1]:
                dp = multiply(seed, _transpose_matrix(v, columns, value_width), rows, value_width, columns)
                ds = [d / scale for d in _softmax_pullback(dp, groups, logits, probabilities, normalizers)]
                if tracked[0]:
                    dq = multiply(ds, k, rows, columns, depth)
                if tracked[1]:
                    dk = multiply(_transpose_matrix(ds, rows, columns), q, columns, rows, depth)
            if tracked[2]:
                dv = multiply(_transpose_matrix(probabilities, rows, columns), seed, columns, rows, value_width)
            for accumulator, partial, (offset, _) in zip(totals, (dq, dk, dv), spans):
                if partial is not None:
                    for index, contribution in enumerate(partial, start=offset):
                        accumulator[index] += contribution
            start_out = stop_out
        return [(parent, total) for parent, total in zip(parents, totals) if total is not None]

    def pushforward(*directions):
        result = []
        for start, rows, columns, spans in tiles():
            dq, dk, dv = [None if direction is None else direction[offset:offset + count]
                          for direction, (offset, count) in zip(directions, spans)]
            q, k, v = tile_inputs(spans)
            kt = _transpose_matrix(k, columns, depth)
            probabilities, groups, logits, normalizers = normalize(q, kt, start, rows, columns)
            from_scores = from_values = None
            if dq is not None or dk is not None:
                q_term = multiply(dq, kt, rows, depth, columns) if dq is not None else None
                k_term = (multiply(q, _transpose_matrix(dk, columns, depth), rows, depth, columns)
                          if dk is not None else None)
                ds = [d / scale for d in _add_terms(q_term, k_term)]
                if not all(map(isfinite, ds)):
                    raise ValueError('Tensor values must be finite numbers')
                dp = _softmax_pullback(ds, groups, logits, probabilities, normalizers)
                from_scores = multiply(dp, v, rows, columns, value_width)
            if dv is not None:
                from_values = multiply(probabilities, dv, rows, columns, value_width)
            result.extend(_add_terms(from_scores, from_values))
        return result

    return Tensor._op_flat(values, shape, parents, backward, jvp=pushforward, fp32=True, kernel32=kernel)
