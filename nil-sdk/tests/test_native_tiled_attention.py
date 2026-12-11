"""Reference parity and inference/training boundaries for tiled attention."""

from math import prod
from random import Random
import shutil
import sys

import pytest

from nil import native as n
from nil._native_tensor import unpack


@pytest.mark.parametrize('causal', [False, True])
def test_tiled_attention_matches_dense_with_grouping_and_broadcast(causal):
    rng = Random(104)
    sources = 5 if causal else 7
    shapes = ((2, 1, 4, 5, 3), (1, 3, 2, sources, 3), (2, 1, 2, sources, 2))

    def leaf(shape):
        return n.Tensor([rng.uniform(-1., 1.) for _ in range(prod(shape))], shape=shape, requires_grad=True)

    inputs = tuple(leaf(shape) for shape in shapes)
    directions = tuple(leaf(shape).detach() for shape in shapes)

    def dense(q, k, v):
        return n.grouped_query_attention(q, k, v, causal=causal)

    def tiled(q, k, v):
        return n.grouped_query_attention(q, k, v, causal=causal, tile_rows=2)

    output, tangent = n.jvp(tiled, inputs, directions)
    expected, expected_tangent = n.jvp(dense, inputs, directions)
    assert output.shape == (2, 3, 4, 5, 2)
    assert output._flat == pytest.approx(expected._flat, abs=1e-13)
    assert tangent._flat == pytest.approx(expected_tangent._flat, rel=1e-12, abs=1e-13)
    seed = leaf(output.shape).detach()
    _, expected_gradients = n.vjp(dense, inputs, seed)
    _, gradients = n.vjp(tiled, inputs, seed)
    for got, want in zip(gradients, expected_gradients):
        assert got._flat == pytest.approx(want._flat, rel=1e-11, abs=1e-12)
    assert all(tensor.grad is None for tensor in inputs)
    tiled(*inputs).backward(seed)
    for got, want in zip(inputs, expected_gradients):
        assert unpack(got.grad)[1] == pytest.approx(want._flat, rel=1e-11, abs=1e-12)


def test_bounded_decoder_trains_above_dense_attention_score_limit():
    model = n.CausalLM(4, 4, 4, max_length=100, kv_heads=1, seed=8)
    token_row = [i % 4 for i in range(100)]
    with pytest.raises(ValueError, match='activation budget'):
        model([token_row] * 3)
    logits = model([token_row] * 3, attention_tile_rows=8)
    reference = model([token_row])
    assert logits.shape == (3, 100, 4)
    assert logits._flat == pytest.approx(reference._flat * 3, abs=1e-12)
    optimizer = n.SGD(model.parameters(), lr=.03)
    values = [token_row[1:] + [0]] * 3
    initial = n.cross_entropy(logits, values)
    initial.backward(retain_graph=False)
    assert all(parameter.grad is not None for parameter in model.parameters())
    optimizer.step()
    updated = n.cross_entropy(model([token_row] * 3, attention_tile_rows=8), values)
    assert updated.item() < initial.item()


def test_tiled_attention_aliases_and_stale_operands():
    q = n.Tensor([1., -.2, .3, -.9], shape=(1, 4, 1), requires_grad=True)
    expected = n.vjp(lambda x: n.grouped_query_attention(x, x, x), (q,), [[[1.], [1.], [1.], [1.]]])[1][0]
    actual = n.grouped_query_attention(q, q, q, tile_rows=2)
    actual.sum().backward()
    assert unpack(q.grad)[1] == pytest.approx(expected._flat, abs=1e-12)
    q.assign(q.data)
    with pytest.raises(RuntimeError, match='changed after'):
        actual.sum().backward()
    with pytest.raises(ValueError, match='tile_rows'):
        n.grouped_query_attention(q, q, q, tile_rows=True)


def test_causal_tile_does_not_multiply_keys_beyond_its_prefix():
    q = n.Tensor([1e308, 0.], shape=(1, 2, 1))
    k = n.Tensor([0., 1e308], shape=(1, 2, 1))
    v = n.Tensor([2., 3.], shape=(1, 2, 1))

    def attend(values):
        return n.grouped_query_attention(q, k, values, causal=True, tile_rows=1)

    output, tangent = n.jvp(attend, (v,), (n.Tensor([0., 2.], shape=v.shape),))
    assert output.data == (((2.,), (2.5,)),)
    assert tangent.data == (((0.,), (1.,)),)
    _, (dv,) = n.vjp(attend, (v,), [[[2.], [4.]]])
    assert dv.data == (((4.,), (2.,)),)
    with pytest.raises(ValueError, match='finite'):
        n.grouped_query_attention(q, k, v, tile_rows=1)


def test_tiled_attention_key_pullback_preserves_extreme_softmax_tails():
    q = n.Tensor([1., 1., 1.], shape=(1, 3, 1))
    k = n.Tensor([0., -750., -1.], shape=(1, 3, 1))
    v = n.Tensor([0., 1e100, 2.], shape=(1, 3, 1))
    seed = [[[1e150], [1e150], [1e150]]]

    def gradient(tile_rows):
        fn = lambda key: n.grouped_query_attention(q, key, v, causal=True, tile_rows=tile_rows)
        return n.vjp(fn, (k,), seed)[1][0]._flat

    expected = gradient(None)
    actual = gradient(1)
    assert expected[1] > 0.
    assert actual == pytest.approx(expected, rel=1e-13, abs=0.)


@pytest.mark.skipif(sys.platform not in ('linux', 'darwin') or not (shutil.which('cc') or shutil.which('clang')),
                    reason='requires a supported native C compiler')
def test_tiled_attention_with_explicit_compiled_projection(tmp_path):
    kernel = n.load_cpu_kernel(n.build_cpu_kernel(tmp_path / 'kernel'))
    model = n.CausalLM(5, 8, 4, max_length=5, kv_heads=2, seed=7)
    tokens = [[0, 1, 2, 3], [1, 0, 4, 1]]
    dense = model(tokens, kernel=kernel)
    tiled = model(tokens, kernel=kernel, attention_tile_rows=2)
    assert tiled._flat == pytest.approx(dense._flat, abs=1e-12)
    dense.mean().backward()
    expected = [unpack(parameter.grad)[1] for parameter in model.parameters()]
    for parameter in model.parameters():
        parameter.zero_grad()
    tiled.mean().backward()
    for parameter, oracle in zip(model.parameters(), expected):
        assert unpack(parameter.grad)[1] == pytest.approx(oracle, rel=1e-11, abs=1e-12)
