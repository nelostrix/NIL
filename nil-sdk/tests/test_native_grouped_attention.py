"""Native grouped-query attention, decoder budgets and checkpoint compatibility."""

import math
from random import Random
import shutil
import sys

import pytest

from nil import native as n
from nil._native_tensor import unpack


@pytest.mark.parametrize('causal,kv_heads', [(True, 2), (False, 1)])
def test_grouped_query_matches_expanded_torch_heads_in_both_modes(causal, kv_heads):
    torch = pytest.importorskip('torch')
    rng = Random(2026)
    source_length = 3 if causal else 4
    shapes = (2, 4, 3, 2), (1, kv_heads, source_length, 2), (2, kv_heads, source_length, 3)
    data = [[rng.uniform(-1, 1) for _ in range(math.prod(shape))] for shape in shapes]
    directions = [[rng.uniform(-1, 1) for _ in range(math.prod(shape))] for shape in shapes]
    inputs = tuple(n.Tensor(values, shape=shape, requires_grad=True) for values, shape in zip(data, shapes))
    seeds = tuple(n.Tensor(values, shape=shape) for values, shape in zip(directions, shapes))
    reference = tuple(torch.tensor(values, dtype=torch.float64).reshape(shape).requires_grad_()
                      for values, shape in zip(data, shapes))
    reference_seeds = tuple(torch.tensor(values, dtype=torch.float64).reshape(shape)
                            for values, shape in zip(directions, shapes))

    def torch_attention(q, k, v):
        k = k.repeat_interleave(4 // kv_heads, dim=-3)
        v = v.repeat_interleave(4 // kv_heads, dim=-3)
        scores = q @ k.transpose(-1, -2) / math.sqrt(2)
        if causal:
            scores = scores.masked_fill(torch.ones((3, 3), dtype=torch.bool).triu(1), -torch.inf)
        return scores.softmax(-1) @ v

    def native_attention(q, k, v):
        return n.grouped_query_attention(q, k, v, causal=causal)

    expected, derivative = torch.func.jvp(torch_attention, reference, reference_seeds)
    actual, tangent = n.jvp(native_attention, inputs, seeds)
    assert actual.shape == (2, 4, 3, 3)
    assert unpack(actual.data)[1] == pytest.approx(expected.flatten().tolist(), rel=1e-12, abs=1e-12)
    assert unpack(tangent.data)[1] == pytest.approx(derivative.flatten().tolist(), rel=1e-12, abs=1e-12)
    (native_attention(*inputs)**2).mean().backward()
    expected.square().mean().backward()
    for tensor, other in zip(inputs, reference):
        assert unpack(tensor.grad)[1] == pytest.approx(other.grad.flatten().tolist(), rel=1e-11, abs=1e-12)


def test_grouped_query_handles_maximum_rank_with_broadcasting():
    q = n.Tensor([1.] * 8, shape=(2, 1, 1, 1, 1, 4, 1, 1), requires_grad=True)
    k = n.Tensor([2.] * 4, shape=(1, 2, 1, 1, 1, 2, 1, 1), requires_grad=True)
    v = n.Tensor([3., 4.], shape=(1, 1, 1, 1, 1, 2, 1, 1), requires_grad=True)
    result = n.grouped_query_attention(q, k, v, causal=True)
    assert result.shape == (2, 2, 1, 1, 1, 4, 1, 1)
    assert unpack(result.data)[1] == (3., 3., 4., 4.) * 4
    result.sum().backward()
    assert unpack(v.grad)[1] == (8., 8.)
    assert all(value == 0. for value in unpack(q.grad)[1] + unpack(k.grad)[1])


def test_grouped_attention_checks_head_counts_and_preserves_equal_head_path():
    a = n.Tensor([1., 2.], shape=(2, 1, 1))
    b = n.Tensor([1.] * 3, shape=(3, 1, 1))
    assert n.grouped_query_attention(a, a, a).data == n.scaled_dot_product_attention(a, a, a).data
    for values in ((a, b, b), (a, a, b)):
        with pytest.raises(ValueError, match='heads'):
            n.grouped_query_attention(*values)
    with pytest.raises(ValueError, match='divisor'):
        n.CausalLM(8, 12, 6, kv_heads=4)


def test_grouped_decoder_resumes_and_keeps_legacy_checkpoint_layout(tmp_path):
    tokens, labels = [[0, 1, 2, 3]], [[1, 2, 3, 4]]
    base = n.CausalLM(5, 16, 4, max_length=4, seed=8)
    equal = n.CausalLM(5, 16, 4, max_length=4, kv_heads=4, seed=8)
    grouped = n.CausalLM(5, 16, 4, max_length=4, kv_heads=2, seed=8)
    assert equal.state_dict() == base.state_dict()
    assert base.state_dict()['format'] == 'nil-native-causal-lm-v1'
    assert 'kv_heads' not in base.state_dict()['config']
    assert grouped.state_dict()['format'] == 'nil-native-causal-lm-v2'
    assert grouped.block0.key.weight.shape == grouped.block0.value.weight.shape == (16, 8)
    assert sum(p.numel() for p in base.parameters()) - sum(p.numel() for p in grouped.parameters()) == 272
    with pytest.raises(ValueError, match='format'):
        base.load_state_dict(grouped.state_dict())
    solver = n.Adam(grouped.parameters(), lr=.01)

    def step(model, optimizer):
        optimizer.zero_grad()
        loss = n.cross_entropy(model(tokens), labels)
        loss.backward(retain_graph=False)
        optimizer.step()
        return loss.item()

    first = step(grouped, solver)
    restored, resumed = n.load(n.save(grouped, tmp_path / 'grouped.json', optimizer=solver))
    for _ in range(5):
        assert step(restored, resumed) == step(grouped, solver)
    assert restored.state_dict() == grouped.state_dict()
    assert resumed.state_dict() == solver.state_dict()
    assert n.cross_entropy(restored(tokens), labels).item() < first


@pytest.mark.skipif(sys.platform not in ('linux', 'darwin') or not (shutil.which('cc') or shutil.which('clang')),
                    reason='requires a supported native C compiler')
def test_grouped_decoder_uses_explicit_c_matmul(tmp_path):
    kernel = n.load_cpu_kernel(n.build_cpu_kernel(tmp_path / 'kernel'))
    model = n.CausalLM(5, 8, 4, max_length=4, kv_heads=1, tie_weights=True)
    tokens = [[1, 2, 3]]
    actual = model(tokens, kernel=kernel)
    expected = model(tokens)
    assert unpack(actual.data)[1] == pytest.approx(unpack(expected.data)[1], rel=1e-11, abs=1e-12)
    assert model([[1, 2, 4]], kernel=kernel).data[0][:2] == actual.data[0][:2]
    (actual**2).mean().backward()
    compiled_grads = [unpack(parameter.grad)[1] for parameter in model.parameters()]
    for parameter in model.parameters():
        parameter.zero_grad()
    (expected**2).mean().backward()
    for recorded, parameter in zip(compiled_grads, model.parameters()):
        assert recorded == pytest.approx(unpack(parameter.grad)[1], rel=1e-11, abs=1e-12)
