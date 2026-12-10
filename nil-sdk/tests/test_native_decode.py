"""Native cached decoding, logits parity and cache ownership."""

from dataclasses import FrozenInstanceError
import shutil
import sys

import pytest

from nil import native as n
from nil._native_tensor import unpack


@pytest.mark.parametrize('kv_heads,tie_weights', [(4, False), (2, True), (1, False)])
def test_cached_chunks_and_branches_match_dense_logits(kv_heads, tie_weights):
    model = n.CausalLM(8, 8, 4, max_length=6, layers=2, kv_heads=kv_heads, tie_weights=tie_weights, seed=17)
    tokens = [[1, 2, 3, 4, 5, 6], [0, 6, 5, 4, 3, 2]]
    expected = model(tokens)
    first, cache = model.decode([row[:2] for row in tokens])
    middle, longer = model.decode([row[2:5] for row in tokens], cache)
    final, full = model.decode([row[5:] for row in tokens], longer)
    actual = tuple(x + y + z for x, y, z in zip(first.data, middle.data, final.data))
    assert unpack(actual)[1] == pytest.approx(expected._flat, rel=1e-12, abs=1e-12)
    assert (cache.length, longer.length, full.length) == (2, 5, 6)
    assert full.batch_size == 2
    assert full.elements == 2 * 2 * 2 * 6 * kv_heads * 2
    assert not (first.requires_grad or middle.requires_grad or final.requires_grad)
    with pytest.raises(FrozenInstanceError):
        cache.length = 3
    branch, independent = model.decode([[7], [3]], cache)
    alternate = model([tokens[0][:2] + [7], tokens[1][:2] + [3]])
    assert branch._flat == pytest.approx(alternate[:, 2:]._flat, abs=1e-12)
    assert independent is not longer
    assert cache.length == 2


def test_cache_invalidation_limits_and_no_nested_differentiation():
    model = n.CausalLM(4, 8, 4, max_length=4, kv_heads=2)
    _, cache = model.decode([[1, 2, 3]])
    with pytest.raises(ValueError, match='configured maximum'):
        model.decode([[1, 2]], cache)
    with pytest.raises(ValueError, match='batch size'):
        model.decode([[1], [2]], cache)
    with pytest.raises(ValueError, match='decoder instance'):
        n.CausalLM(4, 8, 4).decode([[1]], cache)
    with pytest.raises(RuntimeError, match='inside differentiation'):
        n.jvp(lambda _: model.decode([[1]])[0], (n.Tensor(1.),), (None,))
    model.embedding.assign(model.embedding.data)
    with pytest.raises(ValueError, match='parameters changed'):
        model.decode([[1]], cache)
    loss = model([[1, 2]]).sum()
    loss.backward()
    assert model.embedding.grad is not None


def test_immutable_pages_share_completed_prefixes_between_branches():
    model = n.CausalLM(5, 8, 4, max_length=36, kv_heads=2, layers=2, seed=21)
    prefix = [i % 5 for i in range(19)]
    _, original = model.decode([prefix])
    branch_a, cache_a = model.decode([[1] * 14], original)
    branch_b, cache_b = model.decode([[2] * 14], original)
    for prefix_pages, a, b in zip(original._blocks, cache_a._blocks, cache_b._blocks, strict=True):
        assert [page.length for page in prefix_pages] == [16, 3]
        assert [page.length for page in a] == [16, 16, 1]
        assert a[0] is b[0] is prefix_pages[0]
        assert a[1] is not b[1] and a[1] is not prefix_pages[1]
        assert a[2] is not b[2]
        assert len(a[0].keys) == len(a[0].values) == 2
    for token, logits in ((1, branch_a), (2, branch_b)):
        reference = model([prefix + [token] * 14])[:, 19:]
        assert logits._flat == pytest.approx(reference._flat, rel=1e-12, abs=1e-12)


def test_cached_chunks_can_fit_when_dense_score_workspace_exceeds_budget():
    model = n.CausalLM(4, 4, 4, max_length=100, kv_heads=1, seed=21)
    row = [i % 4 for i in range(100)]
    with pytest.raises(ValueError, match='activation budget'):
        model([row] * 3)
    expected = model([row]).data[0][-1]
    cache = None
    for start in range(0, 100, 20):
        logits, cache = model.decode([row[start:start + 20]] * 3, cache)
    assert all(sequence[-1] == pytest.approx(expected, abs=1e-12) for sequence in logits.data)
    assert cache.length == 100
    assert cache.elements == 600
    with pytest.raises(ValueError, match='cache exceeds'):
        n.CausalLM(4, 8, 4, layers=4).decode([[0]] * 2000)


@pytest.mark.skipif(sys.platform not in ('linux', 'darwin') or not (shutil.which('cc') or shutil.which('clang')),
                    reason='requires a supported native C compiler')
def test_cached_compiled_decode_matches_same_kernel_and_rejects_mode_switch(tmp_path):
    kernel = n.load_cpu_kernel(n.build_cpu_kernel(tmp_path / 'kernel'))
    model = n.CausalLM(5, 8, 4, max_length=5, kv_heads=2)
    _, cache = model.decode([[3, 4]], kernel=kernel)
    with pytest.raises(ValueError, match='same execution kernel'):
        model.decode([[1, 2]], cache)
    final, _ = model.decode([[1, 2]], cache, kernel=kernel)
    expected = model([[3, 4, 1, 2]], kernel=kernel)[:, 2:]
    assert final._flat == pytest.approx(expected._flat, abs=1e-12)
