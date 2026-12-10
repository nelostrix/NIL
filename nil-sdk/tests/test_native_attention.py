import json
import os
from pathlib import Path
from random import Random
import subprocess
import sys

import pytest

from nil import native as n
from nil._native_tensor import unpack


def test_take_accumulates_repeated_indices_on_a_nonleading_axis():
    values = n.Tensor(list(range(12)), shape=(2, 3, 2), requires_grad=True)
    result = values.take([-1, 0, -1], axis=1)
    assert result.tolist() == [[[4., 5.], [0., 1.], [4., 5.]], [[10., 11.], [6., 7.], [10., 11.]]]
    result.sum().backward()
    assert values.grad == (((1., 1.), (0., 0.), (2., 2.)), ((1., 1.), (0., 0.), (2., 2.)))
    with pytest.raises(IndexError):
        values.take([True])
    with pytest.raises(IndexError):
        values.take([3], axis=1)


def test_softmax_mask_is_stable_and_rejects_empty_groups():
    values = n.Tensor([[1.7e308, -1.7e308, 0.], [2., 99., 2.]], requires_grad=True)
    result = values.softmax(mask=[True, True, False, True, False, True])
    assert result.tolist() == [[1., 0., 0.], [.5, 0., .5]]
    result.backward([[1., 1., 1.], [2., 3., -2.]])
    assert values.grad == ((0., 0., 0.), (1., 0., -1.))
    with pytest.raises(ValueError, match="retain"):
        values.softmax(mask=[True] * 3 + [False] * 3)
    with pytest.raises(ValueError, match="boolean"):
        values.softmax(mask=[1] * 6)


@pytest.mark.parametrize("causal", [False, True])
def test_attention_matches_independent_torch_float64_forward_and_gradients(causal):
    torch = pytest.importorskip("torch")
    from math import prod, sqrt

    rng = Random(7)
    shapes = ((2, 1, 3, 2), (1, 2, 3, 2), (1, 2, 3, 4))
    data = [[rng.uniform(-1, 1) for _ in range(prod(shape))] for shape in shapes]
    query, key, value = native_inputs = [
        n.Tensor(items, shape=shape, requires_grad=True) for items, shape in zip(data, shapes)
    ]
    tq, tk, tv = reference_inputs = [
        torch.tensor(items, dtype=torch.float64).reshape(shape).requires_grad_()
        for items, shape in zip(data, shapes)
    ]
    actual = n.scaled_dot_product_attention(query, key, value, causal=causal)
    scores = tq @ tk.transpose(-2, -1) / sqrt(tq.shape[-1])
    if causal:
        scores = scores.masked_fill(torch.ones((3, 3), dtype=torch.bool).triu(1), -torch.inf)
    expected = scores.softmax(dim=-1) @ tv
    assert unpack(actual.tolist())[1] == pytest.approx(expected.detach().flatten().tolist(), abs=1e-12)
    ((actual ** 2).mean()).backward()
    (expected ** 2).mean().backward()
    for tensor, reference in zip(native_inputs, reference_inputs):
        assert unpack(tensor.grad)[1] == pytest.approx(
            reference.grad.flatten().tolist(), abs=1e-12, rel=1e-12
        )


def test_native_attention_example_learns_without_site_packages(tmp_path):
    example = Path(__file__).resolve().parents[1] / "examples/native_attention.py"
    result = subprocess.run(
        [sys.executable, "-S", str(example)], cwd=tmp_path, check=True, text=True,
        capture_output=True, timeout=30,
        env={**os.environ, "PYTHONPATH": str(Path(n.__file__).resolve().parent.parent)},
    )
    report = json.loads(result.stdout)
    assert report["initial_query_gradient_max"] > 0
    assert report["final_loss"] < report["initial_loss"] * .3
    assert report["accuracy"] == 1.
