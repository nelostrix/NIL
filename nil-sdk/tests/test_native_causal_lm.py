"""Native sequence-model ownership, learned weights, parity and resume."""

import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from nil import native as n
from nil._native_tensor import unpack


def test_module_parameter_names_deduplicate_shared_leaves_and_children():
    child = n.Module()
    weights = n.Tensor([1., 2.], shape=(2,), requires_grad=True)
    child.register_parameter('weight', weights)
    root = n.Module()
    root.register_module('first', child)
    root.register_module('second', child)
    root.register_parameter('alias', weights)
    assert root.named_parameters() == [('first.weight', weights)]
    assert root.parameters() == [weights]
    with pytest.raises(ValueError, match='cycle'):
        child.register_module('parent', root)
    assert not hasattr(child, 'parent')
    with pytest.raises(ValueError, match='already exists'):
        root.register_parameter('first', weights)
    with pytest.raises(ValueError, match='differentiable native leaves'):
        root.register_parameter('intermediate', weights**2)
    root.load_parameter_state_dict({'first.weight': [3., 4.]})
    assert weights.data == (3., 4.) and root.alias is root.second.weight
    weights.requires_grad = False
    assert root.parameters() == [weights]
    assert root.parameter_state_dict() == {'first.weight': [3., 4.]}


@pytest.mark.parametrize('tie_weights', [False, True])
def test_causal_lm_matches_torch_composition_values_and_gradients(tie_weights):
    torch = pytest.importorskip('torch')
    from torch.nn import functional as f

    model = n.CausalLM(7, 6, 2, max_length=5, layers=2, hidden_width=9, tie_weights=tie_weights, seed=19)
    tokens = [[1, 2, 3], [4, 0, 5]]
    named = dict(model.named_parameters())
    reference = {key: torch.tensor(value.tolist(), dtype=torch.float64, requires_grad=True)
                 for key, value in named.items()}
    actual = model(tokens)
    x = reference['embedding'][torch.tensor(tokens)] + reference['position'][:3]
    mask = torch.ones((3, 3), dtype=torch.bool).triu(1)

    def linear(values, prefix):
        return values @ reference[prefix + '.weight'] + reference[prefix + '.bias']

    def norm(values, prefix):
        return f.layer_norm(values, (6,), reference[prefix + '.weight'], reference[prefix + '.bias'])

    for index in range(2):
        prefix = f'block{index}'
        y = norm(x, prefix + '.attention_norm')
        q, k, v = [linear(y, prefix + '.' + name).reshape(2, 3, 2, 3).transpose(1, 2)
                   for name in ('query', 'key', 'value')]
        scores = ((q @ k.transpose(-2, -1)) / 3**.5).masked_fill(mask, -torch.inf)
        attention = (scores.softmax(-1) @ v).transpose(1, 2).reshape(2, 3, 6)
        x = x + linear(attention, prefix + '.projection')
        hidden = linear(norm(x, prefix + '.feedforward_norm'), prefix + '.expand').tanh()
        x = x + linear(hidden, prefix + '.contract')
    final = norm(x, 'final_norm')
    expected = (final @ reference['embedding'].T + reference['output_bias']
                if tie_weights else linear(final, 'output'))
    assert actual.shape == (2, 3, 7)
    assert unpack(actual.data)[1] == pytest.approx(expected.flatten().tolist(), rel=1e-11, abs=1e-12)
    (actual**2).mean().backward()
    expected.square().mean().backward()
    for name, parameter in named.items():
        assert unpack(parameter.grad)[1] == pytest.approx(reference[name].grad.flatten().tolist(),
                                                           rel=1e-9, abs=1e-11)


def test_causal_prefix_is_independent_of_future_tokens_and_other_batch_rows():
    model = n.CausalLM(5, 8, 2, max_length=4, layers=2, tie_weights=True, seed=5)
    original = model([[0, 1, 2, 3], [2, 3, 4, 0]])
    changed = model([[0, 1, 3, 4], [1, 2, 3, 4]])
    short = model([[0, 1]])
    assert original.data[0][:2] == changed.data[0][:2] == short.data[0]
    assert original.data[0][-1] != changed.data[0][-1]


@pytest.mark.parametrize('optimizer_class', [n.Adam, n.SGD])
def test_causal_lm_save_resume_is_exact_and_preserves_parameter_order(tmp_path, optimizer_class):
    model = n.CausalLM(4, 8, 2, max_length=4, tie_weights=True, seed=7)
    solver = optimizer_class(model.parameters(), lr=.04)
    batches = [
        ([[0, 1, 2], [1, 2, 3]], [[1, 2, 3], [2, 3, 0]]),
        ([[2, 3, 0], [3, 0, 1]], [[3, 0, 1], [0, 1, 2]]),
    ]

    def update(net, optimizer, index):
        tokens, labels = batches[index % len(batches)]
        optimizer.zero_grad()
        loss = n.cross_entropy(net(tokens), labels)
        loss.backward(retain_graph=False)
        optimizer.step()
        return loss.item()

    for step in range(4):
        update(model, solver, step)
    path = n.save(model, tmp_path / 'sequence.json', optimizer=solver)
    restored, resumed = n.load(path)
    assert restored.state_dict() == model.state_dict()
    assert resumed.state_dict() == solver.state_dict()
    assert [name for name, _ in restored.named_parameters()] == [name for name, _ in model.named_parameters()]
    for step in range(4, 10):
        assert update(restored, resumed, step) == update(model, solver, step)
    assert restored.state_dict() == model.state_dict()
    assert resumed.state_dict() == solver.state_dict()
    with pytest.raises(FileExistsError):
        n.save(model, path)


def test_causal_lm_guards_input_budgets_and_configuration_before_state_updates():
    model = n.CausalLM(4, 8, 2, max_length=4)
    for tokens in ([], [0, 1], [[]], [[0, 1], [2]], [[True]], [[4]], [[0] * 5]):
        with pytest.raises(ValueError):
            model(tokens)
    with pytest.raises(ValueError, match='parameter budget'):
        n.CausalLM(32, 512, 8)
    with pytest.raises(ValueError, match='activation budget'):
        n.CausalLM(4, 8, 2, max_length=1000)
    with pytest.raises(ValueError, match='activation budget'):
        model([[0, 1, 2, 3]] * 4000)
    original = model.state_dict()
    corrupted = copy.deepcopy(original)
    corrupted['parameters']['embedding'][0][0] += 100
    corrupted['parameters']['output.bias'] = [[0.]]
    with pytest.raises(ValueError, match='parameter shape'):
        model.load_state_dict(corrupted)
    assert model.state_dict() == original
    corrupted = copy.deepcopy(original)
    corrupted['config']['layers'] = True
    with pytest.raises(ValueError, match='configuration'):
        model.load_state_dict(corrupted)
    assert model.state_dict() == original


def test_sequence_training_memory_budget_rejects_before_freezing_data(monkeypatch):
    model = n.CausalLM(4, 8, 2, max_length=4)
    optimizer = n.Adam(model.parameters(), lr=.01)
    tokens, targets = [[0, 1, 2]], [[1, 2, 3]]
    estimate = model.estimate_training_bytes(1, 3, optimizer='adam', dataset_tokens=3)
    assert estimate > model.estimate_training_bytes(1, 3, optimizer='sgd', dataset_tokens=3)
    import nil._native_sequence as sequence
    monkeypatch.setattr(sequence, '_freeze_dataset', lambda *args: pytest.fail('budget checked after data copy'))
    with pytest.raises(ValueError, match='exceeds memory budget'):
        n.SequenceTrainer(model, optimizer, tokens, targets, batch_size=1,
                          memory_budget_bytes=estimate - 1)
    monkeypatch.undo()
    trainer = n.SequenceTrainer(model, optimizer, tokens, targets, batch_size=1,
                                memory_budget_bytes=estimate)
    assert trainer.estimated_training_bytes == estimate
    with pytest.raises(ValueError, match='positive integer'):
        n.SequenceTrainer(model, optimizer, tokens, targets, batch_size=1, memory_budget_bytes=True)


def test_fp32_adam_matches_fp64_updates_with_global_clip_and_resume():
    fp64 = n.Tensor([1., -2., .5], requires_grad=True)
    fp32 = n.Tensor([1., -2., .5], requires_grad=True, dtype='float32')
    ref = n.Adam([fp64], lr=.01, max_grad_norm=.7, chunk_size=2)
    actual = n.Adam([fp32], lr=.01, max_grad_norm=.7, chunk_size=1)
    gradients = ([3., -4., 12.], [-.4, .2, .7], [1.5, -.8, .3], [0.1, 0.2, -0.4])
    for gradient in gradients[:3]:
        fp64.grad = gradient
        fp32.grad = gradient
        ref.step()
        actual.step()
    state = actual.state_dict()
    resumed = n.Adam([fp32], lr=.01, max_grad_norm=.7, chunk_size=1)
    resumed.load_state_dict(state)
    assert resumed.state_dict() == state
    fp64.grad = gradients[3]
    fp32.grad = gradients[3]
    ref.step()
    resumed.step()
    assert resumed.steps == ref.steps == 4
    assert list(fp32._flat) == pytest.approx(list(fp64._flat), rel=2e-6, abs=2e-7)
    assert list(resumed.first[0]) == pytest.approx(unpack(ref.first[0])[1], rel=2e-6, abs=2e-7)
    assert list(resumed.second[0]) == pytest.approx(unpack(ref.second[0])[1], rel=2e-6, abs=2e-7)


def test_fp32_adam_matches_torch_reference_when_available():
    torch = pytest.importorskip('torch')
    values = [1., -2., .5]
    native = n.Tensor(values, requires_grad=True, dtype='float32')
    optimizer = n.Adam([native], lr=.01, max_grad_norm=.7, chunk_size=2)
    reference = torch.tensor(values, dtype=torch.float32, requires_grad=True)
    torch_optimizer = torch.optim.Adam([reference], lr=.01)
    for gradient in ([3., -4., 12.], [-.4, .2, .7], [1.5, -.8, .3], [.1, .2, -.4]):
        native.grad = gradient
        optimizer.step()
        torch_optimizer.zero_grad(set_to_none=True)
        reference.grad = torch.tensor(gradient, dtype=torch.float32)
        torch.nn.utils.clip_grad_norm_([reference], .7)
        torch_optimizer.step()
    assert list(native._flat) == pytest.approx(reference.detach().tolist(), rel=2e-6, abs=2e-7)


@pytest.mark.skipif(sys.platform not in ('linux', 'darwin') or not (shutil.which('cc') or shutil.which('clang')),
                    reason='requires supported native C compiler')
def test_native_causal_lm_accepts_explicit_c_kernel(tmp_path):
    kernel = n.load_cpu_kernel(n.build_cpu_kernel(tmp_path / 'compiled'))
    model = n.CausalLM(4, 8, 2, max_length=4, tie_weights=True)
    eager = model([[0, 1, 2]])
    compiled = model([[0, 1, 2]], kernel=kernel)
    assert unpack(compiled.data)[1] == pytest.approx(unpack(eager.data)[1], rel=1e-10, abs=1e-12)
    (eager**2).mean().backward()
    expected = [unpack(item.grad)[1] for item in model.parameters()]
    for parameter in model.parameters():
        parameter.zero_grad()
    (compiled**2).mean().backward()
    for parameter, reference in zip(model.parameters(), expected):
        assert unpack(parameter.grad)[1] == pytest.approx(reference, rel=1e-8, abs=1e-10)


@pytest.fixture(scope='module')
def fp32_kernel(tmp_path_factory):
    if sys.platform not in ('linux', 'darwin') or not (shutil.which('cc') or shutil.which('clang')):
        pytest.skip('Requires supported native C compiler')
    return n.load_cpu_kernel(n.build_cpu_kernel(tmp_path_factory.mktemp('fp32-decoder-kernel')))


@pytest.mark.parametrize(('tile_rows', 'tie_weights'), [(None, True), (2, True), (2, False)])
def test_float32_decoder_values_and_all_parameter_gradients(fp32_kernel, tile_rows, tie_weights):
    options = dict(vocab_size=8, width=12, heads=3, kv_heads=1, max_length=4,
                   hidden_width=24, seed=7, tie_weights=tie_weights)
    eager = n.CausalLM(**options)
    native = n.CausalLM(**options, dtype='float32')
    tokens = [[1, 2, 1, 0], [0, 1, 0, 0]]
    changed = [[1, 2, 1, 7], [0, 1, 7, 7]]
    # The mixed-length loss uses only the six real positions.
    positions, labels = [0, 1, 2, 3, 4, 5], [2, 1, 0, 1, 1, 0]
    expected = eager(tokens, attention_tile_rows=tile_rows)
    actual = native(tokens, kernel=fp32_kernel, attention_tile_rows=tile_rows)
    assert actual.dtype == 'float32'
    assert unpack(actual.data)[1] == pytest.approx(unpack(expected.data)[1], rel=1e-4, abs=3e-6)
    future = native(changed, kernel=fp32_kernel, attention_tile_rows=tile_rows)
    assert actual.data[0][:3] == future.data[0][:3]
    assert actual.data[1][:2] == future.data[1][:2]

    def loss(output):
        return n.cross_entropy(output.reshape(-1, 8).take(positions), labels)

    actual_loss, expected_loss = loss(actual), loss(expected)
    assert actual_loss.dtype == 'float32'
    assert actual_loss.item() == pytest.approx(expected_loss.item(), rel=1e-5, abs=1e-6)
    actual_loss.backward(retain_graph=False)
    expected_loss.backward(retain_graph=False)
    reference = dict(eager.named_parameters())
    for name, parameter in native.named_parameters():
        assert parameter.dtype == 'float32'
        assert unpack(parameter.grad)[1] == pytest.approx(
            unpack(reference[name].grad)[1], rel=1e-4, abs=3e-6), name


def test_float32_decoder_archive_and_atomic_validation(tmp_path, fp32_kernel):
    model = n.CausalLM(8, 12, 3, kv_heads=1, dtype='float32', seed=7, tie_weights=True)
    tokens = [[1, 2, 1]]
    original = model.state_dict()
    restored, optimizer = n.load(n.save(model, tmp_path / 'decoder-fp32.json'))
    assert optimizer is None
    assert restored.state_dict() == original
    assert restored(tokens, kernel=fp32_kernel).data == model(tokens, kernel=fp32_kernel).data
    corrupt = copy.deepcopy(original)
    corrupt['parameters']['embedding'][0][0] = 0.5
    corrupt['parameters']['output_bias'][0] = 1e39
    with pytest.raises((ValueError, OverflowError)):
        model.load_state_dict(corrupt)
    assert model.state_dict() == original
    with pytest.raises(NotImplementedError, match='Cached native decoding requires float64'):
        model.decode(tokens, kernel=fp32_kernel)


def test_sequence_cli_resumes_in_fresh_dependency_free_processes(tmp_path):
    example = Path(__file__).resolve().parents[1] / 'examples/native_attention.py'
    env = {**os.environ, 'PYTHONPATH': str(Path(n.__file__).resolve().parent.parent)}

    def run(*args):
        output = subprocess.check_output([sys.executable, '-S', str(example), *args],
                                         cwd=tmp_path, env=env, timeout=30)
        return json.loads(output)

    split = run('--steps', '5', '--checkpoint', 'split.json')
    resumed = run('--steps', '7', '--resume', 'split.json', '--checkpoint', 'resumed.json')
    uninterrupted = run('--steps', '12', '--checkpoint', 'uninterrupted.json')
    assert split['steps'] == 5 and resumed['steps'] == 12
    assert resumed['initial_loss'] == split['final_loss']
    assert resumed['final_loss'] == uninterrupted['final_loss']
    assert (tmp_path / 'resumed.json').read_bytes() == (tmp_path / 'uninterrupted.json').read_bytes()
