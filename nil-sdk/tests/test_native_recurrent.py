"""Native recurrent contracts, differential checks and reproducible continuation."""

import math
from random import Random
import shutil
import sys

import pytest

from nil import native as n
from nil._native_tensor import unpack


def flat(tensor):
    return unpack(tensor.data)[1]


def tuple_state(state):
    return state if isinstance(state, tuple) else (state,)


def states_for(cls, states):
    return tuple(states) if cls is n.LSTMCell else states[0]


@pytest.mark.parametrize('cls', [n.GRUCell, n.LSTMCell])
@pytest.mark.parametrize('batched,bias', [(True, True), (False, False)])
def test_cells_match_torch_scan_jvp_and_seeded_backward(cls, batched, bias):
    torch = pytest.importorskip('torch')
    rng = Random(2026)
    model = cls(2, 3, bias=bias, seed=15)
    oracle = getattr(torch.nn, cls.__name__)(2, 3, bias=bias, dtype=torch.float64)
    states = 2 if cls is n.LSTMCell else 1
    shapes = [(2, 4, 2) if batched else (4, 2)] + [(2, 3) if batched else (3,)] * states
    samples = [[rng.uniform(-2, 2) for _ in range(math.prod(shape))] for shape in shapes]
    directions = [[rng.uniform(-1, 1) for _ in range(math.prod(shape))] for shape in shapes]
    leaves = tuple(n.Tensor(value, shape=shape, requires_grad=True) for value, shape in zip(samples, shapes))
    native_tangents = tuple(n.Tensor(value, shape=shape) for value, shape in zip(directions, shapes))
    reference = tuple(torch.tensor(value, dtype=torch.float64).reshape(shape).requires_grad_()
                      for value, shape in zip(samples, shapes))
    torch_tangents = tuple(torch.tensor(value, dtype=torch.float64).reshape(shape)
                           for value, shape in zip(directions, shapes))
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            getattr(oracle, name).copy_(torch.tensor(parameter.data, dtype=torch.float64))

    def native_scan(values, *initial):
        return model.scan(values, states_for(cls, initial))[0]

    def torch_rollout(values, *initial):
        state = states_for(cls, initial)
        sequence = []
        for piece in values.unbind(-2):
            state = oracle(piece, state)
            sequence.append(tuple_state(state)[0])
        return torch.stack(sequence, dim=-2), state

    def torch_scan(values, *initial):
        return torch_rollout(values, *initial)[0]

    actual, tangent = n.jvp(native_scan, leaves, native_tangents)
    expected, expected_tangent = torch.func.jvp(torch_scan, reference, torch_tangents)
    assert actual.shape == tuple(expected.shape)
    assert flat(actual) == pytest.approx(expected.flatten().tolist(), abs=1e-12)
    assert flat(tangent) == pytest.approx(expected_tangent.flatten().tolist(), abs=1e-12)
    actual, native_final = model.scan(leaves[0], states_for(cls, leaves[1:]))
    expected, oracle_final = torch_rollout(*reference)
    seed_values = [rng.uniform(-1, 1) for _ in range(actual.numel())]
    native_seed = n.Tensor(seed_values, shape=actual.shape)
    torch_seed = torch.tensor(seed_values, dtype=torch.float64).reshape(expected.shape)
    native_loss, oracle_loss = (actual * native_seed).sum(), (expected * torch_seed).sum()
    for native, other in zip(tuple_state(native_final), tuple_state(oracle_final)):
        assert flat(native) == pytest.approx(other.flatten().tolist(), abs=1e-12)
        native_loss = native_loss + (native**2).mean()
        oracle_loss = oracle_loss + other.square().mean()
    native_loss.backward()
    oracle_loss.backward()
    for native, other in zip((*leaves, *model.parameters()), (*reference, *oracle.parameters())):
        assert unpack(native.grad)[1] == pytest.approx(other.grad.flatten().tolist(), rel=1e-11, abs=1e-12)


@pytest.mark.parametrize('cls', [n.GRUCell, n.LSTMCell])
def test_streaming_state_and_full_sequence_agree(cls):
    model = cls(2, 4, seed=9)
    sample = n.Tensor([[[.2, -.1], [1., 0.], [-1., 2.], [0., 1.]]], requires_grad=True)
    full, state = model.scan(sample)
    prefix, middle = model.scan(sample[:, :2])
    suffix, end = model.scan(sample[:, 2:], middle)
    assert prefix.data[0] + suffix.data[0] == full.data[0]
    assert tuple(piece.data for piece in tuple_state(state)) == tuple(piece.data for piece in tuple_state(end))
    step = model(sample[:, 3], model.scan(sample[:, :3])[1])
    assert tuple(piece.data for piece in tuple_state(state)) == tuple(piece.data for piece in tuple_state(step))

    def objective(sequence, final):
        return sequence.sum() + sum(piece.sum() for piece in tuple_state(final))

    objective(full, state).backward(retain_graph=False)
    leaves = [sample, *model.parameters()]
    gradients = [unpack(leaf.grad)[1] for leaf in leaves]
    for leaf in leaves:
        leaf.zero_grad()
    (objective(suffix, end) + prefix.sum()).backward(retain_graph=False)
    for leaf, expected in zip(leaves, gradients):
        assert unpack(leaf.grad)[1] == pytest.approx(expected, abs=1e-13)


@pytest.mark.parametrize('cls,solver', [(n.GRUCell, n.SGD), (n.LSTMCell, n.Adam)])
def test_checkpoint_continues_exact_cell_updates(cls, solver, tmp_path):
    cell = cls(2, 4, seed=19)
    optimizer = solver(cell.parameters(), lr=.04)
    values = n.Tensor([[.2, .5], [-.2, .4], [1., -.6]])

    def step(model, opt):
        opt.zero_grad()
        output, _ = model.scan(values)
        loss = ((output - .5)**2).mean()
        loss.backward(retain_graph=False)
        opt.step()
        return loss.item()

    initial = step(cell, optimizer)
    restored, resumed = n.load(n.save(cell, tmp_path / 'cell.json', optimizer=optimizer))
    assert type(restored) is cls
    for _ in range(12):
        current = step(cell, optimizer)
        assert step(restored, resumed) == current
    assert current < initial
    assert restored.state_dict() == cell.state_dict()
    assert resumed.state_dict() == optimizer.state_dict()
    corrupted = cell.state_dict()
    corrupted['config']['bias'] = 1
    with pytest.raises(ValueError, match='configuration'):
        restored.load_state_dict(corrupted)
    assert restored.state_dict() == cell.state_dict()


def test_state_validation_and_budgets():
    cell = n.LSTMCell(2, 3)
    with pytest.raises(ValueError, match='tuple'):
        cell(n.Tensor([1, 2], shape=(2,)), n.Tensor([0, 0, 0], shape=(3,)))
    with pytest.raises(ValueError, match='state tensors'):
        cell.scan(n.Tensor([[[1, 2]]]), (n.Tensor([0, 0, 0], shape=(3,)),) * 2)
    with pytest.raises(ValueError, match='256 steps'):
        n.GRUCell(1, 1).scan(n.Tensor([1] * 257, shape=(257, 1)))
    with pytest.raises(ValueError, match='multiply-accumulate'):
        n.GRUCell(4, 100).scan(n.Tensor([1] * (16 * 200 * 4), shape=(16, 200, 4)))
    with pytest.raises(ValueError, match='100,000-element'):
        cell(n.Tensor([1] * 20000, shape=(10000, 2)))
    with pytest.raises(ValueError, match='parameter budget'):
        n.LSTMCell(1000, 1000)


def test_gru_update_preserves_a_small_complementary_gate():
    cell = n.GRUCell(1, 1)
    cell.weight_ih.assign([[0.], [0.], [0.]])
    cell.weight_hh.assign([[0.], [0.], [0.]])
    cell.bias_hh.assign([0., 0., 0.])
    cell.bias_ih.assign([0., 50., 1.])
    start = n.Tensor([1e-30], shape=(1,))
    result = cell(n.Tensor([0.], shape=(1,)), start)
    expected = start.item() + math.exp(-50.) * math.tanh(1.)
    assert result.item() == pytest.approx(expected, rel=1e-14, abs=0.)


@pytest.mark.skipif(sys.platform not in ('linux', 'darwin') or not (shutil.which('cc') or shutil.which('clang')),
                    reason='requires a supported native C compiler')
def test_scan_batches_input_projection_with_explicit_c_forward_and_backward(tmp_path):
    compiled = n.load_cpu_kernel(n.build_cpu_kernel(tmp_path / 'kernel'))

    class KernelProbe:
        def __init__(self):
            self.calls = []

        def matmul(self, left, right, rows, inner, columns):
            self.calls.append((rows, inner, columns))
            return compiled.matmul(left, right, rows, inner, columns)

    kernel = KernelProbe()
    model = n.GRUCell(2, 4, seed=2)
    sample = n.Tensor([.3] * 20, shape=(2, 5, 2), requires_grad=True)
    actual, _ = model.scan(sample, kernel=kernel)
    expected, _ = model.scan(sample)
    assert kernel.calls == [(10, 2, 12), *[(2, 4, 12)] * 5]
    (actual**2).mean().backward()
    assert len(kernel.calls) > 6
    parameters = [sample, *model.parameters()]
    compiled_grads = [unpack(parameter.grad)[1] for parameter in parameters]
    for parameter in parameters:
        parameter.zero_grad()
    (expected**2).mean().backward()
    for recorded, parameter in zip(compiled_grads, parameters):
        assert recorded == pytest.approx(unpack(parameter.grad)[1], rel=1e-11, abs=1e-12)
