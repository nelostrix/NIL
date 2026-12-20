"""Capacity preflight and synchronous file-backed native Adam."""
from array import array
import stat

import pytest

from nil import native as n
from nil._native_offload import FileMomentStore, aligned_parameter_count, plan_capacity


def test_capacity_plan_counts_aligned_scratch_checkpoint_generations_and_chunk_buffers(tmp_path):
    assert aligned_parameter_count([1025, 1], 1024) == 3072
    plan = plan_capacity(parameter_count=1025, parameter_sizes=[1025], training_ram_bytes=1000, chunk_elements=1024,
                         checkpoint_generation_bytes=12000, retained_generations=2, headroom_bytes=500)
    assert plan['optimizer_scratch_bytes'] == 2 * 8192
    assert plan['chunk_buffer_bytes'] == 5 * 1024 * 4
    assert plan['ram_required_bytes'] == 1000 + 5 * 1024 * 4 + 2 * 12000
    assert plan['checkpoint_and_staging_bytes'] == 36000
    assert plan['disk_required_bytes'] == 16384 + 36000 + 500
    too_small = tmp_path / 'not-created'
    with pytest.raises(ValueError, match='Disk plan'):
        FileMomentStore(too_small, parameter_count=1025, chunk_elements=1024,
                        disk_budget_bytes=plan['disk_required_bytes'] - 1,
                        training_ram_bytes=1000, checkpoint_generation_bytes=12000,
                        headroom_bytes=500)
    assert not too_small.exists()
    with pytest.raises(ValueError, match='RAM plan'):
        FileMomentStore(too_small, parameter_count=1025, chunk_elements=1024,
                        disk_budget_bytes=100000, ram_budget_bytes=plan['ram_required_bytes'] - 1,
                        training_ram_bytes=1000, checkpoint_generation_bytes=12000,
                        headroom_bytes=500)
    assert not too_small.exists()


def test_file_backed_adam_matches_ram_adam_with_partial_tail_tile(tmp_path):
    left = n.Tensor([0.1 * i for i in range(1025)], requires_grad=True, dtype='float32')
    right = n.Tensor([0.1 * i for i in range(1025)], requires_grad=True, dtype='float32')
    config = dict(lr=.003, betas=(.9, .99), max_grad_norm=.8, chunk_size=1024)
    reference = n.Adam([left], **config)
    plan = plan_capacity(parameter_count=1025, parameter_sizes=[1025], training_ram_bytes=128, chunk_elements=1024,
                         checkpoint_generation_bytes=12000, retained_generations=2)
    actual = n.FileBackedAdam([right], tmp_path / 'adam-scratch', **config,
                              disk_budget_bytes=plan['disk_required_bytes'],
                              ram_budget_bytes=plan['ram_required_bytes'], training_ram_bytes=128,
                              checkpoint_generation_bytes=12000)
    gradients = [array('f', ((i % 17 - 8) / 10 for i in range(1025))),
                 array('f', ((i % 11 - 5) / 13 for i in range(1025))),
                 array('f', ((i % 7 - 3) / 9 for i in range(1025)))]
    for gradient in gradients:
        left.grad = list(gradient)
        right.grad = list(gradient)
        reference.step()
        actual.step()
    assert actual.steps == reference.steps == 3
    assert list(right._flat) == pytest.approx(list(left._flat), rel=3e-6, abs=3e-7)
    state = actual.state_dict()
    assert state['first'] == reference.state_dict()['first']
    assert state['second'] == reference.state_dict()['second']
    assert actual.store.high_water_marks['logical_scratch_bytes'] == 2 * 8192
    assert actual.capacity_plan == plan
    assert stat.S_IMODE((actual.store.path / 'first.f32').stat().st_mode) == 0o600
    assert stat.S_IMODE(actual.store.path.stat().st_mode) == 0o700
    actual.cleanup()


def test_offload_preflight_rejects_unaligned_and_existing_paths(tmp_path):
    parameter = n.Tensor([1.], requires_grad=True, dtype='float32')
    with pytest.raises(ValueError, match='4 KiB aligned'):
        n.FileBackedAdam([parameter], tmp_path / 'bad', chunk_size=12,
                         disk_budget_bytes=100000, ram_budget_bytes=100000, training_ram_bytes=1000)
    existing = tmp_path / 'existing'
    existing.mkdir()
    with pytest.raises(FileExistsError):
        n.FileBackedAdam([parameter], existing, chunk_size=1024,
                         disk_budget_bytes=1000000, ram_budget_bytes=1000000, training_ram_bytes=1000)


def test_partial_file_backed_update_stops_and_recovers_from_checkpoint(tmp_path):
    kernel = n.load_cpu_kernel(n.build_cpu_kernel(tmp_path / 'kernel'))
    model = n.CausalLM(4, 8, 2, max_length=4, dtype='float32', seed=8)
    sizes = [parameter.numel() for parameter in model.parameters()]
    params = sum(sizes)
    plan = plan_capacity(parameter_count=params, parameter_sizes=sizes, training_ram_bytes=100000,
                         chunk_elements=1024, retained_generations=1)
    optimizer = n.FileBackedAdam(model.parameters(), tmp_path / 'scratch', lr=.01,
                                 chunk_size=1024, disk_budget_bytes=plan['disk_required_bytes'],
                                 ram_budget_bytes=plan['ram_required_bytes'], training_ram_bytes=100000,
                                 retained_generations=1)
    tokens, targets = [[0, 1, 2], [1, 2, 3]], [[1, 2, 3], [2, 3, 0]]
    trainer = n.SequenceTrainer(model, optimizer, tokens, targets, batch_size=2, kernel=kernel)
    trainer.step()
    checkpoint = trainer.save(tmp_path / 'last-committed.json')
    expected = n.SequenceTrainer.load(checkpoint, tokens, targets, kernel=kernel)
    expected_loss = expected.step()
    original_write = optimizer.store.write_tile
    writes = 0

    def fail_mid_update(moment, offset, values, count=None):
        nonlocal writes
        writes += 1
        if writes == 2:
            raise OSError('injected short storage failure')
        return original_write(moment, offset, values, count)

    optimizer.store.write_tile = fail_mid_update
    with pytest.raises(OSError, match='injected'):
        trainer.step()
    assert trainer.steps == 1 and optimizer.steps == 1
    with pytest.raises(RuntimeError, match='restore the last committed checkpoint'):
        trainer.step()
    recovered = n.SequenceTrainer.load(
        checkpoint, tokens, targets, kernel=kernel,
        offload_options={'path': tmp_path / 'recovered-scratch', 'lr': .01,
                         'chunk_size': 1024, 'disk_budget_bytes': plan['disk_required_bytes'],
                         'ram_budget_bytes': plan['ram_required_bytes'], 'training_ram_bytes': 100000,
                         'retained_generations': 1})
    assert recovered.step() == expected_loss
    assert recovered.model.state_dict() == expected.model.state_dict()
    assert recovered.optimizer.state_dict() == expected.optimizer.state_dict()
    recovered.optimizer.cleanup()
    optimizer.cleanup()
