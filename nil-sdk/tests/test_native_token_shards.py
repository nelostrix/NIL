"""Versioned local token shards and resumable streaming trainer input."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from nil.data.native_tokens import TokenShardDataset, write_token_shards
from nil import native as n


def samples():
    return [([0, 1, 2], [1, 2, 3]), ([1, 2], [2, 3]), ([2, 3, 0], [3, 0, 1]),
            ([3, 0], [0, 1]), ([0, 2, 1], [2, 1, 3])]


def test_token_shards_validate_metadata_hashes_and_stream_bounded_batches(tmp_path):
    manifest = write_token_shards(tmp_path / 'train', samples(), tokenizer_id='fixture-v1',
                                  split='train', vocab_size=4, max_sequence_length=4, shard_size=2)
    dataset = TokenShardDataset(manifest, expected_split='train', vocab_size=4,
                                max_sequence_length=4, shuffle_buffer=2)
    assert dataset.sequence_count == 5 and dataset.token_count == 13
    first = list(dataset.iter_batches(2, seed=5, epoch=1))
    assert first == list(dataset.iter_batches(2, seed=5, epoch=1))
    assert sum(len(batch) for batch in first) == 5
    with pytest.raises(ValueError, match='split'):
        TokenShardDataset(manifest, expected_split='validation')
    shard = tmp_path / 'train' / 'tokens-00000.jsonl'
    shard.write_bytes(shard.read_bytes() + b'{')
    with pytest.raises(ValueError, match='SHA-256'):
        TokenShardDataset(manifest)


def test_sharded_sequence_training_resume_is_exact(tmp_path):
    manifest = write_token_shards(tmp_path / 'train', samples(), tokenizer_id='fixture-v1',
                                  split='train', vocab_size=4, max_sequence_length=4, shard_size=2)
    dataset = TokenShardDataset(manifest, shuffle_buffer=3)
    model = n.CausalLM(4, 8, 2, max_length=4, dtype='float32', seed=6)
    kernel = n.load_cpu_kernel(n.build_cpu_kernel(tmp_path / 'kernel'))
    solver = n.Adam(model.parameters(), lr=.01, max_grad_norm=1., chunk_size=17)
    trainer = n.SequenceTrainer(model, solver, dataset, None, batch_size=2, seed=9,
                                attention_tile_rows=2, kernel=kernel)
    loss_prefix = [trainer.step() for _ in range(2)]
    checkpoint = trainer.save(tmp_path / 'stream.json')
    restored_data = TokenShardDataset(manifest, shuffle_buffer=3)
    resumed = n.SequenceTrainer.load(checkpoint, restored_data, None, kernel=kernel)
    loss_suffix = [resumed.step() for _ in range(4)]
    continuous_data = TokenShardDataset(manifest, shuffle_buffer=3)
    continuous_model = n.CausalLM(4, 8, 2, max_length=4, dtype='float32', seed=6)
    continuous = n.SequenceTrainer(continuous_model, n.Adam(continuous_model.parameters(), lr=.01,
                                        max_grad_norm=1., chunk_size=17), continuous_data, None,
                                   batch_size=2, seed=9, attention_tile_rows=2, kernel=kernel)
    losses = [continuous.step() for _ in range(6)]
    assert loss_prefix + loss_suffix == losses
    assert resumed.model.state_dict() == continuous.model.state_dict()
    assert resumed.optimizer.state_dict() == continuous.optimizer.state_dict()


def test_shard_cursor_does_not_advance_when_optimizer_commit_fails(tmp_path, monkeypatch):
    manifest = write_token_shards(tmp_path / 'train', samples(), tokenizer_id='fixture-v1',
                                  split='train', vocab_size=4, max_sequence_length=4)
    model = n.CausalLM(4, 8, 2, max_length=4, seed=4)
    optimizer = n.Adam(model.parameters(), lr=.01)
    trainer = n.SequenceTrainer(model, optimizer, TokenShardDataset(manifest), None,
                                batch_size=2, seed=7)
    expected = trainer._shard_batch()
    original = optimizer.step
    calls = 0

    def fail_once():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError('injected update failure')
        return original()

    monkeypatch.setattr(optimizer, 'step', fail_once)
    with pytest.raises(OSError, match='injected'):
        trainer.step()
    assert trainer.steps == 0 and trainer._shard_batch() == expected
    trainer.step()
    assert trainer.steps == 1


def test_token_shard_module_imports_without_optional_frameworks():
    code = "import sys; from nil.data.native_tokens import TokenShardDataset; assert 'torch' not in sys.modules"
    env = {**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[1])}
    subprocess.run([sys.executable, '-S', '-c', code], check=True, env=env, timeout=15)
