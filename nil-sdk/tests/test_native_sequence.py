"""Exact minibatch and rate-schedule continuation for native decoders."""

import json
from random import Random
import shutil
import sys

import pytest

from nil import native as n
from nil._native_tensor import unpack


def _batch_data():
    tokens = [[i % 6, (i + 1) % 6, (i + 2) % 6] for i in range(5)]
    return tokens, [[(item + 1) % 6 for item in row] for row in tokens]


def _variable_data():
    tokens, targets = _batch_data()
    lengths = (1, 3, 2, 3, 1)
    return ([row[:length] for row, length in zip(tokens, lengths)],
            [row[:length] for row, length in zip(targets, lengths)])


def _trainer(optimizer_type, *, kernel=None, data=None, bucket_by_length=False, attention_tile_rows=None):
    tokens, targets = _batch_data() if data is None else data
    model = n.CausalLM(6, 8, 4, kv_heads=2, max_length=4, tie_weights=True, seed=7)
    optimizer = optimizer_type(model.parameters(), lr=.04)
    return n.SequenceTrainer(model, optimizer, tokens, targets, batch_size=2, seed=13,
                             decay_every=2, decay_factor=.5, bucket_by_length=bucket_by_length,
                             attention_tile_rows=attention_tile_rows, kernel=kernel)


@pytest.mark.parametrize('optimizer_type', [n.Adam, n.SGD])
def test_resume_matches_manual_minibatches_and_final_bytes(tmp_path, optimizer_type):
    tokens, targets = _batch_data()
    trainer = _trainer(optimizer_type)
    manual = _trainer(optimizer_type)
    expected = []
    for update in range(10):
        epoch, batch = divmod(update, 3)
        order = list(range(len(tokens)))
        Random(13 + epoch).shuffle(order)
        indices = order[batch * 2:batch * 2 + 2]
        predicted = manual.model([tokens[index] for index in indices])
        loss = n.cross_entropy(predicted, [targets[index] for index in indices])
        manual.optimizer.zero_grad()
        loss.backward(retain_graph=False)
        manual.optimizer.lr = .04 * .5 ** (update // 2)
        manual.optimizer.step()
        expected.append(loss.item())
    assert [trainer.step() for _ in range(5)] == expected[:5]
    resumed = n.SequenceTrainer.load(trainer.save(tmp_path / 'part.json'), tokens, targets)
    assert resumed.steps == 5
    assert [trainer.step() for _ in range(5)] == [resumed.step() for _ in range(5)] == expected[5:]
    assert trainer.optimizer.state_dict() == manual.optimizer.state_dict()
    assert trainer.model.state_dict() == manual.model.state_dict()
    assert resumed.save(tmp_path / 'resume.json').read_bytes() == trainer.save(tmp_path / 'whole.json').read_bytes()


def test_binary_checkpoint_round_trip_and_detects_shard_corruption(tmp_path):
    tokens, targets = _batch_data()
    trainer = _trainer(n.Adam)
    for _ in range(3):
        trainer.step()
    path = trainer.save_binary(tmp_path / 'binary-checkpoint')
    resumed = n.SequenceTrainer.load(path, tokens, targets)
    assert resumed.steps == trainer.steps
    assert [trainer.step() for _ in range(4)] == [resumed.step() for _ in range(4)]
    assert resumed.model.state_dict() == trainer.model.state_dict()
    assert resumed.optimizer.state_dict() == trainer.optimizer.state_dict()
    shard = next(path.glob('shard-*.f64'))
    shard.write_bytes(shard.read_bytes()[:-1])
    with pytest.raises(ValueError, match='shard size'):
        n.SequenceTrainer.load(path, tokens, targets)


def test_rejects_changed_dataset_and_checkpoint_boundary(tmp_path):
    tokens, targets = _batch_data()
    trainer = _trainer(n.Adam)
    trainer.step()
    path = trainer.save(tmp_path / 'train.json')
    swapped = tokens.copy()
    swapped[0], swapped[1] = swapped[1], swapped[0]
    with pytest.raises(ValueError, match='data differs'):
        n.SequenceTrainer.load(path, swapped, targets)
    with pytest.raises(ValueError, match='same shape'):
        n.SequenceTrainer.load(path, tokens, targets[:-1])
    record = json.loads(path.read_text())
    record['steps'] += 1
    corrupt = tmp_path / 'corrupt.json'
    corrupt.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='different update boundaries'):
        n.SequenceTrainer.load(corrupt, tokens, targets)
    with pytest.raises(ValueError, match='Unsupported native artifact'):
        n.load(path)


def test_failed_optimizer_step_does_not_consume_batch_or_rate(monkeypatch):
    trainer, expected = _trainer(n.Adam), _trainer(n.Adam)
    assert [trainer.step() for _ in range(2)] == [expected.step() for _ in range(2)]
    before_weights, before_state = trainer.model.state_dict(), trainer.optimizer.state_dict()

    def fail():
        assert trainer.optimizer.lr == .02
        raise ValueError('injected optimizer failure')

    with monkeypatch.context() as patch:
        patch.setattr(trainer.optimizer, 'step', fail)
        with pytest.raises(ValueError, match='injected optimizer failure'):
            trainer.step()
    assert trainer.steps == 2
    assert trainer.optimizer.state_dict() == before_state
    assert trainer.model.state_dict() == before_weights
    assert trainer.step() == expected.step()
    assert trainer.optimizer.state_dict() == expected.optimizer.state_dict()
    assert trainer.model.state_dict() == expected.model.state_dict()


def test_variable_length_minibatch_matches_unpadded_token_average():
    data = _variable_data()
    trainer = _trainer(n.SGD, data=data)
    manual = _trainer(n.SGD, data=data)
    tokens, targets = data
    order = list(range(len(tokens)))
    Random(13).shuffle(order)
    selected = order[:2]
    sizes = [len(tokens[i]) for i in selected]
    assert len(set(sizes)) == 2
    losses = [n.cross_entropy(manual.model([tokens[i]]), [targets[i]]) for i in selected]
    expected = sum(loss * size for loss, size in zip(losses, sizes)) / sum(sizes)
    expected.backward()
    assert trainer.step() == pytest.approx(expected.item(), rel=1e-12, abs=1e-12)
    for native_param, reference in zip(trainer.model.parameters(), manual.model.parameters()):
        assert unpack(native_param.grad)[1] == pytest.approx(unpack(reference.grad)[1], rel=1e-11, abs=1e-12)
    manual.optimizer.step()
    for native_param, reference in zip(trainer.model.parameters(), manual.model.parameters()):
        assert native_param._flat == pytest.approx(reference._flat, rel=1e-11, abs=1e-12)


def test_variable_rows_restore_exactly_and_validation_checks_each_target_row(tmp_path):
    data = _variable_data()
    trainer = _trainer(n.Adam, data=data)
    for _ in range(4):
        trainer.step()
    path = trainer.save(tmp_path / 'partial.json')
    resumed = n.SequenceTrainer.load(path, *data)
    assert [trainer.step() for _ in range(6)] == [resumed.step() for _ in range(6)]
    assert resumed.save(tmp_path / 'resumed.json').read_bytes() == trainer.save(tmp_path / 'full.json').read_bytes()
    tokens, targets = data
    wrong_shape = [row[:] for row in targets]
    wrong_shape[1].pop()
    with pytest.raises(ValueError, match='within each row'):
        n.SequenceTrainer.load(path, tokens, wrong_shape)
    changed = [row[:] for row in targets]
    changed[1][-1] = (changed[1][-1] + 1) % 6
    with pytest.raises(ValueError, match='data differs'):
        n.SequenceTrainer.load(path, tokens, changed)
    changed[1][-1] = True
    with pytest.raises(ValueError, match='token IDs'):
        n.SequenceTrainer.load(path, tokens, changed)


def test_length_buckets_reduce_padding_and_keep_every_example(tmp_path):
    data = _variable_data()
    trainer = _trainer(n.Adam, data=data, bucket_by_length=True)
    baseline = _trainer(n.Adam, data=data)
    lengths = list(map(len, data[0]))
    padded = []
    for variant in (baseline, trainer):
        total = 0
        for _ in range(2):
            seen = []
            for size in (2, 2, 1):
                indices = variant._indices()
                assert len(indices) == size
                seen.extend(indices)
                total += size * max(lengths[i] for i in indices)
                variant.step()
            assert sorted(seen) == list(range(len(lengths)))
        padded.append(total)
    assert padded[1] < padded[0]
    trainer.step()
    export = trainer.save(tmp_path / 'bucket.json')
    record = json.loads(export.read_text())
    assert record['format'] == 'nil-native-sequence-training-v2'
    assert record['configuration']['bucket_by_length'] is True
    resumed = n.SequenceTrainer.load(export, *data)
    assert [trainer.step() for _ in range(4)] == [resumed.step() for _ in range(4)]
    assert trainer.save(tmp_path / 'whole.json').read_bytes() == resumed.save(tmp_path / 'resume.json').read_bytes()
    record['configuration']['bucket_by_length'] = False
    invalid = tmp_path / 'invalid.json'
    invalid.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='configuration'):
        n.SequenceTrainer.load(invalid, *data)
    default = json.loads(baseline.save(tmp_path / 'default.json').read_text())
    assert default['format'] == 'nil-native-sequence-training-v1'
    assert 'bucket_by_length' not in default['configuration']


def test_sorted_buckets_can_fit_when_worst_case_padding_exceeds_budget():
    model = n.CausalLM(4, 4, 4, max_length=100)
    optimizer = n.SGD(model.parameters())
    rows = [[0], [1], [2], [3] * 100]
    with pytest.raises(ValueError, match='activation budget'):
        n.SequenceTrainer(model, optimizer, rows, rows, batch_size=3)
    trainer = n.SequenceTrainer(model, optimizer, rows, rows, batch_size=3, bucket_by_length=True)
    assert set(trainer._indices()) == {0, 1, 2}
    trainer.step()
    assert trainer._indices() == [3]
    assert trainer.step() > 0


def test_tiled_training_checkpoint_restores_execution_and_bucketing(tmp_path):
    data = _variable_data()
    trainer = _trainer(n.Adam, data=data, bucket_by_length=True, attention_tile_rows=2)
    for _ in range(4):
        trainer.step()
    checkpoint = trainer.save(tmp_path / 'partial.json')
    record = json.loads(checkpoint.read_text())
    assert record['format'] == 'nil-native-sequence-training-v3'
    assert record['configuration']['attention_tile_rows'] == 2
    assert record['configuration']['bucket_by_length'] is True
    resumed = n.SequenceTrainer.load(checkpoint, *data)
    assert [resumed.step() for _ in range(5)] == [trainer.step() for _ in range(5)]
    assert resumed.save(tmp_path / 'resumed.json').read_bytes() == trainer.save(tmp_path / 'whole.json').read_bytes()
    record['configuration']['attention_tile_rows'] = None
    invalid = tmp_path / 'invalid.json'
    invalid.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='positive integer'):
        n.SequenceTrainer.load(invalid, *data)


def test_tiled_trainer_preflight_allows_batches_above_dense_score_limit(tmp_path):
    model = n.CausalLM(4, 4, 4, max_length=100, kv_heads=1, seed=9)
    optimizer = n.SGD(model.parameters(), lr=.03)
    tokens = [[(index + stream) % 4 for index in range(100)] for stream in range(3)]
    targets = [[(token + 1) % 4 for token in row] for row in tokens]
    with pytest.raises(ValueError, match='activation budget'):
        n.SequenceTrainer(model, optimizer, tokens, targets, batch_size=3)
    trainer = n.SequenceTrainer(model, optimizer, tokens, targets, batch_size=3, attention_tile_rows=8)
    first = trainer.step()
    checkpoint = trainer.save(tmp_path / 'wide.json')
    resumed = n.SequenceTrainer.load(checkpoint, tokens, targets)
    second = resumed.step()
    assert second < first
    assert resumed.steps == 2


@pytest.mark.skipif(sys.platform not in ('linux', 'darwin') or not (shutil.which('cc') or shutil.which('clang')),
                    reason='requires a supported native C compiler')
@pytest.mark.parametrize('tile_rows', [None, 2])
def test_native_sequence_checkpoint_requires_explicit_saved_kernel(tmp_path, tile_rows):
    kernel = n.load_cpu_kernel(n.build_cpu_kernel(tmp_path / 'kernel'))
    tokens, targets = _variable_data()
    trainer = _trainer(n.SGD, kernel=kernel, data=(tokens, targets), attention_tile_rows=tile_rows)
    trainer.step()
    checkpoint = trainer.save(tmp_path / 'compiled.json')
    with pytest.raises(ValueError, match='saved execution kernel'):
        n.SequenceTrainer.load(checkpoint, tokens, targets)
    resumed = n.SequenceTrainer.load(checkpoint, tokens, targets, kernel=kernel)
    assert resumed.step() == trainer.step()
    assert resumed.model.state_dict() == trainer.model.state_dict()
