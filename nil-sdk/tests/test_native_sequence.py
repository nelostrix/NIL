"""Exact minibatch and rate-schedule continuation for native decoders."""

import json
from random import Random
import shutil
import sys

import pytest

from nil import native as n


def _batch_data():
    tokens = [[i % 6, (i + 1) % 6, (i + 2) % 6] for i in range(5)]
    return tokens, [[(item + 1) % 6 for item in row] for row in tokens]


def _trainer(optimizer_type, *, kernel=None):
    tokens, targets = _batch_data()
    model = n.CausalLM(6, 8, 4, kv_heads=2, max_length=4, tie_weights=True, seed=7)
    optimizer = optimizer_type(model.parameters(), lr=.04)
    return n.SequenceTrainer(model, optimizer, tokens, targets, batch_size=2, seed=13,
                             decay_every=2, decay_factor=.5, kernel=kernel)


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


@pytest.mark.skipif(sys.platform not in ('linux', 'darwin') or not (shutil.which('cc') or shutil.which('clang')),
                    reason='requires a supported native C compiler')
def test_native_sequence_checkpoint_requires_explicit_saved_kernel(tmp_path):
    kernel = n.load_cpu_kernel(n.build_cpu_kernel(tmp_path / 'kernel'))
    trainer = _trainer(n.SGD, kernel=kernel)
    tokens, targets = _batch_data()
    trainer.step()
    checkpoint = trainer.save(tmp_path / 'compiled.json')
    with pytest.raises(ValueError, match='saved execution kernel'):
        n.SequenceTrainer.load(checkpoint, tokens, targets)
    resumed = n.SequenceTrainer.load(checkpoint, tokens, targets, kernel=kernel)
    assert resumed.step() == trainer.step()
    assert resumed.model.state_dict() == trainer.model.state_dict()
