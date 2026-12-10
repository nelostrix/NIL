"""Native artifact publication and recovery boundaries."""

from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys
from threading import Barrier

import pytest

from nil import native as n
from nil import _native_artifact as artifact


@pytest.mark.parametrize('kind', ['model', 'tensor', 'sparse'])
def test_concurrent_native_saves_publish_one_complete_artifact(tmp_path, kind):
    path = tmp_path / 'artifact.json'
    barrier = Barrier(2)
    if kind == 'model':
        values = [n.Linear(1, 1, seed=index) for index in (1, 2)]
        save, load = n.save, n.load
    elif kind == 'tensor':
        values = [n.Tensor(index) for index in (1, 2)]
        save, load = n.save_tensor, n.load_tensor
    else:
        values = [n.SparseCOO([(0, 0)], [index], (1, 1)) for index in (1, 2)]
        save, load = n.save_sparse, n.load_sparse

    def publish(index):
        barrier.wait(timeout=5)
        try:
            assert save(values[index], path) == path
        except FileExistsError:
            return None
        return index

    with ThreadPoolExecutor(max_workers=2) as pool:
        winners = [winner for winner in pool.map(publish, range(2)) if winner is not None]
    assert len(winners) == 1
    expected = values[winners[0]]
    restored = load(path)
    if kind == 'model':
        assert restored[0].state_dict() == expected.state_dict()
    elif kind == 'tensor':
        assert restored.data == expected.data
    else:
        assert restored.state_dict() == expected.state_dict()
    assert list(tmp_path.iterdir()) == [path]


def test_failed_file_sync_leaves_destination_available_for_retry(tmp_path, monkeypatch):
    path = tmp_path / 'model.json'
    model = n.Linear(1, 2, seed=10)

    def fail_sync(_):
        raise OSError('injected file sync failure')

    with monkeypatch.context() as patch:
        patch.setattr(artifact.os, 'fsync', fail_sync)
        with pytest.raises(OSError, match='injected file sync failure'):
            n.save(model, path)
    assert list(tmp_path.iterdir()) == []
    assert n.load(n.save(model, path))[0].state_dict() == model.state_dict()


def test_error_after_publication_leaves_complete_artifact(tmp_path, monkeypatch):
    path = tmp_path / 'tensor.json'
    tensor = n.Tensor([3., 5.])

    def fail_sync(_):
        raise OSError('injected directory sync failure')

    with monkeypatch.context() as patch:
        patch.setattr(artifact, '_sync_parent', fail_sync)
        with pytest.raises(OSError, match='injected directory sync failure'):
            n.save_tensor(tensor, path)
    assert n.load_tensor(path).data == tensor.data
    assert list(tmp_path.iterdir()) == [path]
    with pytest.raises(FileExistsError):
        n.save_tensor(n.Tensor(7.), path)


def test_existing_symlink_is_preserved(tmp_path):
    path, target = tmp_path / 'artifact.json', tmp_path / 'target.json'
    try:
        path.symlink_to(target)
    except (NotImplementedError, OSError):
        if os.name != 'nt':
            raise
        pytest.skip('Host has no symlink creation permission')
    with pytest.raises(FileExistsError):
        n.save_tensor(n.Tensor(3.), path)
    assert path.is_symlink()
    assert not target.exists()


def test_process_interruption_before_publication_leaves_no_target(tmp_path):
    path = tmp_path / 'tensor.json'
    script = """
import os
import sys
from nil import native as n

def wait_before_publish(staged, destination):
    print('staged', flush=True)
    os._exit(17)

setattr(os, 'rename' if os.name == 'nt' else 'link', wait_before_publish)
n.save_tensor(n.Tensor([1., 2.]), sys.argv[1])
"""
    stopped = subprocess.run([sys.executable, '-c', script, str(path)], capture_output=True, timeout=15)
    assert stopped.returncode == 17, stopped.stderr
    assert stopped.stdout == b'staged' + os.linesep.encode()
    assert not path.exists()
    staged, = tmp_path.iterdir()
    assert staged.name.startswith('.nil-native-')
    assert n.load_tensor(staged / 'artifact').data == ((1., 2.),)
    assert n.load_tensor(n.save_tensor(n.Tensor([9.]), path)).data == ((9.,),)
