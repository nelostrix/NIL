import json
from contextlib import suppress
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys

import pytest

from nil import distributed

torch = pytest.importorskip("torch")

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/distributed_launch.py"


def launch(output, epochs, *, resumes=(None, None), worker=EXAMPLE):
    output.mkdir()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    processes = []
    try:
        for rank in range(2):
            command = [
                sys.executable, "-m", "torch.distributed.run",
                "--nnodes=2", "--nproc-per-node=1", "--max-restarts=0",
                "--master-addr=127.0.0.1", f"--master-port={port}", f"--node-rank={rank}",
                str(worker), "--epochs", str(epochs[rank]), "--output", str(output / f"node-{rank}"),
            ]
            if resumes[rank] is not None:
                command += ["--resume", str(resumes[rank])]
            with (output / f"torchrun-{rank}.log").open("wb") as log:
                processes.append(subprocess.Popen(
                    command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                    env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
                ))
        codes = [process.wait(timeout=60) for process in processes]
    finally:
        for process in processes:
            if process.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
    logs = [(output / f"torchrun-{rank}.log").read_text() for rank in range(2)]
    return codes, logs


@pytest.mark.skipif(sys.platform not in ("linux", "darwin"), reason="POSIX torchrun network acceptance")
def test_independent_launchers_train_and_resume_from_local_checkpoint_copies(tmp_path):
    partial = tmp_path / "partial"
    codes, logs = launch(partial, (1, 1))
    assert codes == [0, 0], logs
    rank_zero = partial / "node-0/latest.pt"
    rank_one = partial / "node-1/replica.pt"
    assert rank_zero.is_file()
    assert not (rank_one.parent / "latest.pt").exists()
    shutil.copyfile(rank_zero, rank_one)
    shutil.copyfile(str(rank_zero) + ".json", str(rank_one) + ".json")

    resumed = tmp_path / "resumed"
    codes, logs = launch(resumed, (3, 3), resumes=(rank_zero, rank_one))
    assert codes == [0, 0], logs
    for rank in range(2):
        row = json.loads((resumed / f"node-{rank}/rank-{rank}.json").read_text())
        assert len(row["history"]) == 3
        assert bool(row["checkpoint"]) == (rank == 0)
    first = json.loads((resumed / "node-0/rank-0.json").read_text())
    second = json.loads((resumed / "node-1/rank-1.json").read_text())
    assert first["history"] == second["history"]
    assert first["model"] == second["model"]
    torch.manual_seed(7)
    x = torch.arange(22, dtype=torch.float32).reshape(11, 2) / 10
    local = distributed.train(torch.nn.Linear(2, 1), x, x.sum(dim=1, keepdim=True),
                              epochs=3, batch_size=4, seed=3, lr=.03, momentum=.8,
                              output_dir=tmp_path / "local")
    assert first["history"] == local.history
    assert first["model"] == {name: value.tolist() for name, value in local.model.state_dict().items()}


@pytest.mark.skipif(sys.platform not in ("linux", "darwin"), reason="POSIX torchrun network acceptance")
def test_independent_launchers_reject_mismatched_configuration_before_checkpoint(tmp_path):
    output = tmp_path / "mismatch"
    codes, logs = launch(output, (1, 2))
    assert all(codes), logs
    assert all("ranks disagree on: epochs" in log for log in logs)
    assert not list(output.glob("node-*/latest.pt"))


@pytest.mark.skipif(sys.platform not in ("linux", "darwin"), reason="POSIX torchrun network acceptance")
def test_rank_exit_preserves_committed_epoch(tmp_path):
    worker = tmp_path / "interrupted.py"
    worker.write_text(f"""
import os
import runpy
import nil

train = nil.distributed.train

def exit_on_second_epoch(model, metrics):
    if metrics['epoch'] == 2:
        os._exit(17)

def fault(*args, **kwargs):
    return train(*args, callback=exit_on_second_epoch, **kwargs)

nil.distributed.train = fault
runpy.run_path({str(EXAMPLE)!r}, run_name='__main__')
""")
    output = tmp_path / "interrupted"
    codes, logs = launch(output, (3, 3), worker=worker)
    assert all(codes), logs
    from nil.training import checkpoint

    saved = checkpoint.read(output / "node-0/latest.pt")
    assert saved["state"]["epoch"] == 1
    assert not (output / "node-1/latest.pt").exists()


def test_torchrun_requires_explicit_launch_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("RANK", raising=False)
    x = torch.ones(4, 2)
    with pytest.raises(ValueError, match="Launch each rank with torchrun"):
        distributed.train(torch.nn.Linear(2, 1), x, x[:, :1], launcher="torchrun",
                          output_dir=tmp_path / "output")
    assert not (tmp_path / "output").exists()
