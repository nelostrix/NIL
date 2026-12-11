from concurrent.futures import ThreadPoolExecutor
import getpass
import json
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import time
from uuid import uuid4

import pytest

import nil
from nil.remote import RemoteError, RemoteTransportError, SSHWorker, _exchange


@pytest.fixture
def worker(tmp_path):
    if sys.platform not in ("darwin", "linux"):
        pytest.skip("POSIX OpenSSH subsystem acceptance")
    sshd = shutil.which("sshd") or "/usr/sbin/sshd"
    if not Path(sshd).is_file() or not shutil.which("ssh") or not shutil.which("ssh-keygen"):
        pytest.skip("OpenSSH client, ssh-keygen and sshd are required")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    keys = [tmp_path / name for name in ("host", "client", "unapproved")]
    for key in keys:
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)],
                       check=True, timeout=10)
    host, client, unapproved = keys
    known_hosts = tmp_path / "known hosts"
    known_hosts.write_text(f"[127.0.0.1]:{port} " + host.with_suffix(".pub").read_text())
    wrong_host = tmp_path / "wrong_host"
    wrong_host.write_text(f"[127.0.0.1]:{port} " + unapproved.with_suffix(".pub").read_text())

    root = tmp_path / "jobs"
    root.mkdir(mode=0o700)
    config = tmp_path / "worker.json"
    config.write_text(json.dumps({
        "root": str(root), "operations": {"sum": "builtins:sum", "hold": "time:sleep"},
        "limits": {"timeout": 2}, "max_active": 1, "max_jobs": 4,
    }))
    argv = shlex.join([sys.executable, "-m", "nil.remote", "--config", str(config)])
    source = shlex.quote(str(Path(nil.__file__).resolve().parent.parent))
    command = f"env PYTHONPATH={source} {argv}"
    authorized = tmp_path / "authorized_keys"
    authorized.write_text(f'restrict,command="{command}" ' + client.with_suffix(".pub").read_text())
    ssh_config = tmp_path / "sshd_config"
    ssh_config.write_text(
        f"Port {port}\nListenAddress 127.0.0.1\n"
        f'HostKey "{host}"\nPidFile "{tmp_path / "sshd.pid"}"\n'
        f'AuthorizedKeysFile "{authorized}"\n'
        "StrictModes no\nAuthenticationMethods publickey\n"
        "PasswordAuthentication no\nKbdInteractiveAuthentication no\n"
        "UsePAM no\nAllowTcpForwarding no\nPermitTTY no\n"
        f"Subsystem nil-worker {command}\n"
    )
    log_path = tmp_path / "sshd.log"
    with log_path.open("wb") as log:
        process = subprocess.Popen([sshd, "-D", "-e", "-f", str(ssh_config)],
                                   stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    pytest.fail(log_path.read_text())
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=.2):
                        break
                except OSError:
                    time.sleep(.05)
            else:
                pytest.fail("Loopback sshd did not start")
            options = {"user": getpass.getuser(), "port": port, "identity_file": client,
                       "known_hosts_file": known_hosts}
            yield SSHWorker("127.0.0.1", **options), options, root, unapproved, wrong_host
        finally:
            process.terminate()
            process.wait(timeout=5)


def await_status(worker, job_id, expected):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        record = worker.result(job_id)
        if record["status"] == expected:
            return record
        time.sleep(.05)
    pytest.fail(f"Expected {expected}, got {record}")


def test_authenticated_submit_is_idempotent_and_commits_json_result(worker):
    client, options, root, _, _ = worker
    probe = client.probe()
    assert probe["operations"] == ["hold", "sum"]
    assert probe["probe_wall_seconds"] > 0 and probe["scratch_free_bytes"] > 0
    job_id = uuid4().hex
    with ThreadPoolExecutor(max_workers=2) as calls:
        pending = [calls.submit(client.submit, "sum", [1, 2, 3], job_id=job_id) for _ in range(2)]
        assert all(future.result()["job_id"] == job_id for future in pending)
    recovered_session = SSHWorker("127.0.0.1", **options)
    assert await_status(recovered_session, job_id, "completed")["value"] == 6
    assert len(list(root.glob(f"request-{job_id}/job-*/job.json"))) == 1
    with pytest.raises(RemoteError, match="already bound"):
        client.submit("sum", [9], job_id=job_id)
    with pytest.raises(RemoteError, match="not approved"):
        client.submit("builtins.eval", "1", job_id=uuid4().hex)
    example = Path(__file__).resolve().parents[1] / "examples/remote_experiment.py"
    run = subprocess.run(
        [sys.executable, str(example), "127.0.0.1", "--user", options["user"],
         "--port", str(options["port"]), "--identity", str(options["identity_file"]),
         "--known-hosts", str(options["known_hosts_file"])],
        check=True, capture_output=True, text=True, timeout=20,
    )
    assert json.loads(run.stdout.split("\n", 1)[1])["value"] == 6


def test_host_identity_and_client_identity_are_required(worker):
    client, options, root, unapproved, wrong_host = worker
    for override in ({"known_hosts_file": wrong_host}, {"identity_file": unapproved}):
        rejected = SSHWorker("127.0.0.1", **(options | override))
        with pytest.raises(RemoteTransportError, match="authentication, connection or subsystem"):
            rejected.submit("sum", [1], job_id=uuid4().hex)
    missing = SSHWorker("127.0.0.1", **(options | {"identity_file": root.parent / "missing"}))
    with pytest.raises(RemoteTransportError, match="explicit SSH identity"):
        missing.probe()
    assert not list(root.glob("request-*"))
    assert client.probe()["sdk"] == nil.__version__
    (root.parent / "authorized_keys").write_text("")
    with pytest.raises(RemoteTransportError, match="authentication"):
        client.probe()


def test_admission_cancel_deadline_and_retained_job_limit(worker):
    client, _, _, _, _ = worker
    missing = uuid4().hex
    assert client.cancel(missing)["status"] == "not_found"
    first = uuid4().hex
    client.submit("hold", 10, job_id=first)
    with pytest.raises(RemoteError, match="active-job limit"):
        client.submit("sum", [1], job_id=uuid4().hex)
    assert client.cancel(first)["cancel_requested"]
    await_status(client, first, "cancelled")
    second = uuid4().hex
    client.submit("hold", 10, job_id=second)
    await_status(client, second, "timed_out")
    for _ in range(2):
        job_id = uuid4().hex
        client.submit("sum", [1], job_id=job_id)
        await_status(client, job_id, "completed")
    with pytest.raises(RemoteError, match="retained-job limit"):
        client.submit("sum", [1], job_id=uuid4().hex)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX pipe multiplexing")
def test_transport_bounds_data_before_loading_untrusted_json():
    command = [sys.executable, "-c", "import sys; sys.stdout.write('x' * 40000)"]
    with pytest.raises(RemoteTransportError, match="output exceeded"):
        _exchange(command, b"{}", timeout=5)
