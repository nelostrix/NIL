"""Authenticated dispatch of approved jobs through an OpenSSH subsystem."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
from importlib import import_module, metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import selectors
import shutil
import subprocess
import sys
import tempfile
import time

from nil import __version__, execution
from nil.lifecycle import atomic_json

_VERSION = 1
_MAX_VALUE = 16 * 1024
_MAX_FRAME = 32 * 1024
_ID = re.compile(r"[0-9a-f]{32}")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}")
_TERMINAL = {"completed", "failed", "timed_out", "cancelled", "interrupted", "resource_limited"}


class RemoteError(RuntimeError):
    """The authenticated worker refused or could not complete a request."""


class RemoteTransportError(RemoteError):
    """The response could not be verified. A submission may have been accepted."""


def _json(value, limit=_MAX_FRAME):
    try:
        data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
    except (TypeError, ValueError, RecursionError) as error:
        raise ValueError("Expected finite JSON data") from error
    if len(data) > limit:
        raise ValueError("JSON exceeds the size limit")
    return data


def _job_id(value):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("job_id must contain 32 lowercase hexadecimal characters")
    return value


def _alias(value):
    if not isinstance(value, str) or not _NAME.fullmatch(value):
        raise ValueError("Expected a registered operation name")
    return value


def _quoted_path(path):
    value = str(Path(path).resolve())
    if any(character in value for character in ('\n', '\r', '\0', '%')):
        raise ValueError("Unsupported character in SSH path")
    return '"' + value.replace('\\', '\\\\').replace('"', '\\"') + '"'


class SSHWorker:
    """Client for a provisioned POSIX worker with a pinned OpenSSH host key."""

    def __init__(self, host, *, user, identity_file, known_hosts_file, port=22, timeout=10):
        if not isinstance(host, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]{0,252}", host):
            raise ValueError("host must be an IPv4 address or hostname")
        if not isinstance(user, str) or not _NAME.fullmatch(user):
            raise ValueError("Invalid SSH user")
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("Invalid SSH port")
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= 300:
            raise ValueError("SSH timeout must be between zero and 300 seconds")
        self._identity = Path(identity_file).resolve()
        self._known_hosts = Path(known_hosts_file).resolve()
        self.timeout = timeout
        self._args = (
            "-F", os.devnull, "-T", "-s", "-l", user, "-p", str(port),
            "-o", "IdentityFile=none", "-i", str(self._identity),
            "-o", f"UserKnownHostsFile={_quoted_path(self._known_hosts)}",
            "-o", f"GlobalKnownHostsFile={os.devnull}",
            "-o", "StrictHostKeyChecking=yes", "-o", "BatchMode=yes",
            "-o", "IdentitiesOnly=yes", "-o", "IdentityAgent=none",
            "-o", "PreferredAuthentications=publickey",
            "-o", "ClearAllForwardings=yes", "-o", "UpdateHostKeys=no",
            "-o", f"ConnectTimeout={math.ceil(timeout)}", "--", host, "nil-worker",
        )

    def probe(self):
        """Read the worker's SDK, runtime, capacity and configured operations."""
        started = time.monotonic()
        return dict(self._call("probe"), probe_wall_seconds=time.monotonic() - started)

    def submit(self, operation, payload, *, job_id):
        """Request an approved experiment using a caller-owned idempotency key."""
        _json(payload, _MAX_VALUE)
        return self._call("submit", job_id=_job_id(job_id), operation=_alias(operation), payload=payload)

    def status(self, job_id):
        return self._call("status", job_id=_job_id(job_id))

    def result(self, job_id):
        """Return a job record with its JSON value when completed."""
        return self._call("result", job_id=_job_id(job_id))

    def cancel(self, job_id):
        return self._call("cancel", job_id=_job_id(job_id))

    def _call(self, action, **fields):
        ssh = shutil.which("ssh")
        if ssh is None or os.name != "posix":
            raise RemoteTransportError("The SSH client requires a POSIX host and OpenSSH")
        if not self._identity.is_file() or not self._known_hosts.is_file():
            raise RemoteTransportError("The explicit SSH identity and known-hosts files must exist")
        frame = _json({"schema_version": _VERSION, "action": action, **fields})
        try:
            response = _exchange([ssh, *self._args], frame, self.timeout)
            reply = json.loads(response)
        except (OSError, TimeoutError, ValueError, RecursionError) as error:
            raise RemoteTransportError("No valid response from the SSH worker") from error
        if (not isinstance(reply, dict) or type(reply.get("schema_version")) is not int
                or reply["schema_version"] != _VERSION or type(reply.get("ok")) is not bool):
            raise RemoteTransportError("Invalid SSH worker protocol response")
        if not reply["ok"]:
            raise RemoteError(str(reply.get("error", "Worker rejected the request")))
        if not isinstance(reply.get("data"), dict):
            raise RemoteTransportError("Invalid SSH worker data")
        return reply["data"]


def _exchange(command, frame, timeout):
    deadline = time.monotonic() + timeout
    with tempfile.TemporaryFile() as request, selectors.DefaultSelector() as selector:
        request.write(frame + b"\n")
        request.seek(0)
        with subprocess.Popen(command, stdin=request, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
            output = bytearray()
            errors = bytearray()
            selector.register(process.stdout, selectors.EVENT_READ, output)
            selector.register(process.stderr, selectors.EVENT_READ, errors)
            try:
                while selector.get_map():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("SSH request deadline exceeded")
                    for key, _ in selector.select(remaining):
                        chunk = os.read(key.fd, 4096)
                        if not chunk:
                            selector.unregister(key.fileobj)
                            continue
                        key.data.extend(chunk)
                        if len(key.data) > _MAX_FRAME + 1:
                            raise RemoteTransportError("SSH worker output exceeded its limit")
                if process.wait(timeout=max(0, deadline - time.monotonic())):
                    raise RemoteTransportError("SSH authentication, connection or subsystem failed")
            except subprocess.TimeoutExpired as error:
                raise TimeoutError("SSH request deadline exceeded") from error
            finally:
                if process.poll() is None:
                    process.kill()
            return bytes(output)


def _invoke(target, payload):
    module, symbol = target.split(":")
    value = getattr(import_module(module), symbol)(payload)
    return _json(value, _MAX_VALUE).decode("ascii")


@contextmanager
def _admission(root):
    from fcntl import LOCK_EX, flock

    with (root / ".admission.lock").open("a") as stream:
        flock(stream, LOCK_EX)
        yield


class _Worker:
    def __init__(self, path):
        if os.name != "posix":
            raise ValueError("The SSH subsystem worker requires POSIX")
        with Path(path).open("rb") as stream:
            raw = stream.read(_MAX_FRAME + 1)
        if len(raw) > _MAX_FRAME:
            raise ValueError("Worker configuration exceeds its size limit")
        config = json.loads(raw)
        if not isinstance(config, dict) or set(config) - {"root", "operations", "limits", "max_active", "max_jobs", "packages"}:
            raise ValueError("Unknown worker configuration fields")
        self.root = Path(config["root"]).resolve(strict=True)
        if not self.root.is_dir() or self.root.stat().st_mode & 0o022:
            raise ValueError("Use an existing worker directory with exclusive write access")
        self.operations = config["operations"]
        if not isinstance(self.operations, dict) or not self.operations:
            raise ValueError("Configure at least one approved operation")
        for name, target in self.operations.items():
            _alias(name)
            if not isinstance(target, str) or not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", target):
                raise ValueError("An approved target must be an importable module:function")
        limits = config.get("limits", {})
        if not isinstance(limits, dict) or "payload_mb" in limits:
            raise ValueError("Use server-side execution limits without overriding payload_mb")
        self.limits = execution.Limits(**limits, payload_mb=1)
        self.max_active = config.get("max_active", 2)
        self.max_jobs = config.get("max_jobs", 128)
        if any(type(value) is not int for value in (self.max_active, self.max_jobs)) or not 1 <= self.max_active <= self.max_jobs <= 4096:
            raise ValueError("Require 1 <= max_active <= max_jobs <= 4096")
        self.packages = config.get("packages", [])
        if not isinstance(self.packages, list):
            raise ValueError("packages must be a list of required distribution names")
        for package in self.packages:
            _alias(package)

    def _versions(self):
        versions = {}
        for package in self.packages:
            try:
                versions[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                versions[package] = None
        return versions

    def respond(self, request):
        if (not isinstance(request, dict) or type(request.get("schema_version")) is not int
                or request["schema_version"] != _VERSION):
            raise ValueError("Unsupported worker protocol")
        action = request.get("action")
        fields = {"schema_version", "action"}
        if action == "probe" and set(request) == fields:
            return {"sdk": __version__, "python": platform.python_version(),
                    "platform": platform.platform(), "cpus": os.cpu_count(),
                    "scratch_free_bytes": shutil.disk_usage(self.root).free,
                    "operations": sorted(self.operations), "packages": self._versions(),
                    "max_active": self.max_active, "max_jobs": self.max_jobs}
        job_id = _job_id(request.get("job_id"))
        fields.add("job_id")
        path = self.root / ("request-" + job_id)
        if action == "submit" and set(request) == fields | {"operation", "payload"}:
            operation = _alias(request["operation"])
            payload = request["payload"]
            _json(payload, _MAX_VALUE)
            return self._submit(path, job_id, operation, payload)
        if action not in ("status", "result", "cancel") or set(request) != fields:
            raise ValueError("Unsupported worker action or fields")
        if action == "cancel":
            with _admission(self.root):
                return self._record(path, job_id, action)
        return self._record(path, job_id, action)

    def _submit(self, path, job_id, operation, payload):
        fingerprint = sha256(_json({"operation": operation, "payload": payload})).hexdigest()
        with _admission(self.root):
            receipt = path / "receipt.json"
            if path.exists():
                if receipt.is_file() and json.loads(receipt.read_bytes())["sha256"] != fingerprint:
                    raise ValueError("job_id is already bound to another request")
                return self._record(path, job_id, "status")
            if operation not in self.operations:
                raise ValueError("Operation is not approved on this worker")
            if any(version is None for version in self._versions().values()):
                raise ValueError("A required worker package is missing")
            requests = [entry for entry in self.root.glob("request-*") if _ID.fullmatch(entry.name[8:])]
            if len(requests) >= self.max_jobs:
                raise ValueError("Worker has reached its retained-job limit")
            if sum(self._record(entry, entry.name[8:], "status")["status"] in {"created", "running"}
                   for entry in requests) >= self.max_active:
                raise ValueError("Worker has reached its active-job limit")
            path.mkdir(mode=0o700)
            atomic_json(receipt, {"sha256": fingerprint})
            try:
                execution.submit("nil.remote:_invoke", self.operations[operation], payload,
                                 limits=self.limits, job_root=path)
            except Exception as error:
                raise RemoteError("Worker could not launch the approved operation") from error
            return self._record(path, job_id, "status")

    @staticmethod
    def _record(path, job_id, action):
        if not path.is_dir():
            return {"job_id": job_id, "status": "not_found"}
        response = {"job_id": job_id, "status": "indeterminate"}
        jobs = list(path.glob("job-*/job.json"))
        if len(jobs) != 1:
            return response
        record = json.loads(jobs[0].read_bytes())
        if action == "cancel" and record["status"] not in _TERMINAL:
            (jobs[0].parent / "cancel").touch()
            response["cancel_requested"] = True
        response["status"] = record["status"]
        if action == "result" and record["status"] == "completed":
            response["value"] = json.loads(execution.recover(jobs[0].parent, trusted=True, result=True))
        return response


def _serve(config):
    try:
        frame = sys.stdin.buffer.readline(_MAX_FRAME + 2)
        if len(frame) > _MAX_FRAME + int(frame.endswith(b"\n")):
            raise ValueError("Request exceeds its size limit")
        request = json.loads(frame)
        worker = _Worker(config)
        try:
            value = worker.respond(request)
            response = {"schema_version": _VERSION, "ok": True, "data": value}
        except ValueError as error:
            response = {"schema_version": _VERSION, "ok": False, "error": str(error)}
        sys.stdout.buffer.write(_json(response) + b"\n")
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, RecursionError):
        sys.stdout.buffer.write(_json({
            "schema_version": _VERSION, "ok": False, "error": "Invalid request or unavailable worker",
        }) + b"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    _serve(parser.parse_args().config)


if __name__ == "__main__":
    main()
