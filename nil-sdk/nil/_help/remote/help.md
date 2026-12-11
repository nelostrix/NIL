# remote

Dispatch independent experiments to a provisioned OpenSSH worker.

## Usage

```python
from uuid import uuid4
import nil

worker = nil.remote.SSHWorker(
    "worker.example", user="nil-worker", identity_file="/keys/worker",
    known_hosts_file="/keys/worker-known-hosts",
)
job = uuid4().hex
print(worker.probe())
print(worker.submit("sum", [1, 2, 3], job_id=job))
print(worker.result(job))
```

## Parameters

Set the host, SSH user, identity file and pinned host-key file. Submit a
configured operation name, a finite JSON payload and a 32-character
lowercase hexadecimal job ID. Retry a submission with the original ID and
payload to see the existing job record. Use `status`, `result` or `cancel`
from a later SSH session.

## Output

JSON job records. Completed results include a `value` field. `probe()`
reports runtime versions, advertised operations, CPU count, scratch free bytes
and configured admission limits.

## Requirements

POSIX hosts, OpenSSH public-key authentication and the `nil-worker`
subsystem. Configure an explicit operation allowlist and a private worker
directory. See [deployment setup](DEPLOYMENT.md#ssh-workers-for-independent-experiments).

## Limitations

Experimental independent CPU jobs with payloads and results up to 16 KiB
of encoded JSON. A detached supervisor owns the execution deadline, so a
disconnected client can retrieve the result later. SSH account keys grant
access to that account's worker records. Use dedicated accounts and
trusted operation code. Host enrollment, artifact staging, retained-job
archival and access revocation are operator-managed. TCP loopback exercises
the OpenSSH path. Physical multi-machine acceptance remains open.
