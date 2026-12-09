"""Submit an approved JSON experiment to an enrolled OpenSSH worker."""

import argparse
import json
import time
from uuid import uuid4

from nil.remote import SSHWorker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("--user", required=True)
    parser.add_argument("--identity", required=True)
    parser.add_argument("--known-hosts", required=True)
    parser.add_argument("--port", type=int, default=22)
    parser.add_argument("--job-id", default=None)
    args = parser.parse_args()
    worker = SSHWorker(args.host, user=args.user, identity_file=args.identity,
                       known_hosts_file=args.known_hosts, port=args.port)
    job_id = args.job_id or uuid4().hex
    print(job_id, flush=True)
    worker.submit("sum", [1, 2, 3], job_id=job_id)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        record = worker.result(job_id)
        if record["status"] not in {"created", "running"}:
            print(json.dumps(record, indent=2))
            return 0 if record["status"] == "completed" else 1
        time.sleep(.2)
    parser.exit(1, "Client wait ended. The worker owns the job deadline.\n")


if __name__ == "__main__":
    raise SystemExit(main())
