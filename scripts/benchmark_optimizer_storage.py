"""Measure bounded optimizer-style I/O on an explicitly chosen scratch filesystem."""

import argparse
import json
import math
import os
from pathlib import Path
import platform
from random import Random
import re
import shutil
from statistics import median
from tempfile import TemporaryFile
from time import perf_counter_ns, sleep


MIB = 1024**2
PATTERNS = ("sequential-read", "sequential-write", "mixed-read-write")


def backing_device(directory):
    if platform.system() == "Linux":
        device = directory.stat().st_dev
        sysfs = Path(f"/sys/dev/block/{os.major(device)}:{os.minor(device)}")
        if sysfs.exists():
            parts = sysfs.resolve().parts
            return {"block_device": parts[-1], "direct_nvme": any(re.fullmatch(r"nvme\d+n\d+", part) for part in parts)}
    return {"block_device": None, "direct_nvme": None}


def process_storage_bytes():
    path = Path("/proc/self/io")
    if not path.is_file():
        return None
    counters = dict(line.split(": ", 1) for line in path.read_text().splitlines())
    return {key: int(counters[key]) for key in ("read_bytes", "write_bytes")}


def full_transfer(size, actual):
    if actual != size:
        raise OSError(f"Short scratch transfer: expected {size} bytes, received {actual}")


def timed_pass(file, pattern, payload, buffer, chunks):
    file.seek(0)
    size = len(payload)
    read = pattern in ("sequential-read", "mixed-read-write")
    write = pattern in ("sequential-write", "mixed-read-write")
    before = process_storage_bytes()
    latencies = []
    started = perf_counter_ns()
    for _ in range(chunks):
        operation_start = perf_counter_ns()
        if read:
            full_transfer(size, file.readinto(buffer))
        if write:
            if read:
                file.seek(-size, os.SEEK_CUR)
            full_transfer(size, file.write(payload))
        latencies.append(perf_counter_ns() - operation_start)
    before_sync = perf_counter_ns()
    if write:
        os.fsync(file.fileno())
    finished = perf_counter_ns()
    after = process_storage_bytes()
    ordered = sorted(latencies)
    duration = (finished - started) / 1e9
    bytes_per_direction = size * chunks
    return {
        "logical_read_bytes": bytes_per_direction if read else 0,
        "logical_write_bytes": bytes_per_direction if write else 0,
        "process_storage_io_bytes": {k: after[k] - before[k] for k in before} if before is not None else None,
        "wall_seconds": duration,
        "fsync_seconds": (finished - before_sync) / 1e9 if write else None,
        "aggregate_mib_per_second": (read + write) * bytes_per_direction / MIB / duration,
        "p50_chunk_ms": median(latencies) / 1e6,
        "p95_chunk_ms": ordered[math.ceil(len(ordered) * .95) - 1] / 1e6,
        "p99_chunk_ms": ordered[math.ceil(len(ordered) * .99) - 1] / 1e6,
    }


def request_cache_drop(file):
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return "uncontrolled"
    try:
        os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError:
        return "hint_failed"
    return "discard_hint_requested"


def benchmark(directory, size, chunk_sizes, repeats, cooldown, *, require_nvme=False):
    device = backing_device(directory)
    report = {
        "schema_version": 1, "status": "passed", "platform": platform.platform(),
        "storage": device, "file_bytes": size, "chunk_bytes": chunk_sizes, "repeats": repeats,
        "cooldown_s": cooldown, "queue_depth": 1, "passes": [],
        "scope": "Buffered single-file I/O; write rates include fsync, and cache hints do not prove a cold device",
    }
    if require_nvme and not device["direct_nvme"]:
        report.update(status="target_blocked", error="An identifiable direct Linux NVMe volume is required")
        return report
    if shutil.disk_usage(directory).free < 2 * size:
        raise ValueError("Scratch filesystem needs free space for the fixture and equal headroom")
    for chunk in chunk_sizes:
        chunks = size // chunk
        payload = Random(7).randbytes(chunk)
        buffer = bytearray(chunk)
        with TemporaryFile(dir=directory, buffering=0) as file:
            for _ in range(chunks):
                full_transfer(chunk, file.write(payload))
            os.fsync(file.fileno())
            for replica in range(repeats):
                for pattern in PATTERNS:
                    sleep(cooldown)
                    hint = request_cache_drop(file)
                    for phase, cache in (("first", hint), ("repeat", "immediate_repeat")):
                        row = timed_pass(file, pattern, payload, buffer, chunks)
                        report["passes"].append(dict(row, pattern=pattern, chunk_bytes=chunk, replica=replica,
                                                      phase=phase, cache=cache))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--file-mib", type=int, default=32)
    parser.add_argument("--chunk-kib", type=int, nargs="+", default=[64, 1024])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cooldown", type=float, default=1)
    parser.add_argument("--require-nvme", action="store_true")
    args = parser.parse_args()
    size = args.file_mib * MIB
    chunks = [chunk * 1024 for chunk in args.chunk_kib]
    if (not args.scratch_dir.is_dir() or not 1 <= args.file_mib <= 512 or not 1 <= args.repeats <= 10
            or not 0 <= args.cooldown <= 60 or not 1 <= len(chunks) <= 4 or len(set(chunks)) != len(chunks)
            or any(chunk < 4096 or chunk > size or size % chunk for chunk in chunks)):
        parser.error("Provide an existing scratch directory and bounded, distinct chunk sizes dividing the file size")
    try:
        report = benchmark(args.scratch_dir, size, chunks, args.repeats, args.cooldown, require_nvme=args.require_nvme)
    except (OSError, ValueError) as error:
        report = {"schema_version": 1, "status": "failed", "error": str(error)}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(args.output), "status": report["status"], "error": report.get("error")}))
    return {"passed": 0, "failed": 1, "target_blocked": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
