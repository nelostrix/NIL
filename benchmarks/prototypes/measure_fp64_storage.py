"""Measure FP64 storage in isolation on macOS or Linux with CPython and C99."""
import argparse
from array import array
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import shlex
import statistics
import struct
import subprocess
import sys
import sysconfig
import tempfile
import timeit
import tracemalloc


def build_extension(directory):
    source = Path(__file__).with_name("fp64_buffer.c")
    target = directory / ("_fp64_buffer" + sysconfig.get_config_var("EXT_SUFFIX"))
    linker = shlex.split(sysconfig.get_config_var("LDSHARED"))
    subprocess.run([
        *linker, "-O3", "-std=c99", "-fPIC",
        "-I" + sysconfig.get_path("include"), str(source), "-o", str(target),
    ], check=True)
    spec = importlib.util.spec_from_file_location("_fp64_buffer", target)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def measure_storage(extension, count):
    codec = struct.Struct(f"@{count}d")
    payload = codec.pack(*(index * 0.125 for index in range(count)))
    expected = sum(codec.unpack(payload))
    candidates = {
        "tuple": (lambda: codec.unpack(payload), lambda storage: codec.pack(*storage), iter),
        "array": (lambda: array("d", payload), bytes, lambda storage: iter(memoryview(storage))),
        "extension": (lambda: extension.from_bytes(payload), bytes,
                      lambda storage: iter(memoryview(storage))),
    }
    results = {}
    for name, (allocate, export, iterate) in candidates.items():
        # The input is already allocated. Count bytes newly held by storage.
        tracemalloc.start()
        storage = allocate()
        retained_bytes, _ = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert export(storage) == payload
        assert sum(iterate(storage)) == expected
        if name != "tuple":
            # A derived read-only view retains its own exporter reference after
            # the parent view is released and the local owner goes away.
            owner = allocate()
            parent = memoryview(owner)
            view = parent[1::2].toreadonly()
            parent.release()
            del owner
            assert view.readonly and view.strides == (16,)
            assert list(view) == list(codec.unpack(payload)[1::2])
            view.release()
        repetitions = max(25, min(2000, 1000000 // count))
        timers = {
            "ingest_bytes_ns": allocate,
            "export_bytes_ns": lambda: export(storage),
            "python_sum_ns": lambda: sum(iterate(storage)),
        }
        results[name] = {
            "retained_traced_bytes": retained_bytes,
            **{
                metric: round(statistics.median(timeit.repeat(task, number=repetitions, repeat=7))
                              * 1e9 / repetitions)
                for metric, task in timers.items()
            },
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="nil-fp64-buffer-") as directory:
        extension = build_extension(Path(directory))
        for invalid in (b"", b"abcd", None):
            try:
                extension.from_bytes(invalid)
            except (TypeError, ValueError):
                pass
            else:
                raise AssertionError("Invalid buffer input accepted")
        report = {
            "schema_version": 1,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "files_sha256": {
                name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                for name in ("measure_fp64_storage.py", "fp64_buffer.c")
            },
            "sizes": {n: measure_storage(extension, n) for n in (256, 8192, 100000)},
        }
    result = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
