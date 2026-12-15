"""Produce versioned release-candidate evidence for one declared host target.

The verifier exercises the real wheel: offline dependency resolution, installation,
CLI/help behavior, optional uninstall and optional previous-wheel upgrade. It only
records the target that actually ran. Unrun OS/Python targets stay explicitly
unverified instead of being inferred from source code or CI configuration.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_core_install


SCHEMA_VERSION = 1

# Keep this list aligned with .github/workflows/sdk-release.yml. A target is
# declared, not accepted, until its evidence file reports status="passed".
DECLARED_TARGETS = [
    {"os": "linux", "python": "3.10"},
    {"os": "linux", "python": "3.11"},
    {"os": "linux", "python": "3.12"},
    {"os": "macos", "python": "3.10"},
    {"os": "macos", "python": "3.11"},
    {"os": "macos", "python": "3.12"},
    {"os": "windows", "python": "3.10"},
    {"os": "windows", "python": "3.11"},
    {"os": "windows", "python": "3.12"},
]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def host_target():
    system = platform.system().lower()
    name = {"darwin": "macos"}.get(system, system)
    return {"os": name, "python": f"{sys.version_info.major}.{sys.version_info.minor}"}


def build_evidence(*, version, wheel, status, generated_at=None, previous_wheel=None,
                   source_parity=False, error=None):
    """Build the passive, versioned evidence record for the current host."""
    wheel = Path(wheel)
    current = host_target()
    verified = [current] if status == "passed" else []
    return {
        "schema_version": SCHEMA_VERSION,
        "sdk_version": version,
        "status": status,
        "generated_at": generated_at or datetime.now(timezone.utc).isoformat(),
        "host": {
            **current,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
        },
        "wheel": {"name": wheel.name, "sha256": sha256(wheel)},
        "previous_wheel": None if previous_wheel is None else {
            "name": Path(previous_wheel).name, "sha256": sha256(previous_wheel),
        },
        "source_parity": bool(source_parity),
        "dependency_resolution": True,
        "uninstall": True,
        "hardware_verified": False,
        "declared_targets": [dict(item) for item in DECLARED_TARGETS],
        "verified_targets": verified,
        "unverified_targets": [item for item in DECLARED_TARGETS if item not in verified],
        "error": error,
    }


def _write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--source", type=Path, help="Compare the packaged files to this nil source directory")
    parser.add_argument("--previous-wheel", type=Path, help="Exercise replacement of this accepted wheel")
    parser.add_argument("--output", type=Path, help="Evidence JSON path (defaults to the wheel directory)")
    args = parser.parse_args()

    wheel = args.wheel.resolve(strict=True)
    previous = args.previous_wheel.resolve(strict=True) if args.previous_wheel else None
    version = verify_core_install.check_wheel(wheel)
    target = host_target()
    output = args.output or wheel.parent / f"release-evidence-{version}-{target['os']}-py{target['python']}.json"
    try:
        verify_core_install.verify(wheel, source=args.source, previous_wheel=previous)
    except BaseException as error:
        evidence = build_evidence(
            version=version, wheel=wheel, status="failed", previous_wheel=previous,
            source_parity=args.source is not None,
            error=f"{type(error).__name__}: {error}",
        )
        _write(output, evidence)
        raise
    evidence = build_evidence(
        version=version, wheel=wheel, status="passed", previous_wheel=previous,
        source_parity=args.source is not None,
    )
    _write(output, evidence)
    print(json.dumps({"status": "passed", "evidence": str(output),
                      "sdk_version": version, "target": target}, indent=2))


if __name__ == "__main__":
    main()
