"""Assemble per-target release evidence into one versioned, non-inferred record.

Every declared OS/Python target must have a passed evidence file before the
combined record can pass. Missing targets are reported, never treated as green.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

SCHEMA_VERSION = 1

# Canonical release targets. Evidence files cannot shrink this list to make a
# partial matrix look complete.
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


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _key(item):
    if not isinstance(item, dict):
        return None
    return (item.get("os"), item.get("python"))


def _valid_version(value):
    return isinstance(value, str) and re.fullmatch(
        r"[0-9]+\.[0-9]+\.[0-9]+(?:(?:a|b|rc)[0-9]+|\.post[0-9]+|\.dev[0-9]+)?"
        r"(?:\+[a-z0-9]+(?:[.-][a-z0-9]+)*)?",
        value,
        flags=re.IGNORECASE,
    ) is not None


def _valid_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def build_index(directory, *, require_complete=True, declared_targets=None):
    """Validate evidence files and produce a deterministic release index."""
    directory = Path(directory)
    declared_targets = [dict(item) for item in (DECLARED_TARGETS if declared_targets is None else declared_targets)]
    declared_keys = {_key(item) for item in declared_targets}
    records, files, errors = {}, {}, []
    for path in sorted(directory.glob("release-evidence-*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            errors.append(f"{path.name}: unreadable evidence ({error})")
            continue
        if not isinstance(payload, dict):
            errors.append(f"{path.name}: evidence must be a JSON object")
            continue
        if type(payload.get("schema_version")) is not int or payload.get("schema_version") != SCHEMA_VERSION:
            errors.append(f"{path.name}: unsupported schema_version")
            continue
        verified = payload.get("verified_targets")
        if payload.get("status") != "passed":
            errors.append(f"{path.name}: status={payload.get('status')!r}")
        if not isinstance(verified, list) or not verified:
            errors.append(f"{path.name}: no verified target")
            continue
        version = payload.get("sdk_version")
        if not _valid_version(version):
            errors.append(f"{path.name}: invalid sdk_version")
            continue
        host = payload.get("host")
        wheel = payload.get("wheel")
        wheel_hash = wheel.get("sha256") if isinstance(wheel, dict) else None
        if not isinstance(host, dict) or not _valid_sha256(wheel_hash):
            errors.append(f"{path.name}: missing or invalid host/wheel identity")
            continue
        if payload.get("source_parity") is not True:
            errors.append(f"{path.name}: source_parity is not verified")
            continue
        file_keys = set()
        for target in verified:
            key = _key(target)
            if (key is None or set(target) != {"os", "python"}
                    or not all(isinstance(value, str) and value for value in key)
                    or key not in declared_keys
                    or key != (host.get("os"), host.get("python"))):
                errors.append(f"{path.name}: target is undeclared or does not match host")
                continue
            if key in records or key in file_keys:
                errors.append(f"{path.name}: duplicate target {key[0]}/py{key[1]}")
                continue
            file_keys.add(key)
            records[key] = {"target": dict(target), "status": payload.get("status"),
                            "sdk_version": version,
                            "source_parity": payload.get("source_parity", False),
                            "wheel_sha256": wheel_hash,
                            "evidence": path.name}
        files[path.name] = _sha256(path)

    declared_targets.sort(key=_key)
    missing = [target for target in declared_targets if _key(target) not in records]
    versions = {record["sdk_version"] for record in records.values()}
    if len(versions) > 1:
        errors.append(f"mixed sdk versions: {sorted(versions, key=str)}")
    if require_complete and missing:
        errors.append("missing targets: " + ", ".join(f"{item['os']}/py{item['python']}" for item in missing))
    if not records or errors:
        status = "failed"
    elif missing:
        status = "failed" if require_complete else "partial"
    else:
        status = "passed"
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "sdk_version": next(iter(versions)) if len(versions) == 1 else None,
        "declared_targets": declared_targets,
        "verified_targets": [records[key]["target"] for key in sorted(records)],
        "missing_targets": missing,
        "targets": [records[key] for key in sorted(records)],
        "hardware_verified": False,
        "evidence_files": files,
        "errors": errors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing release-evidence-*.json files")
    parser.add_argument("--output", type=Path, default=Path("release-evidence.json"))
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="Permit a partial matrix while still reporting missing targets")
    args = parser.parse_args()
    payload = build_index(args.directory, require_complete=not args.allow_incomplete)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"status": payload["status"], "output": str(args.output),
                      "verified": len(payload["verified_targets"]),
                      "missing": len(payload["missing_targets"])}, indent=2))
    if payload["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
