"""Compare two benchmark reports and fail on declared performance regressions.

The gate is intentionally report-based: the benchmark command, host profile and
raw JSON stay the evidence. CPU, older physical machines and GPUs are separate
targets; this script never upgrades a missing target to green.
"""

import argparse
import json
import math
import re
from pathlib import Path

SCHEMA_VERSION = 1

DEFAULT_IGNORE = (
    r"(^|\.)(schema_version|version|sdk_version|generated_at|timestamp|timestamp_utc|"
    r"started|started_utc|finished|finished_utc|created_at|commit|baseline_commit|"
    r"baseline_revision|revision|sha256|seed|python|platform|cpu|host|host_label|"
    r"samples|steps|epochs|batch_size|threads|logical_cpus|dtype|device)(\.|$|\[)"
)


def _flatten(value, prefix=""):
    if isinstance(value, dict):
        for key in sorted(value):
            yield from _flatten(value[key], f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _flatten(item, f"{prefix}[{index}]")
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        yield prefix, float(value)


def _matches(patterns, metric):
    return any(re.search(pattern, metric, flags=re.IGNORECASE) for pattern in patterns)


def compare_reports(baseline, current, *, tolerance=0.10, lower_is_better=(),
                    higher_is_better=(), ignore=(), require_all=False):
    """Return a machine-readable pass/fail record for two parsed reports."""
    if not isinstance(tolerance, (int, float)) or isinstance(tolerance, bool) or not 0 <= tolerance < 1:
        raise ValueError("tolerance must be between zero and one")
    ignore_patterns = (DEFAULT_IGNORE,) + tuple(ignore)
    base = dict(_flatten(baseline))
    head = dict(_flatten(current))
    failures, compared, missing, ignored = [], [], [], []
    for metric, before in sorted(base.items()):
        if _matches(ignore_patterns, metric):
            ignored.append(metric)
            continue
        if metric not in head:
            missing.append(metric)
            continue
        after = head[metric]
        compared.append(metric)
        if before == 0:
            change = 0.0 if after == 0 else float("inf")
        else:
            change = (after - before) / abs(before)
        direction = "both"
        if _matches(lower_is_better, metric):
            direction = "lower"
            regressed = after > before * (1 + tolerance)
        elif _matches(higher_is_better, metric):
            direction = "higher"
            regressed = after < before * (1 - tolerance)
        else:
            regressed = abs(change) > tolerance
        if regressed:
            failures.append({"metric": metric, "baseline": before, "current": after,
                             "change": change, "direction": direction})
    if require_all and missing:
        failures.append({"metric": "<missing>", "baseline": None, "current": None,
                         "change": None, "direction": "missing",
                         "missing": missing})
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "passed" if not failures else "failed",
        "tolerance": float(tolerance),
        "compared": len(compared),
        "compared_metrics": compared,
        "failures": failures,
        "missing": missing,
        "ignored": ignored,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--tolerance", type=float, default=0.10,
                        help="Allowed relative drift unless a direction is declared")
    parser.add_argument("--lower-is-better", action="append", default=[],
                        metavar="REGEX", help="Fail when this metric increases beyond tolerance")
    parser.add_argument("--higher-is-better", action="append", default=[],
                        metavar="REGEX", help="Fail when this metric decreases beyond tolerance")
    parser.add_argument("--ignore", action="append", default=[], metavar="REGEX")
    parser.add_argument("--require-all", action="store_true",
                        help="Fail when a baseline metric is absent from the current report")
    parser.add_argument("--output", type=Path, help="Write the comparison JSON here")
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    current = json.loads(args.current.read_text(encoding="utf-8"))
    payload = compare_reports(
        baseline, current, tolerance=args.tolerance,
        lower_is_better=args.lower_is_better, higher_is_better=args.higher_is_better,
        ignore=args.ignore, require_all=args.require_all,
    )
    payload["baseline"] = str(args.baseline)
    payload["current"] = str(args.current)
    text = json.dumps(payload, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)
    if payload["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
