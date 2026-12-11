#!/usr/bin/env python3
"""Passive release and validation dashboard from workflow and benchmark metadata."""
import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def build_dashboard(root: Path = ROOT) -> dict[str, Any]:
    inventory_path = root / "nil-sdk" / "nil" / "_workflows.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    workflows = inventory["workflows"]
    by_validation: dict[str, list[str]] = {"validated": [], "experimental": [], "target_blocked": []}
    by_implementation: dict[str, int] = {}
    for row in workflows:
        by_validation.setdefault(row["validation"], []).append(row["id"])
        impl = row["implementation"]
        by_implementation[impl] = by_implementation.get(impl, 0) + 1

    areas = []
    for area in inventory["areas"]:
        ids = [row["id"] for row in workflows if area["id"] in row["area_ids"]]
        areas.append({
            "id": area["id"],
            "title": area["title"],
            "status": "partial" if ids else "not_audited",
            "workflow_count": len(ids),
            "workflow_ids": ids,
        })

    benchmarks = []
    bench_dir = root / "docs" / "benchmarks"
    if bench_dir.is_dir():
        for report in sorted(bench_dir.glob("*.json")):
            try:
                payload = json.loads(report.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                benchmarks.append({"file": report.name, "status": "unreadable"})
                continue
            benchmarks.append({
                "file": report.name,
                "schema_version": payload.get("schema_version"),
                "python": payload.get("python"),
                "platform": payload.get("platform"),
                "cpu": payload.get("cpu"),
            })

    return {
        "schema_version": 1,
        "sdk_version": inventory["sdk_version"],
        "release_channel": inventory["release_channel"],
        "matrix_version": inventory["matrix_version"],
        "workflow_counts": {
            "total": len(workflows),
            "by_validation": {key: len(val) for key, val in by_validation.items()},
            "by_implementation": by_implementation,
        },
        "target_blocked_workflows": by_validation.get("target_blocked", []),
        "experimental_workflows": by_validation.get("experimental", []),
        "areas": areas,
        "profiles": sorted(inventory.get("profiles", {})),
        "benchmark_reports": benchmarks,
        "open_external_gates": [
            "actual_cuda_and_multi_gpu_targets",
            "physical_older_pc_acceptance",
            "public_multi_tenant_serving_target",
        ],
    }


def render_markdown(dashboard: dict[str, Any]) -> str:
    counts = dashboard["workflow_counts"]
    val = counts["by_validation"]
    lines = [
        "# NIL validation dashboard",
        "",
        f"SDK {dashboard['sdk_version']} ({dashboard['release_channel']}); "
        f"matrix {dashboard['matrix_version']}.",
        "",
        f"- Total inventory workflows: {counts['total']}",
        f"- Validation status: validated={val.get('validated', 0)}, "
        f"experimental={val.get('experimental', 0)}, "
        f"target_blocked={val.get('target_blocked', 0)}",
        f"- Target-blocked workflows: {', '.join(dashboard['target_blocked_workflows']) or 'none'}",
        f"- Recorded benchmark reports: {len(dashboard['benchmark_reports'])}",
        f"- Open external gates: {', '.join(dashboard['open_external_gates'])}",
        "",
        "Missing or target-blocked platforms remain explicitly unverified.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Render NIL passive validation dashboard")
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    dashboard = build_dashboard()
    rendered = json.dumps(dashboard, indent=2) + "\n" if args.as_json else render_markdown(dashboard)
    if args.output is not None:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
