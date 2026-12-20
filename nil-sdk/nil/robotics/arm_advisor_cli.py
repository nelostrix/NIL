"""Local JSON interface for Studio. No service, device or model execution rights."""
import argparse
import json
from pathlib import Path
import sys

from nil.robotics.arm_advisor import ArmAdvisor, NAME, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--pooled", action="store_true")
    train.add_argument("--degree", type=int, choices=(1, 2), default=2)
    predict = commands.add_parser("predict")
    predict.add_argument("--target", type=float, nargs=3, required=True)
    commands.add_parser("status")
    commands.add_parser("estimate")
    report = commands.add_parser("report")
    report.add_argument("--version", type=int, required=True)
    for name in ("activate", "rollback"):
        action = commands.add_parser(name)
        action.add_argument("--expected", type=int, required=True)
        action.add_argument("--reviewer", required=True)
        if name == "activate":
            action.add_argument("--version", type=int, required=True)
    args = parser.parse_args()
    advisor = ArmAdvisor(args.store)
    if args.command == "report":
        record = advisor.registry.resolve(NAME, args.version)
        run_id = record["metadata"]["run_id"]
        data = (advisor.root / "runs" / run_id / "dataset.json").read_bytes()
        model = json.loads(Path(record["path"]).read_bytes())
        if evaluate(data, model["degree"], directional=model["directional"]) != model:
            raise ValueError("Evaluation could not be reproduced")
        return {**model, "version": record["version"], "artifact_sha256": record["sha256"]}
    if args.command == "estimate":
        task = json.loads(sys.stdin.buffer.readline())
        if (task.get("schema") != "stacc.arm-observation.v1" or task.get("frame") != "world"
                or task.get("capability") != "estimate_pd_error"):
            raise ValueError("Unknown simulation task")
        result = advisor.predict(sys.stdin.buffer.read(), task["target_m"])
        return {**result, "schema": "nil.arm-estimate.v1", "frame": "world", "task_id": task["task_id"],
                "capability": task["capability"], "timeout_ms": task["timeout_ms"]}
    if args.command == "train":
        return advisor.train(sys.stdin.buffer.read(), args.degree, directional=not args.pooled)
    if args.command == "predict":
        return advisor.predict(sys.stdin.buffer.read(), args.target)
    if args.command == "status":
        return advisor.status()
    return advisor.review(args.command, args.reviewer, args.expected, getattr(args, "version", None))


if __name__ == "__main__":
    try:
        print(json.dumps(main(), allow_nan=False))
    except (KeyError, ValueError, OSError) as error:
        sys.exit(str(error))
