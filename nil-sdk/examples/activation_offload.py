"""Compare eager, checkpointed and disk-backed activations in fresh CPU processes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter


def train(mode, output):
    import nil
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(7)
    inputs = torch.randn(128, 128)
    data = nil.data.tensors(inputs, inputs[:, :1] * 2)
    model = torch.nn.Sequential(
        torch.nn.Linear(128, 128), torch.nn.Sigmoid(),
        torch.nn.Linear(128, 128), torch.nn.Sigmoid(), torch.nn.Linear(128, 1),
    )
    trainer_model = model
    offload = None
    if mode == "checkpoint":
        trainer_model = nil.optimization.activation_checkpoint(model, segments=2)
    elif mode == "offload":
        scratch = output / "scratch"
        scratch.mkdir(parents=True)
        offload = nil.optimization.ActivationOffloadConfig(scratch, max_bytes=2 * 1024**2)
    started = perf_counter()
    result = nil.train(trainer_model, data, epochs=2, batch_size=32, seed=7,
                       device="cpu", output_dir=output, activation_offload=offload)
    training_seconds = perf_counter() - started
    digest = sha256()
    for tensor in model.state_dict().values():
        digest.update(tensor.detach().numpy().tobytes())
    events = (result.run.path / "events.jsonl").read_text().splitlines()
    transfers = [event["data"] for event in map(json.loads, events)
                 if event["type"] == "activation_offload"]
    peak_rss_bytes = None
    if sys.platform in ("linux", "darwin"):
        import resource

        peak_rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "linux":
            peak_rss_bytes *= 1024
    return {
        "history": result.history,
        "model_sha256": digest.hexdigest(),
        "training_seconds": training_seconds,
        "peak_process_rss_bytes": peak_rss_bytes,
        "written_bytes": sum(row["written_bytes"] for row in transfers),
        "read_bytes": sum(row["read_bytes"] for row in transfers),
        "peak_scratch_bytes": max((row["peak_scratch_bytes"] for row in transfers), default=0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", choices=("eager", "checkpoint", "offload"))
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(train(args.worker, args.output)))
        return
    output = args.output.resolve()
    output.mkdir(parents=True)
    modes = {}
    for mode in ("eager", "checkpoint", "offload"):
        run = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker", mode,
             "--output", str(output / mode)],
            text=True, capture_output=True, timeout=120,
        )
        if run.returncode:
            parser.exit(run.returncode, run.stderr)
        modes[mode] = json.loads(run.stdout)
    for mode, result in modes.items():
        if (result["model_sha256"], result["history"]) != (
            modes["eager"]["model_sha256"], modes["eager"]["history"]
        ):
            raise RuntimeError(f"{mode} training differs from eager training")
    if not modes["offload"]["read_bytes"]:
        raise RuntimeError("Offload example did not read any scratch data")
    report = {"scope": "Small synthetic CPU training workload", "modes": modes}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
