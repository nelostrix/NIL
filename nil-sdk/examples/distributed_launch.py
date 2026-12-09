"""Run a small supervised CPU DDP job in ranks started by torchrun."""

import argparse
import json
import os
from pathlib import Path


def main():
    import torch

    import nil

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.manual_seed(7)
    model = torch.nn.Linear(2, 1)
    x = torch.arange(22, dtype=torch.float32).reshape(11, 2) / 10
    result = nil.distributed.train(
        model, x, x.sum(dim=1, keepdim=True), launcher="torchrun", device="cpu",
        world_size=world_size, epochs=args.epochs, batch_size=4, seed=3, lr=.03,
        momentum=.8, timeout=30, output_dir=args.output, resume=args.resume,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {
        "rank": rank,
        "world_size": result.world_size,
        "history": result.history,
        "model": {name: tensor.tolist() for name, tensor in result.model.state_dict().items()},
        "checkpoint": str(result.checkpoint) if result.checkpoint is not None else None,
    }
    (args.output / f"rank-{rank}.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
