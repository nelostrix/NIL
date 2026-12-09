"""Measure the first and steady-state training steps of a repeated dense model."""

import argparse
import json
import platform
import statistics
import time

from nil.runtime import device, require
from nil.training._compile import configure_compilation, validate_compilation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--backend", choices=("eager", "aot_eager", "inductor"), default="eager")
    parser.add_argument("--compile-threads", type=int)
    parser.add_argument("--regional", action="store_true")
    args = parser.parse_args()
    torch = require("torch", "torch")
    target = device(args.device)
    torch.manual_seed(7)
    torch.set_num_threads(1)
    model = torch.nn.Sequential(*[
        torch.nn.Sequential(torch.nn.Linear(128, 128), torch.nn.GELU())
        for _ in range(8)
    ]).to(target)
    x = torch.randn(32, 128, device=target)
    y = torch.randn_like(x)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    backend = None if args.backend == "eager" else args.backend
    regions = tuple(str(index) for index in range(len(model))) if args.regional else ()
    validate_compilation(backend, args.compile_threads, regions)

    def synchronize():
        if target.type == "cuda":
            torch.cuda.synchronize(target)
        elif target.type == "mps":
            torch.mps.synchronize()

    timings_ms = []
    synchronize()
    start = time.perf_counter()
    configure_compilation(model, backend, args.compile_threads, regions)
    setup_ms = 1000 * (time.perf_counter() - start)
    for _ in range(21):
        synchronize()
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(x), y)
        loss.backward()
        optimizer.step()
        synchronize()
        timings_ms.append(1000 * (time.perf_counter() - start))
    print(json.dumps({
        "platform": platform.platform(), "torch": torch.__version__, "device": str(target),
        "backend": args.backend, "regions": list(regions), "compile_threads": args.compile_threads,
        "setup_ms": setup_ms, "first_step_ms": timings_ms[0],
        "steady_step_median_ms": statistics.median(timings_ms[6:]),
        "final_loss": loss.item(),
    }, indent=2))


if __name__ == "__main__":
    main()
