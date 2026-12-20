"""Run the pinned native decoder recipe and report per-stage timings and resume."""

import argparse
from collections import defaultdict
from hashlib import sha256
from importlib.metadata import version
import json
from math import isclose
from pathlib import Path
import platform
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from unittest.mock import patch

from nil import native as n


def run(recipe, checkpoint_dir, kernel):
    dataset = recipe["dataset"]
    tokens = dataset["train_tokens"]
    validation = dataset["validation_tokens"]
    model = n.CausalLM(**recipe["model"])

    def targets(rows):
        return [[(token + 1) % recipe["model"]["vocab_size"] for token in row] for row in rows]

    def evaluate(model):
        return n.cross_entropy(model(validation, kernel=kernel), targets(validation)).item()

    options = recipe["optimizer"].copy()
    if options.pop("name") != "Adam":
        raise ValueError("The pinned sequence baseline requires Adam")
    solver = n.Adam(model.parameters(), **options)
    trainer = n.SequenceTrainer(model, solver, tokens, targets(tokens), kernel=kernel, **recipe["trainer"])
    initial = evaluate(model)
    samples = defaultdict(list)

    def timed(name, method):
        def measured(*args, **kwargs):
            start = perf_counter_ns()
            result = method(*args, **kwargs)
            samples[name].append(perf_counter_ns() - start)
            return result
        return measured

    for _ in range(recipe["warmup_steps"]):
        trainer.step()
    with (patch.object(trainer, "_batch_loss", timed("forward", trainer._batch_loss)),
          patch.object(n.Tensor, "backward", timed("backward", n.Tensor.backward)),
          patch.object(solver, "step", timed("optimizer", solver.step))):
        for _ in range(recipe["measured_steps"]):
            start = perf_counter_ns()
            trainer.step()
            samples["step"].append(perf_counter_ns() - start)
            if trainer.steps == recipe["resume_at_step"]:
                trainer.save(checkpoint_dir / "partial.json")

    resumed = n.SequenceTrainer.load(checkpoint_dir / "partial.json", tokens, targets(tokens), kernel=kernel)
    while resumed.steps < trainer.steps:
        resumed.step()
    a = trainer.save(checkpoint_dir / "full.json").read_bytes()
    b = resumed.save(checkpoint_dir / "resumed.json").read_bytes()
    final = evaluate(model)
    if a != b or not final < min(initial, recipe["maximum_validation_loss"]):
        raise RuntimeError("Native decoder failed the validation-loss or exact-resume gate")
    return model, {
        "parameters": sum(tensor.numel() for tensor in model.parameters()),
        "initial_validation_loss": initial,
        "final_validation_loss": final,
        "checkpoint_sha256": sha256(a).hexdigest(),
        "exact_resume": True,
        "median_ns": {name: median(values) for name, values in samples.items()},
        "samples_ns": dict(samples),
    }


def compare_fp32(recipe, reference, kernel):
    """Check the trained decoder's logits, loss and every parameter VJP."""
    tokens = recipe["dataset"]["validation_tokens"]
    labels = [[(token + 1) % recipe["model"]["vocab_size"] for token in row] for row in tokens]
    candidate = n.CausalLM(**recipe["model"], dtype="float32")
    candidate.load_parameter_state_dict(reference.parameter_state_dict())
    relative, absolute = 1e-4, 3e-6

    def compare(actual, expected):
        maximum = 0.0
        for left, right in zip(actual, expected, strict=True):
            error = abs(left - right)
            if not isclose(left, right, rel_tol=relative, abs_tol=absolute):
                raise RuntimeError(f"FP32 decoder parity failed for {left} versus {right}")
            maximum = max(maximum, error)
        return maximum

    cases = []
    for tiles in (None, recipe["trainer"]["attention_tile_rows"]):
        for model in (candidate, reference):
            for parameter in model.parameters():
                parameter.zero_grad()
        left = candidate(tokens, kernel=kernel, attention_tile_rows=tiles)
        right = reference(tokens, attention_tile_rows=tiles)
        if left.dtype != 'float32' or left.shape != right.shape:
            raise RuntimeError("FP32 decoder changed its output dtype or shape")
        logits_error = compare(left._flat, right._flat)
        loss_left, loss_right = n.cross_entropy(left, labels), n.cross_entropy(right, labels)
        loss_error = compare((loss_left.item(),), (loss_right.item(),))
        loss_left.backward(retain_graph=False)
        loss_right.backward(retain_graph=False)
        gradients = {}
        for (name, parameter), (reference_name, expected) in zip(
                candidate.named_parameters(), reference.named_parameters(), strict=True):
            if name != reference_name or parameter.dtype != 'float32':
                raise RuntimeError("FP32 decoder changed its parameter names or dtypes")
            gradients[name] = compare(parameter._grad, n.Tensor(expected.grad, shape=expected.shape)._flat)
        cases.append({
            "attention_tile_rows": tiles,
            "validation_loss": loss_left.item(),
            "max_loss_abs_error": loss_error,
            "max_logit_abs_error": logits_error,
            "max_gradient_abs_error": max(gradients.values()),
            "parameter_gradient_abs_errors": gradients,
        })
    return {"relative_tolerance": relative, "absolute_tolerance": absolute, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--kernel", type=Path)
    parser.add_argument("--fp32-parity", action="store_true", help="Compare trained FP64 weights in the FP32 decoder")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.fp32_parity and args.kernel is None:
        parser.error("--fp32-parity requires --kernel")
    recipe_bytes = args.recipe.read_bytes()
    recipe = json.loads(recipe_bytes)
    kernel = n.load_cpu_kernel(args.kernel) if args.kernel else None
    with TemporaryDirectory(prefix="nil-decoder-baseline-") as directory:
        reference, result = run(recipe, Path(directory), kernel)
    if args.fp32_parity:
        result["fp32_parity"] = compare_fp32(recipe, reference, kernel)
    report = {
        "schema_version": 1,
        "recipe_sha256": sha256(recipe_bytes).hexdigest(),
        "kernel": sha256(args.kernel.read_bytes()).hexdigest() if args.kernel else None,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "nil_sdk": version("nil-sdk"),
        **result,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
