"""Compare three optimizer placements for one causal Transformer."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
from queue import Queue
import re
import shutil
from statistics import median
from tempfile import TemporaryFile
from time import perf_counter


MODES = ("gpu", "ram", "ssd")
BUDGET_METRICS = {
    "min_train_tokens_per_second", "max_seconds_to_target", "max_process_peak_rss_bytes",
    "max_gpu_peak_allocated_bytes", "max_cgroup_peak_bytes", "max_scratch_written_bytes",
}


def adam_update(weights, grad, first, second, scale, deviation):
    first.lerp_(grad, 0.1)
    second.mul_(0.999).addcmul_(grad, grad, value=0.001)
    weights.addcdiv_(first, second.sqrt().div_(deviation).add_(1e-8), value=-scale)


class HostAdam:
    """Update GPU parameters in bounded CPU tiles with FP32 moments in RAM or a file."""

    def __init__(self, torch, parameters, *, learning_rate, chunk_elements, scratch=None, pin_memory=False):
        self.parameters = list(parameters)
        self.count = sum(parameter.numel() for parameter in self.parameters)
        self.learning_rate = learning_rate
        self.scratch = scratch
        self.moments = torch.zeros((2, self.count), dtype=torch.float32, device="cpu") if scratch is None else None
        self.work = torch.empty((4, min(chunk_elements, self.count)), dtype=torch.float32,
                                device="cpu", pin_memory=pin_memory)
        self.steps = 0
        self.bytes_read = self.bytes_written = 0
        if scratch is not None:
            if hasattr(os, "posix_fallocate"):
                os.posix_fallocate(scratch.fileno(), 0, self.count * 8)
            else:
                scratch.truncate(self.count * 8)

    def transfer_moment(self, index, offset, tensor, *, read):
        buffer = memoryview(tensor.numpy()).cast("B")
        self.scratch.seek(4 * (index * self.count + offset))
        if read:
            size = self.scratch.readinto(buffer)
        else:
            size = self.scratch.write(buffer)
        if size != len(buffer):
            raise OSError("Short transfer in Adam scratch file")
        if read:
            self.bytes_read += size
        else:
            self.bytes_written += size

    def read_moments(self, offset, first, second):
        if self.moments is not None:
            return self.moments[:, offset:offset + first.numel()]
        if self.steps:
            self.transfer_moment(0, offset, first, read=True)
            self.transfer_moment(1, offset, second, read=True)
        else:
            first.zero_()
            second.zero_()
        return first, second

    def write_moments(self, offset, first, second):
        self.transfer_moment(0, offset, first, read=False)
        self.transfer_moment(1, offset, second, read=False)

    def step(self):
        step = self.steps + 1
        scale = self.learning_rate / (1 - 0.9**step)
        deviation = math.sqrt(1 - 0.999**step)
        offset = 0
        for parameter in self.parameters:
            flat = parameter.detach().view(-1)
            gradient = parameter.grad.view(-1)
            for start in range(0, flat.numel(), self.work.shape[1]):
                weights = flat[start:start + self.work.shape[1]]
                size = weights.numel()
                work, grad, first, second = self.work[:, :size]
                work.copy_(weights)
                grad.copy_(gradient[start:start + size])
                first, second = self.read_moments(offset, first, second)
                adam_update(work, grad, first, second, scale, deviation)
                if self.scratch is not None:
                    self.write_moments(offset, first, second)
                weights.copy_(work)
                offset += size
        self.steps = step


class PipelinedHostAdam(HostAdam):
    """Compute in a host shadow during backward and publish after the device barrier."""

    def __init__(self, torch, parameters, *, device, **kwargs):
        self.torch = torch
        self.device = device
        cuda = device.type == "cuda"
        super().__init__(torch, parameters, pin_memory=cuda, **kwargs)
        self.slots = (self.work, torch.empty_like(self.work, pin_memory=cuda))
        self.copy_stream = torch.cuda.Stream(device=device) if cuda else None
        self.shadow = torch.empty(self.count, dtype=torch.float32, device="cpu")
        self.weights = {}
        offset = 0
        for parameter in self.parameters:
            size = parameter.numel()
            weights = self.shadow[offset:offset + size]
            weights.copy_(parameter.detach().view(-1))
            self.weights[parameter] = (offset, weights)
            offset += size
        self.jobs = self.pending = None
        self.backward_complete = False
        self.pinned_staging_bytes = 2 * self.work.numel() * self.work.element_size() if cuda else 0
        self.weight_shadow_bytes = self.shadow.numel() * self.shadow.element_size()

    def __enter__(self):
        with ExitStack() as stack:
            if self.copy_stream is not None:
                stack.callback(self.copy_stream.synchronize)
            self.storage = (stack.enter_context(ThreadPoolExecutor(max_workers=1))
                            if self.scratch is not None else None)
            self.worker = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            for parameter in self.parameters:
                handle = parameter.register_post_accumulate_grad_hook(self.capture)
                stack.callback(handle.remove)
            self.resources = stack.pop_all()
        return self

    def __exit__(self, *exc):
        self.resources.__exit__(*exc)

    def capture(self, parameter):
        if self.jobs is None or parameter in self.seen:
            raise RuntimeError("Pipelined Adam requires one gradient per parameter per backward")
        self.seen.add(parameter)
        ready = None
        if self.copy_stream is not None:
            ready = self.torch.cuda.Event()
            ready.record(self.torch.cuda.current_stream(self.device))
        offset, weights = self.weights[parameter]
        self.jobs.put_nowait((parameter.grad.detach().view(-1), offset, weights, ready))

    def backward(self, loss):
        if self.pending is not None:
            raise RuntimeError("Previous pipelined Adam update was not committed")
        self.jobs = Queue(maxsize=len(self.parameters) + 1)
        self.seen = set()
        self.backward_complete = False
        self.pending = self.worker.submit(self.update_shadow, self.jobs)
        try:
            loss.backward()
            if len(self.seen) != len(self.parameters):
                raise RuntimeError("Pipelined Adam did not receive every parameter gradient")
            self.backward_complete = True
        finally:
            self.jobs.put_nowait(None)
            self.jobs = None

    def update_shadow(self, jobs):
        scale = self.learning_rate / (1 - 0.9**(self.steps + 1))
        deviation = math.sqrt(1 - 0.999**(self.steps + 1))
        writes = [None, None]
        size = self.work.shape[1]

        def update(tile):
            index, offset, weights, grad, moments, arrived = tile
            if arrived is not None:
                arrived.synchronize()
            first, second = moments.result() if self.storage is not None else moments
            adam_update(weights, grad, first, second, scale, deviation)
            if self.storage is not None:
                writes[index] = self.storage.submit(self.write_moments, offset, first, second)

        for gradient, offset, shadow, ready in iter(jobs.get, None):
            if ready is not None:
                self.copy_stream.wait_event(ready)
            pending = None
            for index, start in enumerate(range(0, gradient.numel(), size)):
                index %= len(self.slots)
                if writes[index] is not None:
                    writes[index].result()
                weights = shadow[start:start + size]
                length = weights.numel()
                _, grad, first, second = self.slots[index][:, :length]
                moment_args = (offset + start, first, second)
                moments = (self.storage.submit(self.read_moments, *moment_args) if self.storage is not None
                           else self.read_moments(*moment_args))
                source = gradient[start:start + length]
                arrived = None
                if ready is None:
                    grad.copy_(source)
                else:
                    with self.torch.cuda.stream(self.copy_stream):
                        grad.copy_(source, non_blocking=True)
                        arrived = self.copy_stream.record_event()
                if pending is not None:
                    update(pending)
                pending = (index, offset + start, weights, grad, moments, arrived)
            if pending is not None:
                update(pending)
        for write in writes:
            if write is not None:
                write.result()

    def step(self):
        if not self.backward_complete or self.pending is None:
            raise RuntimeError("Pipelined Adam requires a complete backward before committing weights")
        self.backward_complete = False
        self.pending.result()
        if self.copy_stream is None:
            for parameter, (_, weights) in self.weights.items():
                parameter.detach().view(-1).copy_(weights)
        else:
            # Parameter reads on the compute stream must finish before any weight is overwritten.
            self.copy_stream.wait_stream(self.torch.cuda.current_stream(self.device))
            transfers = [None, None]
            size = self.work.shape[1]
            with self.torch.cuda.stream(self.copy_stream):
                for parameter, (_, weights) in self.weights.items():
                    flat = parameter.detach().view(-1)
                    for index, start in enumerate(range(0, flat.numel(), size)):
                        index %= len(self.slots)
                        if transfers[index] is not None:
                            transfers[index].synchronize()
                        values = weights[start:start + size]
                        staging = self.slots[index][0, :values.numel()]
                        staging.copy_(values)
                        flat[start:start + size].copy_(staging, non_blocking=True)
                        transfers[index] = self.copy_stream.record_event()
            self.copy_stream.synchronize()
        self.steps += 1
        self.pending = None


def make_model(torch, recipe, length):
    nn = torch.nn
    vocab, width = recipe["vocab_size"], recipe["width"]

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(vocab, width)
            self.position = nn.Embedding(length, width)
            layer = nn.TransformerEncoderLayer(
                width, recipe["heads"], 2 * width, dropout=0, batch_first=True, norm_first=True,
            )
            self.blocks = nn.TransformerEncoder(layer, recipe["layers"], enable_nested_tensor=False)
            self.output = nn.Linear(width, vocab)
            self.register_buffer("position_ids", torch.arange(length))
            self.register_buffer("causal", torch.ones(length, length, dtype=torch.bool).triu(1))

        def forward(self, tokens):
            width = tokens.shape[1]
            values = self.embedding(tokens) + self.position(self.position_ids[:width])
            return self.output(self.blocks(values, mask=self.causal[:width, :width], is_causal=True))

    return Decoder()


def validate_recipe(recipe):
    if not isinstance(recipe, dict) or recipe.get("schema_version") != 1:
        raise ValueError("Expected a schema-1 Transformer recipe")
    for key in ("vocab_size", "width", "heads", "layers", "batch_size", "max_steps", "evaluate_every"):
        if type(recipe[key]) is not int or recipe[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if type(recipe["seed"]) is not int or recipe["width"] % recipe["heads"]:
        raise ValueError("Expected an integer seed and width divisible by heads")
    for key in ("learning_rate", "target_validation_loss"):
        if type(recipe[key]) not in (float, int) or not math.isfinite(recipe[key]) or recipe[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if not isinstance(recipe.get("dataset"), dict):
        raise ValueError("Expected a dataset object with train and validation rows")
    for name in ("train", "validation"):
        rows = recipe["dataset"][name]
        if not isinstance(rows, list) or not rows or not isinstance(rows[0], list) or len(rows[0]) < 2:
            raise ValueError(f"{name} needs rectangular token rows with at least two tokens")
        if any(not isinstance(row, list) or len(row) != len(rows[0]) or any(
                type(token) is not int or not 0 <= token < recipe["vocab_size"] for token in row) for row in rows):
            raise ValueError(f"{name} contains malformed token rows")
    return recipe


def process_io():
    path = Path("/proc/self/io")
    if not path.is_file():
        return None
    values = dict(line.split(": ", 1) for line in path.read_text().splitlines())
    return {key: int(values[key]) for key in ("read_bytes", "write_bytes")}


def cgroup_snapshot(root=None):
    if root is None:
        if platform.system() != "Linux":
            return None
        try:
            entry = next(line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines()
                         if line.startswith("0::"))
        except (OSError, StopIteration):
            return None
        mount = Path("/sys/fs/cgroup")
        root = (mount / entry.lstrip("/")).resolve()
        if not root.is_relative_to(mount) or not (root / "cgroup.controllers").is_file():
            return None

    def read(name):
        try:
            return (root / name).read_text().strip()
        except OSError:
            return None

    result = {}
    for filename in ("memory.current", "memory.peak", "memory.max", "memory.swap.current", "memory.swap.max"):
        value = read(filename)
        result[filename] = int(value) if value is not None and value.isdecimal() else value
    for filename in ("memory.stat", "memory.events", "cpu.stat"):
        value = read(filename)
        result[filename] = ({key: int(number) for key, number in map(str.split, value.splitlines())}
                            if value is not None else None)
    value = read("io.stat")
    result["io.stat"] = ({device: {key: int(number) for key, number in
                                  (field.split("=") for field in fields)}
                          for device, *fields in map(str.split, value.splitlines())}
                         if value is not None else None)
    return result


def peak_rss_bytes():
    system = platform.system()
    if system not in ("Darwin", "Linux"):
        return None
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if system == "Darwin" else peak * 1024


def load_budgets(path, recipe_sha256):
    report = json.loads(path.read_text())
    if (not isinstance(report, dict) or report.get("schema_version") != 1
            or report.get("recipe_sha256") != recipe_sha256):
        raise ValueError("Benchmark budgets must pin the selected recipe SHA-256")
    limits = report.get("limits")
    if (not isinstance(limits, dict) or not limits or set(limits) - BUDGET_METRICS
            or any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                   for value in limits.values())):
        raise ValueError("Benchmark budgets require known metrics and finite positive limits")
    return limits


def validate_sample(sample, recipe, limits):
    """Check a completed decoder trial, then report any requested budget violations."""
    def positive(value):
        return type(value) in (int, float) and math.isfinite(value) and value > 0

    history, steps = sample["validation"], sample["steps"]
    if not 0 < len(steps) <= recipe["max_steps"]:
        raise ValueError("Missing or excessive measured training steps")
    expected_steps = sorted(set(range(0, len(steps) + 1, recipe["evaluate_every"])) | {len(steps)})
    if ([row["step"] for row in history] != expected_steps
            or any(type(row["loss"]) not in (int, float) or not math.isfinite(row["loss"]) or row["loss"] < 0
                   or not positive(row["elapsed_seconds"]) for row in history)
            or any(a["elapsed_seconds"] >= b["elapsed_seconds"] for a, b in zip(history, history[1:]))):
        raise ValueError("Missing, nonfinite or out-of-order validation measurements")
    target = recipe["target_validation_loss"]
    reached = history[-1]["loss"] <= target
    if (any(row["loss"] <= target for row in history[:-1])
            or sample["status"] != ("target_reached" if reached else "target_missed")
            or sample["seconds_to_target"] != (history[-1]["elapsed_seconds"] if reached else None)
            or (not reached and len(steps) != recipe["max_steps"])):
        raise ValueError("Validation gate does not match the reported stopping step")
    moment_bytes = sample["scratch_file_bytes"]
    if type(sample["parameters"]) is not int or sample["parameters"] <= 0:
        raise ValueError("Missing decoder parameter count")
    expected_moments = sample["parameters"] * 8 if sample["mode"] == "ssd" else 0
    if type(moment_bytes) is not int or moment_bytes != expected_moments:
        raise ValueError("Scratch size does not match optimizer placement")
    for index, row in enumerate(steps):
        if (not positive(row["wall_seconds"])
                or any(type(row[key]) not in (int, float) or not math.isfinite(row[key]) or row[key] < 0
                       for key in ("forward_backward_seconds", "optimizer_seconds"))
                or type(row["scratch_bytes_read"]) is not int or row["scratch_bytes_read"] != (moment_bytes if index else 0)
                or type(row["scratch_bytes_written"]) is not int or row["scratch_bytes_written"] != moment_bytes):
            raise ValueError("Missing or invalid decoder stage timing or per-step scratch counters")
    if (sample["scratch_bytes_read"] != sum(row["scratch_bytes_read"] for row in steps)
            or sample["scratch_bytes_written"] != sum(row["scratch_bytes_written"] for row in steps)):
        raise ValueError("Scratch totals differ from per-step counters")
    expected_tokens = len(steps) * recipe["batch_size"] * (len(recipe["dataset"]["train"][0]) - 1)
    throughput = expected_tokens / sum(row["wall_seconds"] for row in steps)
    if sample["tokens_processed"] != expected_tokens or sample["train_tokens_per_second"] != throughput:
        raise ValueError("Training throughput does not match measured steps and tokens")
    group = sample["cgroup_v2"]["after"] or {}
    values = {
        "min_train_tokens_per_second": throughput,
        "max_seconds_to_target": sample["seconds_to_target"],
        "max_process_peak_rss_bytes": sample["process_peak_rss_bytes"],
        "max_gpu_peak_allocated_bytes": sample["gpu_peak_allocated_bytes"],
        "max_cgroup_peak_bytes": group.get("memory.peak"),
        "max_scratch_written_bytes": sample["scratch_bytes_written"],
    }
    violations = []
    for metric, limit in limits.items():
        actual = values[metric]
        if actual is None or (actual < limit if metric.startswith("min_") else actual > limit):
            violations.append({"metric": metric, "limit": limit, "actual": actual})
    return violations


def nvme_device(directory):
    if platform.system() != "Linux":
        return None
    device = directory.stat().st_dev
    path = Path(f"/sys/dev/block/{os.major(device)}:{os.minor(device)}")
    if path.exists():
        resolved = path.resolve()
        if any(re.fullmatch(r"nvme\d+n\d+", part) for part in resolved.parts):
            return resolved.name
    return None


def run_mode(torch, recipe, mode, *, device, scratch_dir, scratch_bytes, chunk_elements, replica, schedule="sync"):
    started = perf_counter()
    before_io = process_io()
    before_cgroup = cgroup_snapshot()
    torch.manual_seed(recipe["seed"])
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    vocab = recipe["vocab_size"]
    learn_rate = recipe["learning_rate"]
    batch_size = recipe["batch_size"]
    rows = recipe["dataset"]
    train = torch.tensor(rows["train"], dtype=torch.long)
    validation = torch.tensor(rows["validation"], dtype=torch.long)
    positions = torch.arange(batch_size)
    model = make_model(torch, recipe, max(train.shape[1], validation.shape[1]) - 1).to(device)
    parameters = list(model.parameters())
    parameter_count = sum(parameter.numel() for parameter in parameters)
    moment_bytes = parameter_count * 8
    if mode == "ssd" and moment_bytes > min(scratch_bytes, shutil.disk_usage(scratch_dir).free):
        raise ValueError(f"SSD mode needs {moment_bytes} bytes of optimizer scratch")

    def loss(batch):
        batch = batch.to(device)
        logits = model(batch[:, :-1])
        return torch.nn.functional.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1))

    io_handle = TemporaryFile(dir=scratch_dir, buffering=0) if mode == "ssd" else nullcontext()
    with io_handle as scratch, ExitStack() as stack:
        if mode in ("gpu", "resident"):
            optimizer = torch.optim.Adam(parameters, lr=learn_rate, fused=cuda)
        elif schedule == "pipeline":
            optimizer = stack.enter_context(PipelinedHostAdam(
                torch, parameters, device=device, learning_rate=learn_rate,
                chunk_elements=chunk_elements, scratch=scratch,
            ))
        else:
            optimizer = HostAdam(torch, parameters, learning_rate=learn_rate,
                                 chunk_elements=chunk_elements, scratch=scratch)

        def evaluate(step):
            model.eval()
            with torch.no_grad():
                value = sum(loss(batch).item() * len(batch) for batch in validation.split(batch_size)) / len(validation)
            model.train()
            if not math.isfinite(value):
                raise ValueError("Non-finite validation loss")
            if scratch is not None:
                os.fsync(scratch.fileno())
            return {"step": step, "loss": value, "elapsed_seconds": perf_counter() - started}

        history = [evaluate(0)]
        if history[0]["loss"] <= recipe["target_validation_loss"]:
            raise ValueError("Validation threshold already met before training")
        timings = []
        events = [torch.cuda.Event(enable_timing=True) for _ in range(3)] if cuda else None
        for step in range(1, recipe["max_steps"] + 1):
            start = perf_counter()
            read_before = getattr(optimizer, "bytes_read", 0)
            written_before = getattr(optimizer, "bytes_written", 0)
            if events is not None:
                events[0].record()
            model.zero_grad(set_to_none=True)
            batch = train[(positions + (step - 1) * batch_size) % len(train)]
            objective = loss(batch)
            if schedule == "pipeline":
                optimizer.backward(objective)
            else:
                objective.backward()
            if events is not None:
                events[1].record()
            midpoint = perf_counter()
            optimizer.step()
            if events is not None:
                events[2].record()
                events[2].synchronize()
                forward_backward = events[0].elapsed_time(events[1]) / 1000
                optimizer_time = events[1].elapsed_time(events[2]) / 1000
            else:
                forward_backward = midpoint - start
                optimizer_time = perf_counter() - midpoint
            timings.append({"forward_backward_seconds": forward_backward, "optimizer_seconds": optimizer_time,
                            "wall_seconds": perf_counter() - start,
                            "scratch_bytes_read": getattr(optimizer, "bytes_read", 0) - read_before,
                            "scratch_bytes_written": getattr(optimizer, "bytes_written", 0) - written_before})
            if step % recipe["evaluate_every"] == 0 or step == recipe["max_steps"]:
                history.append(evaluate(step))
                if history[-1]["loss"] <= recipe["target_validation_loss"]:
                    break

        reached = history[-1]["loss"] <= recipe["target_validation_loss"]
        after_io = process_io()
        tokens = step * batch_size * (train.shape[1] - 1)
        return {
            "mode": mode, "schedule": schedule, "replica": replica,
            "status": "target_reached" if reached else "target_missed",
            "parameters": parameter_count, "optimizer_moment_bytes": moment_bytes,
            "scratch_file_bytes": moment_bytes if mode == "ssd" else 0,
            "scratch_bytes_read": getattr(optimizer, "bytes_read", 0),
            "scratch_bytes_written": getattr(optimizer, "bytes_written", 0),
            "pinned_staging_bytes": getattr(optimizer, "pinned_staging_bytes", 0),
            "weight_shadow_bytes": getattr(optimizer, "weight_shadow_bytes", 0),
            "process_storage_io_bytes": (
                {key: after_io[key] - before_io[key] for key in before_io} if before_io is not None else None
            ),
            "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
            "process_peak_rss_bytes": peak_rss_bytes(),
            "cgroup_v2": {"before": before_cgroup, "after": cgroup_snapshot()},
            "seconds_to_target": history[-1]["elapsed_seconds"] if reached else None,
            "tokens_processed": tokens,
            "train_tokens_per_second": tokens / sum(row["wall_seconds"] for row in timings),
            "validation": history, "steps": timings,
        }


def pipeline_parity(runs):
    results = []
    for pipeline in runs:
        if pipeline["schedule"] != "pipeline":
            continue
        mode, replica = pipeline["mode"], pipeline["replica"]
        sync = next(row for row in runs if (row["mode"], row["replica"], row["schedule"]) == (mode, replica, "sync"))
        if sync["status"] != "target_reached" or pipeline["status"] != "target_reached":
            results.append({"mode": mode, "replica": replica, "matched": False,
                            "reason": "paired run did not pass the target and resource gates"})
            continue
        ref, observed = sync["validation"], pipeline["validation"]
        same_steps = [row["step"] for row in ref] == [row["step"] for row in observed]
        pairs = [(x["loss"], y["loss"]) for x, y in zip(ref, observed)]
        difference = max(abs(x - y) for x, y in pairs)
        results.append({"mode": mode, "replica": replica,
                        "matched": same_steps and all(math.isclose(x, y, rel_tol=1e-5, abs_tol=2e-6) for x, y in pairs),
                        "max_loss_abs_error": difference, "same_validation_steps": same_steps})
    return results


def run(torch, recipe, args, report):
    device = torch.device(args.reference or ("cpu" if args.cpu_smoke else "cuda"))
    if device.type == "cuda" and (torch.version.cuda is None or not torch.cuda.is_available()):
        report.update(status="target_blocked", error="CUDA-enabled PyTorch and a visible NVIDIA GPU required")
        return 2
    compare_storage = device.type == "cuda" and args.reference is None
    backing = nvme_device(args.scratch_dir) if compare_storage else None
    if compare_storage and backing is None:
        report.update(status="target_blocked", error="Scratch must be on a directly identifiable Linux NVMe volume")
        return 2
    report.update(
        dtype="float32", compute_device=str(device), reference=args.reference, backend="torch", torch=str(torch.__version__),
        cuda_runtime=torch.version.cuda, gpu=torch.cuda.get_device_name() if device.type == "cuda" else None,
        nvme_device=backing,
        target_validation_loss=recipe["target_validation_loss"], scratch_budget_bytes=args.scratch_bytes,
        chunk_elements=args.chunk_elements,
        repeats=args.repeats, resource_scope="Peak RSS is process lifetime; cgroup values are group-wide snapshots",
    )
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    cases = [("resident", "sync")] if args.reference else [(mode, "sync") for mode in MODES]
    if args.compare_pipeline:
        cases.extend((mode, "pipeline") for mode in ("ram", "ssd"))
    for replica in range(args.repeats):
        start = replica % len(cases)
        for mode, schedule in cases[start:] + cases[:start]:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            try:
                result = run_mode(torch, recipe, mode, device=device, scratch_dir=args.scratch_dir,
                                  scratch_bytes=args.scratch_bytes, chunk_elements=args.chunk_elements,
                                  replica=replica, schedule=schedule)
                violations = validate_sample(result, recipe, report.get("budgets", {}))
                result["budget_violations"] = violations
                if violations:
                    result["status"] = "budget_failed"
            except torch.OutOfMemoryError as error:
                result = {"mode": mode, "replica": replica, "status": "out_of_memory", "error": str(error)}
            except (OSError, RuntimeError, ValueError) as error:
                result = {"mode": mode, "replica": replica, "status": "failed", "error": str(error)}
            report["runs"].append({"schedule": schedule, **result})
    passed = all(row["status"] == "target_reached" for row in report["runs"])
    parity = pipeline_parity(report["runs"])
    if parity:
        report["pipeline_parity"] = parity
    if passed:
        passed = all(row["matched"] for row in parity)
        report["status"] = "passed" if passed else "parity_failed"
    elif any(row["status"] not in ("target_missed", "target_reached") for row in report["runs"]):
        report["status"] = "failed"
    else:
        report["status"] = "target_missed"
    if passed and not args.cpu_smoke:
        medians = {}
        for mode, schedule in cases:
            label = mode if schedule == "sync" else f"{mode}_pipeline"
            medians[label] = median(row["seconds_to_target"] for row in report["runs"]
                                    if (row["mode"], row["schedule"]) == (mode, schedule))
        report["median_seconds_to_target"] = medians
        if "gpu" in medians:
            report["speedup_vs_gpu"] = {mode: medians["gpu"] / time for mode, time in medians.items()}
        if parity:
            report["pipeline_speedup_vs_sync"] = {
                mode: medians[mode] / medians[f"{mode}_pipeline"] for mode in ("ram", "ssd")
            }
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budgets", type=Path, help="Recipe-pinned time, throughput, and resource limits")
    parser.add_argument("--scratch-dir", type=Path)
    parser.add_argument("--scratch-bytes", type=int)
    parser.add_argument("--chunk-elements", type=int, default=65536)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--cpu-smoke", action="store_true", help="Exercise placements on CPU with no speed comparison")
    target.add_argument("--reference", choices=("cpu", "cuda"), help="Train with the model and Adam resident on this device")
    parser.add_argument("--compare-pipeline", action="store_true", help="Compare the pipelined RAM and SSD paths with synchronous controls")
    args = parser.parse_args()
    if min(args.chunk_elements, args.threads, args.repeats) <= 0:
        parser.error("Budgets, threads and repeats must be positive")
    if args.reference and args.compare_pipeline:
        parser.error("--compare-pipeline is only available for the placement benchmark")
    if not args.reference and (args.scratch_dir is None or not args.scratch_dir.is_dir()
                               or args.scratch_bytes is None or args.scratch_bytes <= 0):
        parser.error("The placement benchmark requires an existing --scratch-dir and positive --scratch-bytes")
    report = {"schema_version": 2, "cpu_smoke": args.cpu_smoke, "reference": args.reference, "platform": platform.platform(),
              "threads": args.threads, "runs": []}
    try:
        raw = args.recipe.read_bytes()
        report["recipe_sha256"] = sha256(raw).hexdigest()
        recipe = validate_recipe(json.loads(raw))
        if args.budgets:
            report["budgets"] = load_budgets(args.budgets, report["recipe_sha256"])
        import torch

        code = run(torch, recipe, args, report)
    except (ImportError, KeyError, OSError, RuntimeError, ValueError) as error:
        report.update(status="failed", error=str(error))
        code = 1
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "report": str(args.output), "error": report.get("error")}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
