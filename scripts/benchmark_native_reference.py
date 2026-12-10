"""Matched FP64 CPU forward/backward comparison against a NumPy oracle."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import statistics
import sys
from time import perf_counter


def case(workload):
    shapes = ((96, 64), (64, 48)) if workload == "matmul" else ((48, 32), (32, 48), (48, 16))
    rng = random.Random(2026)
    return [([rng.uniform(-.125, .125) for _ in range(rows * columns)], (rows, columns))
            for rows, columns in shapes]


def loss_function(inputs, matmul, tanh, mean):
    value = matmul(inputs[0], inputs[1])
    if len(inputs) == 3:
        value = matmul(tanh(value), inputs[2])
    return mean(value ** 2)


def adapter(backend, data, kernel_path):
    if backend == "nil":
        import nil
        from nil import native

        kernel = native.load_cpu_kernel(kernel_path) if kernel_path else None
        values = [native.Tensor(items, shape=shape, requires_grad=True) for items, shape in data]

        def step():
            for value in values:
                value.zero_grad()
            loss = loss_function(values, lambda a, b: a.matmul(b, kernel=kernel),
                                 native.Tensor.tanh, native.Tensor.mean)
            loss.backward()
            return loss.item(), [value.grad for value in values]

        return step, nil.__version__, "CPython C" if kernel else "Python"
    if backend == "torch":
        import torch

        torch.set_num_threads(1)
        values = [torch.tensor(items, dtype=torch.float64, device="cpu").reshape(shape).requires_grad_()
                  for items, shape in data]

        def step():
            loss = loss_function(values, torch.matmul, torch.tanh, torch.mean)
            return loss.item(), torch.autograd.grad(loss, values)

        return step, str(torch.__version__), "eager"
    if backend == "tensorflow":
        import tensorflow as tf

        tf.config.set_soft_device_placement(False)
        tf.config.threading.set_inter_op_parallelism_threads(1)
        tf.config.threading.set_intra_op_parallelism_threads(1)
        with tf.device("/CPU:0"):
            values = [tf.reshape(tf.constant(items, dtype=tf.float64), shape) for items, shape in data]

        def step():
            with tf.device("/CPU:0"), tf.GradientTape() as tape:
                tape.watch(values)
                loss = loss_function(values, tf.matmul, tf.tanh, tf.reduce_mean)
            grads = tape.gradient(loss, values)
            return float(loss.numpy()), grads

        return step, tf.__version__, "eager"
    if backend == "jax":
        import jax
        import jax.numpy as jnp

        jax.config.update("jax_platforms", "cpu")
        jax.config.update("jax_enable_x64", True)
        values = [jnp.asarray(items, dtype=jnp.float64).reshape(shape) for items, shape in data]
        evaluate = jax.value_and_grad(
            lambda *args: loss_function(args, jnp.matmul, jnp.tanh, jnp.mean),
            argnums=tuple(range(len(values))),
        )

        def step():
            loss, grads = jax.block_until_ready(evaluate(*values))
            return float(loss), grads

        return step, jax.__version__, "value_and_grad without explicit jit"
    if backend == "mlx":
        import mlx.core as mx

        mx.set_default_device(mx.cpu)
        values = [mx.array(items, dtype=mx.float64).reshape(shape) for items, shape in data]
        evaluate = mx.value_and_grad(
            lambda *args: loss_function(args, mx.matmul, mx.tanh, mx.mean),
            argnums=list(range(len(values))),
        )

        def step():
            loss, grads = evaluate(*values)
            mx.eval(loss, *grads)
            return loss.item(), grads

        return step, version("mlx"), "lazy graph evaluated per step"
    raise ValueError(f"Unknown backend {backend!r}")


def compare(data, actual):
    import numpy as np

    a, b, *second = [np.asarray(items, dtype=np.float64).reshape(shape) for items, shape in data]
    product = a @ b
    if second:
        hidden = np.tanh(product)
        value = hidden @ second[0]
        upstream = 2 * value / value.size
        expected_gradients = [hidden.T @ upstream]
        gradient = (upstream @ second[0].T) * (1 - hidden ** 2)
    else:
        value = product
        gradient = 2 * value / value.size
        expected_gradients = []
    expected_gradients[:0] = [gradient @ b.T, a.T @ gradient]
    loss, gradients = actual
    expected_loss = float(np.mean(value ** 2))
    np.testing.assert_allclose(loss, expected_loss, rtol=1e-10, atol=1e-12)
    errors = []
    for gradient, expected in zip(gradients, expected_gradients, strict=True):
        result = np.asarray(gradient)
        if result.dtype != np.float64 or result.shape != expected.shape:
            raise ValueError("Backend did not produce the declared FP64 gradient shape")
        np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)
        errors.append(float(np.max(np.abs(result - expected))))
    return {"oracle": f"NumPy {np.__version__}", "loss_abs_error": abs(loss - expected_loss),
            "max_gradient_abs_error": max(errors)}


def elapsed(step):
    started = perf_counter()
    result = step()
    return perf_counter() - started, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("nil", "torch", "tensorflow", "jax", "mlx"), required=True)
    parser.add_argument("--workload", choices=("matmul", "mlp"), required=True)
    parser.add_argument("--kernel", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.kernel and args.backend != "nil":
        parser.error("--kernel is specific to NIL")
    data = case(args.workload)
    started = perf_counter()
    step, backend_version, execution = adapter(args.backend, data, args.kernel)
    setup_seconds = perf_counter() - started
    first_seconds, _ = elapsed(step)
    for _ in range(3):
        step()
    samples = []
    for _ in range(7):
        duration, result = elapsed(step)
        samples.append(duration)
    peak_rss = None
    if sys.platform in ("linux", "darwin"):
        import resource

        scale = 1 if sys.platform == "darwin" else 1024
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    backends_loaded = sorted({"torch", "tensorflow", "jax", "mlx", "numpy"} & sys.modules.keys())
    accuracy = compare(data, result)
    report = {
        "schema_version": 1, "backend": args.backend, "version": backend_version,
        "platform": platform.platform(), "python": platform.python_version(),
        "execution": execution, "dtype": "float64", "device": "cpu",
        "workload": args.workload, "shapes": [shape for _, shape in data],
        "setup_seconds": setup_seconds, "first_step_seconds": first_seconds,
        "steady_step_median_seconds": statistics.median(samples),
        "steady_samples_seconds": samples, "peak_process_rss_bytes_before_oracle": peak_rss,
        "numerical_modules_before_oracle": backends_loaded, "accuracy": accuracy,
        "requested_thread_environment": {key: os.environ.get(key) for key in
                                         ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in
                      ("backend", "execution", "workload", "steady_step_median_seconds", "accuracy")}))


if __name__ == "__main__":
    main()
