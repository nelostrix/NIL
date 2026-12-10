"""Compare repeated FP64 training of the native stripe CNN with PyTorch CPU."""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import runpy
from statistics import median
import subprocess
import sys
from time import perf_counter_ns


def torch_trial(example):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    fixture = runpy.run_path(str(example))
    train, labels = fixture['stripe_batch'](12, seed=51)
    test, expected = fixture['stripe_batch'](24, seed=77)
    features = nn.Conv2d(1, 6, 3, padding=1, dtype=torch.float64)
    classifier = nn.Conv2d(6, 2, 1, dtype=torch.float64)
    initial = fixture['StripeCNN']()
    with torch.no_grad():
        for external, native in ((features, initial.features), (classifier, initial.classifier)):
            external.weight.copy_(torch.tensor(native.weight.data, dtype=torch.float64))
            external.bias.copy_(torch.tensor(native.bias.data, dtype=torch.float64))
    parameters = [*features.parameters(), *classifier.parameters()]
    optimizer = torch.optim.Adam(parameters, lr=.08, foreach=False, fused=False)
    images = torch.tensor(train.data, dtype=torch.float64)
    targets = torch.tensor(labels)

    def logits(values):
        return classifier(features(values).relu()).mean(dim=(2, 3))

    loss_fn = nn.CrossEntropyLoss()
    losses, samples = [], []
    for _ in range(30):
        start = perf_counter_ns()
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(logits(images), targets)
        loss.backward()
        optimizer.step()
        samples.append(perf_counter_ns() - start)
        losses.append(loss.item())
    with torch.no_grad():
        final = loss_fn(logits(images), targets).item()
        predicted = logits(torch.tensor(test.data, dtype=torch.float64)).argmax(1).tolist()
    return dict(steps=30, parameters=sum(p.numel() for p in parameters), training_loss_before=losses[0],
                training_loss_after=final, test_accuracy=sum(a == b for a, b in zip(predicted, expected)) / len(expected),
                test_predictions=predicted, training_losses=losses, step_times_ns=samples,
                torch_version=torch.__version__)


def main():
    root = Path(__file__).resolve().parents[1]
    example = root / 'nil-sdk/examples/native_cnn.py'
    if not example.is_file():
        example = root / 'examples/native_cnn.py'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kernel', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--trials', type=int, default=5)
    parser.add_argument('--torch-trial', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.torch_trial:
        print(json.dumps(torch_trial(example)))
        return
    if args.output is None or not 1 <= args.trials <= 20:
        parser.error('--output and 1–20 trials are required')
    source_checkout = (root / 'nil-sdk/nil/__init__.py').is_file()
    env = {**os.environ, 'PYTHONPATH': str(root / 'nil-sdk')} if source_checkout else os.environ
    native_invocation = [sys.executable]
    if source_checkout:
        native_invocation.append('-S')
    native_invocation.append(str(example))
    commands = {'nil-python': native_invocation, 'torch-cpu': [sys.executable, __file__, '--torch-trial']}
    if args.kernel:
        commands['nil-c-matmul'] = native_invocation + ['--kernel', str(args.kernel)]
    modes = list(commands)
    runs = {mode: [] for mode in modes}
    for index in range(args.trials):
        shift = index % len(modes)
        for mode in modes[shift:] + modes[:shift]:
            result = json.loads(subprocess.check_output(commands[mode], env=env, text=True))
            result['steady_step_median_ns'] = median(result['step_times_ns'][5:])
            runs[mode].append(result)
    expected = runs['nil-python'][0]
    for mode, results in runs.items():
        for result in results:
            if (result['parameters'] != expected['parameters'] or result['steps'] != 30
                    or result['test_predictions'] != expected['test_predictions']
                    or not math.isclose(result['training_loss_after'], expected['training_loss_after'],
                                        rel_tol=0, abs_tol=1e-10)
                    or not all(math.isclose(value, reference, rel_tol=0, abs_tol=1e-10)
                               for value, reference in zip(result['training_losses'], expected['training_losses'], strict=True))):
                raise ValueError(f'{mode} diverged from the reference training or prediction results')
    paths = [Path(__file__), example, *(root / 'nil-sdk/nil' / name for name in
             ('_native_convolution.py', '_native_tensor.py', 'native.py', '_kernels/cpu.c'))]
    output = dict(schema_version=1, platform=platform.platform(), processor=platform.processor(),
                  python=platform.python_version(), dtype='float64', warmup_steps=5,
                  compiled_extension_sha256=sha256(args.kernel.read_bytes()).hexdigest() if args.kernel else None,
                  files_sha256={str(path.resolve().relative_to(root)): sha256(path.read_bytes()).hexdigest()
                                for path in paths if path.is_file()}, runs=runs)
    args.output.write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    for mode, results in runs.items():
        print(mode, round(median(result['steady_step_median_ns'] for result in results) / 1e6, 3), 'ms')


if __name__ == '__main__':
    main()
