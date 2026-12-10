"""Compare FP64 delayed-bit training in native NIL and one-thread PyTorch."""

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


def torch_trial(example, cell_name):
    import torch
    from torch import nn
    from nil import native as n

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    fixture = runpy.run_path(str(example))
    native = fixture['DelayedBitClassifier'](n.GRUCell if cell_name == 'gru' else n.LSTMCell)
    train, labels = fixture['delayed_bits'](16, 6, seed=51)
    test, test_labels = fixture['delayed_bits'](32, 6, seed=77)
    recurrent = getattr(nn, cell_name.upper())(2, 8, batch_first=True, dtype=torch.float64)
    classifier = nn.Linear(8, 2, dtype=torch.float64)
    with torch.no_grad():
        for name, parameter in native.recurrent.named_parameters():
            getattr(recurrent, name + '_l0').copy_(torch.tensor(parameter.data, dtype=torch.float64))
        classifier.weight.copy_(torch.tensor(native.classifier.weight.data, dtype=torch.float64).T)
        classifier.bias.copy_(torch.tensor(native.classifier.bias.data[0], dtype=torch.float64))
    parameters = [*recurrent.parameters(), *classifier.parameters()]
    optimizer = torch.optim.Adam(parameters, lr=.04, foreach=False, fused=False)
    images = torch.tensor(train.data, dtype=torch.float64)
    targets = torch.tensor(labels)

    def logits(values):
        return classifier(recurrent(values)[0][:, -1])

    loss_fn = nn.CrossEntropyLoss()
    losses, times = [], []
    for _ in range(40):
        start = perf_counter_ns()
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(logits(images), targets)
        loss.backward()
        optimizer.step()
        times.append(perf_counter_ns() - start)
        losses.append(loss.item())
    with torch.no_grad():
        final = loss_fn(logits(images), targets).item()
        predicted = logits(torch.tensor(test.data, dtype=torch.float64)).argmax(1).tolist()
    return dict(cell=cell_name, updates=40, parameters=sum(p.numel() for p in parameters),
                initial_loss=losses[0], final_loss=final, held_out_predictions=predicted,
                held_out_accuracy=sum(a == b for a, b in zip(predicted, test_labels)) / len(test_labels),
                losses=losses, update_times_ns=times, torch_version=torch.__version__)


def main():
    root = Path(__file__).resolve().parents[1]
    example = root / 'nil-sdk/examples/native_recurrent.py'
    if not example.is_file():
        example = root / 'examples/native_recurrent.py'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kernel', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--torch-trial', choices=('gru', 'lstm'), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.torch_trial:
        print(json.dumps(torch_trial(example, args.torch_trial)))
        return
    if args.output is None or not 1 <= args.trials <= 20:
        parser.error('--output and 1–20 trials are required')
    source_checkout = (root / 'nil-sdk/nil/__init__.py').is_file()
    env = {**os.environ, 'PYTHONPATH': str(root / 'nil-sdk')} if source_checkout else os.environ
    native_command = [sys.executable] + (['-S'] if source_checkout else []) + [str(example)]
    runs = {}
    for cell in ('gru', 'lstm'):
        command = native_command + ['--cell', cell]
        commands = {'nil-python': command, 'torch-cpu': [sys.executable, __file__, '--torch-trial', cell]}
        if args.kernel:
            commands['nil-c-matmul'] = command + ['--kernel', str(args.kernel)]
        modes = list(commands)
        trials = {mode: [] for mode in modes}
        for index in range(args.trials):
            shift = index % len(modes)
            for mode in modes[shift:] + modes[:shift]:
                result = json.loads(subprocess.check_output(commands[mode], env=env, text=True))
                result['median_update_ns'] = median(result['update_times_ns'][5:])
                trials[mode].append(result)
        reference = trials['nil-python'][0]
        for mode, results in trials.items():
            for result in results:
                losses = result['losses'] + [result['final_loss']]
                expected = reference['losses'] + [reference['final_loss']]
                if (result['parameters'] != reference['parameters'] or result['updates'] != 40
                        or result['held_out_predictions'] != reference['held_out_predictions']
                        or not all(math.isclose(a, b, rel_tol=0, abs_tol=1e-9)
                                   for a, b in zip(losses, expected, strict=True))):
                    raise ValueError(f'{cell} {mode} diverged from the reference trajectory')
            print(cell, mode, round(median(run['median_update_ns'] for run in results) / 1e6, 3), 'ms')
        runs[cell] = trials
    files = [Path(__file__), example, *(root / 'nil-sdk/nil' / name for name in
             ('_native_recurrent.py', '_native_tensor.py', '_native_module.py', 'native.py', '_kernels/cpu.c'))]
    output = dict(schema_version=1, platform=platform.platform(), python=platform.python_version(),
                  device='cpu', dtype='float64', warmup_updates=5,
                  compiled_extension_sha256=sha256(args.kernel.read_bytes()).hexdigest() if args.kernel else None,
                  files_sha256={str(path.resolve().relative_to(root)): sha256(path.read_bytes()).hexdigest()
                                for path in files if path.is_file()}, runs=runs)
    args.output.write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
