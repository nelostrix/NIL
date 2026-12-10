"""Train a native recurrent classifier to recover an early bit from noisy sequences."""

import argparse
import json
from pathlib import Path
from random import Random
from time import perf_counter_ns

from nil import native as n


def delayed_bits(count, steps, seed):
    rng = Random(seed)
    labels = [index % 2 for index in range(count)]
    sequences = []
    for label in labels:
        first = [rng.uniform(.65, 1.35) * (2 * label - 1), 1.]
        sequences.append([first, *[[rng.uniform(-1., 1.), 0.] for _ in range(steps - 1)]])
    return n.Tensor(sequences), labels


class DelayedBitClassifier(n.Module):
    def __init__(self, cell):
        super().__init__()
        self.register_module('recurrent', cell(2, 8, seed=17))
        self.register_module('classifier', n.Linear(8, 2, seed=19))

    def __call__(self, sequences, *, kernel=None):
        values, _ = self.recurrent.scan(sequences, kernel=kernel)
        return self.classifier(values[:, -1], kernel=kernel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cell', choices=('gru', 'lstm'), default='gru')
    parser.add_argument('--updates', type=int, default=40)
    parser.add_argument('--kernel', type=Path, help='Path to an explicitly built native CPU kernel')
    args = parser.parse_args()
    if not 1 <= args.updates <= 1000:
        parser.error('--updates must be between 1 and 1000')
    kernel = n.load_cpu_kernel(args.kernel) if args.kernel else None
    train, labels = delayed_bits(16, 6, seed=51)
    test, test_labels = delayed_bits(32, 6, seed=77)
    model = DelayedBitClassifier(n.GRUCell if args.cell == 'gru' else n.LSTMCell)
    optimizer = n.Adam(model.parameters(), lr=.04)
    times, losses = [], []
    for _ in range(args.updates):
        start = perf_counter_ns()
        optimizer.zero_grad()
        value = n.cross_entropy(model(train, kernel=kernel), labels)
        value.backward(retain_graph=False)
        optimizer.step()
        times.append(perf_counter_ns() - start)
        losses.append(value.item())
    final = n.cross_entropy(model(train, kernel=kernel), labels).item()
    predicted = [max(range(len(row)), key=row.__getitem__) for row in model(test, kernel=kernel).data]
    print(json.dumps(dict(cell=args.cell, updates=optimizer.steps, parameters=sum(p.numel() for p in model.parameters()),
                          initial_loss=losses[0], final_loss=final,
                          held_out_accuracy=sum(a == b for a, b in zip(predicted, test_labels)) / len(test_labels),
                          held_out_predictions=predicted, losses=losses, update_times_ns=times), indent=2))


if __name__ == '__main__':
    main()
