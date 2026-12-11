"""Train a small dependency-free NIL CNN on noisy synthetic stripe images."""

import argparse
import json
from pathlib import Path
from random import Random
from time import perf_counter_ns

from nil import native as n


def stripe_batch(count, seed):
    rng = Random(seed)
    images, labels = [], []
    for index in range(count):
        label, stripe = index % 2, rng.randrange(6)
        images.append([[[rng.uniform(-.15, .15) + ((row if label == 0 else column) == stripe)
                         for column in range(6)] for row in range(6)]])
        labels.append(label)
    return n.Tensor(images), labels


class StripeCNN(n.Module):
    def __init__(self):
        super().__init__()
        self.register_module('features', n.Conv2d(1, 6, 3, padding=1, seed=17))
        self.register_module('classifier', n.Conv2d(6, 2, 1, seed=19))

    def __call__(self, images, *, kernel=None):
        features = self.features(images, kernel=kernel).relu()
        return self.classifier(features, kernel=kernel).mean(axis=(2, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=30)
    parser.add_argument('--kernel', type=Path, help='Path to an explicitly built native CPU kernel')
    args = parser.parse_args()
    if not 1 <= args.steps <= 1000:
        parser.error('--steps must be between 1 and 1000')
    kernel = n.load_cpu_kernel(args.kernel) if args.kernel else None
    train, labels = stripe_batch(12, seed=51)
    test, expected = stripe_batch(24, seed=77)
    model = StripeCNN()
    optimizer = n.Adam(model.parameters(), lr=.08)
    initial = n.cross_entropy(model(train, kernel=kernel), labels).item()
    losses, samples = [], []
    for _ in range(args.steps):
        started = perf_counter_ns()
        optimizer.zero_grad()
        loss = n.cross_entropy(model(train, kernel=kernel), labels)
        loss.backward(retain_graph=False)
        optimizer.step()
        samples.append(perf_counter_ns() - started)
        losses.append(loss.item())
    final = n.cross_entropy(model(train, kernel=kernel), labels).item()
    test_logits = model(test, kernel=kernel).data
    predicted = [max(range(len(row)), key=row.__getitem__) for row in test_logits]
    print(json.dumps(dict(steps=optimizer.steps, parameters=sum(p.numel() for p in model.parameters()),
                          training_loss_before=initial, training_loss_after=final,
                          test_accuracy=sum(p == y for p, y in zip(predicted, expected)) / len(expected),
                          test_predictions=predicted, training_losses=losses, step_times_ns=samples), indent=2))


if __name__ == '__main__':
    main()
