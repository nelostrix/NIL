"""Resume shuffled native decoder training from a published checkpoint."""

import argparse
import json

from nil import native as n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=12)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--resume')
    parser.add_argument('--variable-length', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.steps <= 10000:
        parser.error('--steps must be between 1 and 10000')
    lengths = (1, 4, 2, 3, 1) if args.variable_length else (3,) * 5
    tokens = [[(start + offset) % 6 for offset in range(length)] for start, length in enumerate(lengths)]
    targets = [[(token + 1) % 6 for token in row] for row in tokens]
    if args.resume:
        trainer = n.SequenceTrainer.load(args.resume, tokens, targets)
    else:
        model = n.CausalLM(6, 8, 4, kv_heads=2, max_length=4, tie_weights=True, seed=7)
        optimizer = n.Adam(model.parameters(), lr=.04)
        trainer = n.SequenceTrainer(model, optimizer, tokens, targets, batch_size=2, seed=13,
                                    decay_every=4, decay_factor=.8)
    losses = [trainer.step() for _ in range(args.steps)]
    trainer.save(args.checkpoint)
    print(json.dumps({'steps': trainer.steps, 'last_rate': trainer.optimizer.lr, 'losses': losses}))


if __name__ == '__main__':
    main()
