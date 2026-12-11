"""Train a toy causal language model using only NIL's native CPU primitives."""

import argparse
import json

from nil import native as n


def exercise(*, steps=40, checkpoint=None, resume=None):
    vocab = 4
    tokens = [[(start + offset) % vocab for offset in range(3)] for start in range(vocab)]
    labels = [[(token + 1) % vocab for token in row] for row in tokens]
    if type(steps) is not int or not 1 <= steps <= 10000:
        raise ValueError('Choose 1–10000 training steps')
    if resume is None:
        model = n.CausalLM(vocab, 8, 2, max_length=8, tie_weights=True, seed=7)
        optimizer = n.Adam(model.parameters(), lr=.04)
    else:
        model, optimizer = n.load(resume)
        if not isinstance(model, n.CausalLM) or not isinstance(optimizer, n.Adam):
            raise ValueError('Resume from a native CausalLM checkpoint with Adam state')

    initial_loss = n.cross_entropy(model(tokens), labels).item()
    first_query_gradient = None
    for epoch in range(steps):
        optimizer.zero_grad()
        loss = n.cross_entropy(model(tokens), labels)
        loss.backward(retain_graph=False)
        if epoch == 0:
            first_query_gradient = max(abs(item) for row in model.block0.query.weight.grad for item in row)
        optimizer.step()
    if checkpoint is not None:
        n.save(model, checkpoint, optimizer=optimizer)
    logits = model(tokens)
    predictions = [[max(range(vocab), key=row.__getitem__) for row in sequence] for sequence in logits.data]
    return {"initial_loss": initial_loss, "final_loss": n.cross_entropy(logits, labels).item(),
            "accuracy": sum(a == b for row, target in zip(predictions, labels)
                            for a, b in zip(row, target)) / sum(map(len, labels)),
            "initial_query_gradient_max": first_query_gradient, "steps": optimizer.steps}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--checkpoint')
    parser.add_argument('--resume')
    args = parser.parse_args()
    print(json.dumps(exercise(steps=args.steps, checkpoint=args.checkpoint, resume=args.resume), indent=2))
