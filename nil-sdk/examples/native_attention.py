"""Train a toy causal language model using only NIL's native CPU primitives."""

import json
from random import Random

from nil import native as n


def exercise():
    vocab, width, heads = 4, 8, 2
    head_width = width // heads
    tokens = [[(start + offset) % vocab for offset in range(3)] for start in range(vocab)]
    labels = [[(token + 1) % vocab for token in row] for row in tokens]
    batch, length = len(tokens), len(tokens[0])
    flat_tokens = [token for row in tokens for token in row]
    rng = Random(7)
    embedding = n.Tensor([[rng.uniform(-.2, .2) for _ in range(width)] for _ in range(vocab)],
                         requires_grad=True)
    query, key, value = [n.Linear(width, width, seed=seed) for seed in (1, 2, 3)]
    output = n.Linear(width, vocab, seed=4)
    optimizer = n.Adam([embedding, *query.parameters(), *key.parameters(), *value.parameters(),
                        *output.parameters()], lr=.04)

    def forward():
        hidden = embedding.take(flat_tokens).reshape(batch, length, width)
        q, k, v = [project(hidden).reshape(batch, length, heads, head_width).permute(0, 2, 1, 3)
                   for project in (query, key, value)]
        attended = n.scaled_dot_product_attention(q, k, v, causal=True)
        return output(hidden + attended.permute(0, 2, 1, 3).reshape(batch, length, width))

    initial_loss = n.cross_entropy(forward(), labels).item()
    first_query_gradient = None
    for epoch in range(40):
        optimizer.zero_grad()
        loss = n.cross_entropy(forward(), labels)
        loss.backward()
        if epoch == 0:
            first_query_gradient = max(abs(item) for row in query.weight.grad for item in row)
        optimizer.step()
    logits = forward()
    predictions = [[max(range(vocab), key=row.__getitem__) for row in sequence] for sequence in logits.data]
    return {"initial_loss": initial_loss, "final_loss": n.cross_entropy(logits, labels).item(),
            "accuracy": sum(a == b for row, target in zip(predictions, labels)
                            for a, b in zip(row, target)) / (batch * length),
            "initial_query_gradient_max": first_query_gradient, "steps": optimizer.steps}


if __name__ == "__main__":
    print(json.dumps(exercise(), indent=2))
