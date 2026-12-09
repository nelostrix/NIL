# graphs

## Usage

```python
import nil
model = nil.graphs.gcn(4, 16, 2, task='node')
# logits = model(features, edge_index)
# nil.train(model, dataset, task=custom_masked_loss, device='cpu')
```

## Parameters

Finite float32/64 node features, int64 endpoints, node/edge/feature budgets; GCN dimensions and node/graph task; disjoint graph batching.

## Output

Normalized message-passing tensors, node/graph logits, pooled graph features, dtype-preserving immutable JSON graph artifacts.

## Requirements

Explicit Torch extra. No PyG/DGL/NetworkX runtime dependency.

## Limitations

Homogeneous undirected unweighted graphs. Self loops are deduplicated. Caller owns train/test masks; transductive topology visibility is distinct from unseen-graph evaluation. Advanced sampling/heterogeneous/link-prediction workflows remain open.

Run the published example with `python examples/graph_workflows.py --output /tmp/nil-graphs` from the extracted SDK bundle.
