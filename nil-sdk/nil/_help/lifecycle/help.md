# lifecycle

Store local run metadata, metrics, events and versioned checkpoint artifacts.

## Usage

```python
import nil

run = nil.Run("./nil_runs", name="example")
run.status("running")
run.log({"loss": 0.25}, step=1)
run.status("completed")
print(run.path)
```

## Parameters

`Run` root/name/config; `run.log(...)` takes finite metrics and a step;
`run.capture_environment()` writes passive `environment.json`. `Registry`
exposes `register`, `resolve`, `load` and `prune(name, keep=5)`.
`compare_runs(paths)` compares configs and latest metrics across runs;
`reconcile_runs(root, jobs_root=...)` reconciles interrupted runs locally.

## Output

Local run files and explicit versioned artifact metadata.

## Requirements

Core SDK for records; native model checkpoint loading needs its backend.

## Limitations

Writes local files. SHA-256 detects corruption, not authenticity. It is not a remote model registry.
