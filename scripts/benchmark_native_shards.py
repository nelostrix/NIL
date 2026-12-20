"""Compare streamed native FP32 training and export against the pinned FP64 CPU path."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import statistics
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from nil import native as n
from nil.data.native_tokens import TokenShardDataset, write_token_shards


def labels(rows, vocabulary):
    return [[(token + 1) % vocabulary for token in row] for row in rows]


def evaluate(model, dataset, kernel, batch_size):
    weighted, count = 0., 0
    for batch in dataset.iter_batches(batch_size, seed=0, epoch=0):
        tokens, targets = [row[0] for row in batch], [row[1] for row in batch]
        loss = n.cross_entropy(model(tokens, kernel=kernel), targets).item()
        token_count = sum(map(len, targets))
        weighted += loss * token_count
        count += token_count
    return weighted / count


def train(recipe, root, dtype, kernel):
    data, config = recipe['dataset'], recipe['model']
    vocabulary = config['vocab_size']
    train_manifest = write_token_shards(
        root / f'train-{dtype}', zip(data['train_tokens'], labels(data['train_tokens'], vocabulary)),
        tokenizer_id='identity-integer-next-token-v1', split='train', vocab_size=vocabulary,
        max_sequence_length=config['max_length'])
    validation_manifest = write_token_shards(
        root / f'validation-{dtype}', zip(data['validation_tokens'], labels(data['validation_tokens'], vocabulary)),
        tokenizer_id='identity-integer-next-token-v1', split='validation', vocab_size=vocabulary,
        max_sequence_length=config['max_length'])
    training = TokenShardDataset(train_manifest, expected_split='train', vocab_size=vocabulary,
                                 max_sequence_length=config['max_length'], shuffle_buffer=8)
    validation = TokenShardDataset(validation_manifest, expected_split='validation', vocab_size=vocabulary,
                                   max_sequence_length=config['max_length'], shuffle_buffer=0)
    model = n.CausalLM(**config, dtype=dtype)
    options = dict(recipe['optimizer'])
    options.pop('name')
    solver = n.Adam(model.parameters(), **options)
    trainer_options = {**recipe['trainer'], 'bucket_by_length': False}
    trainer = n.SequenceTrainer(model, solver, training, None, kernel=kernel, **trainer_options)
    for _ in range(recipe['warmup_steps']):
        trainer.step()
    samples = []
    for _ in range(recipe['measured_steps']):
        start = perf_counter_ns()
        trainer.step()
        samples.append(perf_counter_ns() - start)
    loss = evaluate(model, validation, kernel, recipe['trainer']['batch_size'])
    export = root / f'{dtype}.json'
    n.save(model, export)
    restored, optimizer = n.load(export)
    restored_loss = evaluate(restored, validation, kernel, recipe['trainer']['batch_size'])
    if optimizer is not None or restored_loss != loss:
        raise RuntimeError('Export did not reproduce validation loss exactly')
    return {'dtype': dtype, 'parameters': sum(p.numel() for p in model.parameters()),
            'steps': trainer.steps, 'validation_loss': loss,
            'median_step_ns': statistics.median(samples), 'step_samples_ns': samples,
            'export_sha256': sha256(export.read_bytes()).hexdigest(),
            'reload_validation_loss_exact': True,
            'kernel_sha256': sha256(Path(kernel.__file__).read_bytes()).hexdigest() if kernel else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    recipe_bytes = args.recipe.read_bytes()
    recipe = json.loads(recipe_bytes)
    with TemporaryDirectory(prefix='nil-native-shards-') as temp:
        root = Path(temp)
        kernel = n.load_cpu_kernel(n.build_cpu_kernel(root / 'kernel'))
        fp64 = train(recipe, root, 'float64', kernel)
        fp32 = train(recipe, root, 'float32', kernel)
    tolerance = 1e-4
    report = {'schema_version': 1, 'recipe_sha256': sha256(recipe_bytes).hexdigest(),
              'host': platform.platform(), 'python': sys.version.split()[0],
              'execution_path': 'nil-native-causal-lm-fp32-compiled-cpu', 'silent_fallbacks': [],
              'training_overrides': {'bucket_by_length': False,
                                     'reason': 'bounded shard streaming uses deterministic shuffle-buffer order'},
              'reference': fp64, 'candidate': fp32,
              'recorded_fp64_reference_median_step_ns': 4_230_000,
              'validation_loss_abs_error': abs(fp32['validation_loss'] - fp64['validation_loss']),
              'validation_tolerance': tolerance,
              'quality_passed': abs(fp32['validation_loss'] - fp64['validation_loss']) <= tolerance,
              'speedup_vs_paired_fp64': fp64['median_step_ns'] / fp32['median_step_ns'],
              'speedup_vs_recorded_reference': 4_230_000 / fp32['median_step_ns']}
    report['speed_passed'] = report['speedup_vs_recorded_reference'] > 1.
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    if not report['quality_passed'] or not report['speed_passed']:
        raise SystemExit('CPU-11 acceptance gate failed; see report')


if __name__ == '__main__':
    main()
