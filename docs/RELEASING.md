# Release candidates, evidence and rollback

This document describes the reproducible release-candidate workflow. A green
local verifier run is evidence for one host. It is never evidence for an unrun
operating system, Python version, accelerator or public package index.

## Versioning

The SDK follows the policy in [SDK contracts](SDK_CONTRACTS.md): patch releases
for compatible fixes, minor releases for additive changes and major releases for
breaking removals. Artifact schemas are versioned separately. A writer change
that breaks the previous stable reader requires a checked migration and at least
one minor release of warning.

## Build the candidate

```sh
python -m build --wheel --no-isolation --outdir dist
```

The wheel is the candidate. The bundle builder additionally copies documentation,
workflow inventory, examples, tests and benchmark reports into a ZIP, but the ZIP
is a convenience artifact; installation acceptance applies to the wheel.

## Produce per-target evidence

```sh
python scripts/release_matrix.py ./dist/nil_sdk-0.2.1-py3-none-any.whl \
  --source nil-sdk/nil \
  --previous-wheel ./previous/nil_sdk-0.2.0-py3-none-any.whl \
  --output ./dist/release-evidence.json
```

`release_matrix.py` runs `scripts/verify_core_install.py`, which checks:

- source/wheel file parity and bundled-payload rejection;
- offline dependency resolution with only `nil-sdk` added;
- installed-wheel imports, offline help, CLI commands and missing-backend errors;
- optional upgrade from a previous accepted wheel and reading its native artifact;
- uninstall back to the original package inventory.

The evidence file records the exact host, wheel SHA-256, source-parity flag,
previous-wheel SHA-256 and the declared OS/Python matrix. Only the target that
actually ran is marked verified. `hardware_verified` remains `false`; GPU,
multi-GPU, physical older-PC and public-serving gates are separate.

The workflow `.github/workflows/sdk-release.yml` runs this on Linux, macOS and
Windows for Python 3.10–3.12 and uploads each evidence file.

## Gate the matrix

```sh
python scripts/assemble_release_evidence.py ./evidence --output release-evidence.json
```

Assembly reads `release-evidence-*.json` files and fails if any declared target
is missing, any evidence file failed, or the collected files report mixed SDK
versions. The canonical target list lives in the assembler, so an evidence file
cannot shrink the matrix. Pass `--allow-incomplete` only for a diagnostic
summary; the result is then `partial`, not `passed`.

## Publish

Publishing to a permanent package index is an explicit external action. Before
publication:

1. assemble a `passed` matrix;
2. attach `release-evidence.json` and the candidate wheel to the version;
3. retain the previous accepted wheel and its evidence;
4. confirm the version follows the compatibility policy.

Do not reuse a version after publishing different bytes. Do not treat a
workflow-branch artifact as a package-index release.

## Rollback and migration

- Keep the previous accepted wheel available. Reinstalling it is the rollback
  path when the new candidate fails on a declared target.
- Run the previous wheel with `--previous-wheel` before promotion. This exercises
  reading an artifact written by the older version.
- If a schema migration is required, ship a checked migration that preserves the
  original artifact when it cannot proceed. Never rewrite an unrecognized schema
  silently.
- Native JSON artifacts, classical joblib artifacts and trusted RL bundles retain
  their existing readers. Trusted-code artifacts still require an explicit trust
  decision; downgrade does not make untrusted artifacts safe.
- Record the rollback decision and evidence path in the engineering log.

## What this does not certify

- A dependency declaration is not a tested backend profile. See
  [backend compatibility](BACKEND_COMPATIBILITY.md).
- An install check is not a performance or memory claim. See
  [performance regression evidence](BENCHMARK_REGRESSION.md).
- CPU evidence is not CUDA/ROCm/Metal or multi-GPU acceptance.
- Modern-host low-resource runs are not physical older-PC acceptance.
- Single-tenant serving tests are not public or multi-tenant isolation.
