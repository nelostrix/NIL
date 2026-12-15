# NIL installation contract

Installing the base NIL wheel adds exactly one distribution: `nil-sdk`.
Both supported project roots explicitly declare `dependencies = []`.
NIL never runs an installer or downloads a missing backend when an API is called.
Importing NIL, listing models and reading bundled help require only Python's
standard library. They do not start services or load compute frameworks.

## Install the macOS app

On an Apple silicon Mac running macOS 14 or later, open the NIL SDK disk image,
drag **NIL SDK** to **Applications**, and launch it. The app opens a Terminal
session with its bundled Python, PyTorch, scikit-learn, Transformers and PEFT.
The bundle is locally signed. Public distribution requires Developer ID signing
and notarization.

In the NIL Terminal session:

```sh
nil models
nil demo
nil-python "$NIL_EXAMPLES/compiled_training.py"
nil-python "$NIL_EXAMPLES/compiled_training.py" --device mps --compile inductor
```

The example generates its own data and needs no model weights or internet
access. Inductor can require a compatible local compiler. To use the bundled
environment from another terminal, call
`/Applications/NIL SDK.app/Contents/Resources/bin/nil-python` directly.
Use the wheel and explicit extras for other platforms or CUDA.

Build this optional bundle on an Apple silicon Mac with Xcode Command Line Tools
and a build Python that has the `build` package:

```sh
NIL_BUILD_PYTHON=python3.12 bash scripts/build_macos_sdk.sh
```

The packager verifies the Python archive checksum, checks dependency
compatibility, verifies the NIL-only wheel separately, runs an offline training
example, and verifies the disk image. The app records installed package versions
in `Contents/Resources/packages.json`.

## Install the built wheel

Extract the distribution bundle, then run:

```sh
python -m pip install --no-index ./wheels/nil_sdk-0.2.1-py3-none-any.whl
python -m nil models
python -m nil help --list
python -m nil doctor
```

This uses normal dependency resolution. No `--no-deps` workaround is needed.
Python and pip must already exist. Wheel installation avoids source-build tools.
Installing from source can provision setuptools/wheel in a temporary build
environment; those tools are not NIL runtime dependencies.

## Current computation boundary

The base install does **not** contain native replacements for scikit-learn,
PyTorch or XGBoost. Their current model adapters cannot train without their
engines. Calling an unavailable adapter raises `MissingDependencyError` with an
explicit explanation; it does not install anything or return fabricated results.
The `nil.sklearn` API mirror likewise requires the scikit-learn backend when an
API is requested. Namespace access does not convert it into a native NIL engine.

Extras such as `nil-sdk[classical]`, `nil-sdk[torch]` and `nil-sdk[all]` are
deliberate requests to install external packages and their dependencies. Do not
select extras when you require a NIL-only environment. Dependencies in a
developer's test environment are separate from the base wheel's requirements.
For explicitly requested CPU XGBoost use `nil-sdk[boosting-cpu]` where a compatible
CPU wheel exists. This adds the CPU engine and sklearn only when selected; it
does not change the base install. The full boosting extra selects the standard
XGBoost distribution. Choose a single variant for a given environment. See
[XGBoost's installation guide](https://xgboost.readthedocs.io/en/stable/install.html).

Supporting all training with NIL alone requires implementing and validating
NIL's own numerical/model engines. Packaging engines inside NIL would retain
their storage and memory costs. The current dependency-free installation is
verified; dependency-free universal AI training is not implemented.

## Release verification

The bundle builder checks that the wheel's Python files, offline help, kernel
sources and workflow inventory match the source tree. The offline verifier
installs the base wheel with normal dependency resolution, runs the CLI and
removes the package. For a release upgrade, provide the previous accepted wheel
to exercise replacing it and reading a native artifact generated before the
upgrade.

```sh
python scripts/verify_core_install.py ./dist/candidate.whl \
  --source nil-sdk/nil --previous-wheel ./previous/nil_sdk-0.2.1-py3-none-any.whl
```

The installed backend verifier runs outside the checkout. The `workflows`
profile exercises the seven preview areas with their bundled examples on CPU
using explicit `classical` and `vision` extras. FFmpeg/ffprobe decoding has a
separate source acceptance test that runs when both executables are available.

From the repository, with the development build tools already available:

```sh
python scripts/build_sdk_bundle.py --output dist
```

The build runs `scripts/verify_core_install.py` before creating the bundle.
The verifier rejects mandatory wheel requirements, external top-level packages
and bundled native libraries. It creates a temporary Python environment,
records its packages, installs the wheel offline with pip's resolver enabled,
and requires the only addition to be `nil-sdk`. It then checks installed-wheel
imports, offline help, CLI commands and missing-backend behavior. Temporary
files are removed on exit. Existing developer environments are not modified.

To recheck an extracted bundle independently:

```sh
python scripts/verify_core_install.py ./wheels/nil_sdk-0.2.1-py3-none-any.whl
```

This check measures installation and import isolation, not model speed, peak
memory or compatibility with a particular old PC.

For a versioned release-candidate record, wrap the same verifier and record only
the target that actually ran:

```sh
python scripts/release_matrix.py ./dist/candidate.whl \
  --source nil-sdk/nil --previous-wheel ./previous/nil_sdk-0.2.1-py3-none-any.whl \
  --output ./dist/release-evidence.json
python scripts/assemble_release_evidence.py ./evidence --output release-evidence.json
```

The assembler requires every declared OS/Python target, rejects failed or mixed
evidence, and reports missing targets instead of inferring them. Performance
comparisons are separate and use `scripts/check_performance_regressions.py`.
See [releasing](RELEASING.md) and
[performance regression evidence](BENCHMARK_REGRESSION.md) for the full evidence
and rollback policy.
