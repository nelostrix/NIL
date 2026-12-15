"""Build a local NIL wheel + docs/examples ZIP; never download dependencies."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="dist")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    destination = Path(args.output).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="nil-bundle-") as temporary:
        wheels = Path(temporary)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "build",
                "--wheel",
                "--no-isolation",
                "--outdir",
                str(wheels),
                str(root),
            ],
            check=True,
        )
        (wheel,) = wheels.glob("*.whl")
        subprocess.run(
            [sys.executable, str(root / "scripts/verify_core_install.py"), str(wheel),
             "--source", str(root / "nil-sdk/nil")],
            check=True,
        )
        files = {
            "docs/project/PHASES.md": root / "docs/project/PHASES.md",
            "docs/WINDOWS_EXECUTION.md": root / "docs/WINDOWS_EXECUTION.md",
            "docs/DEPLOYMENT.md": root / "docs/DEPLOYMENT.md",
            f"wheels/{wheel.name}": wheel,
            "README.md": root / "README.md",
            "FRAMEWORK_AUDIT.md": root / "FRAMEWORK_AUDIT.md",
            "BENCHMARKS.md": root / "BENCHMARKS.md",
            "ENGINEERING_LOG.md": root / "ENGINEERING_LOG.md",
            "docs/project/TODO.md": root / "docs/project/TODO.md",
            "docs/CODEBASE.md": root / "docs/CODEBASE.md",
            "docs/project/RESEARCH_TODO.md": root / "docs/project/RESEARCH_TODO.md",
            "docs/MODEL_DEVELOPMENT.md": root / "docs/MODEL_DEVELOPMENT.md",
            "docs/NEURAL_RL.md": root / "docs/NEURAL_RL.md",
            "docs/SHALLOW_DESIGN.md": root / "docs/SHALLOW_DESIGN.md",
            "docs/MODULE_REFERENCE.md": root / "docs/MODULE_REFERENCE.md",
            "docs/CLASSICAL_SPECIALIZED.md": root / "docs/CLASSICAL_SPECIALIZED.md",
            "docs/CLASSICAL_ML.md": root / "docs/CLASSICAL_ML.md",
            "docs/CLASSICAL_GAPS.md": root / "docs/CLASSICAL_GAPS.md",
            "docs/INSTALLATION.md": root / "docs/INSTALLATION.md",
            "docs/USERGUIDE.md": root / "docs/USERGUIDE.md",
            "pyproject.toml": root / "pyproject.toml",
            "scripts/verify_core_install.py": root / "scripts/verify_core_install.py",
            "scripts/release_matrix.py": root / "scripts/release_matrix.py",
            "scripts/assemble_release_evidence.py": root / "scripts/assemble_release_evidence.py",
            "scripts/check_performance_regressions.py": root / "scripts/check_performance_regressions.py",
            "docs/RELEASING.md": root / "docs/RELEASING.md",
            "docs/BENCHMARK_REGRESSION.md": root / "docs/BENCHMARK_REGRESSION.md",
        }
        files['docs/CPU_COMPLETION.md'] = root / 'docs/CPU_COMPLETION.md'
        files['docs/BACKEND_COMPATIBILITY.md'] = root / 'docs/BACKEND_COMPATIBILITY.md'
        files['docs/NATIVE_ENGINE.md'] = root / 'docs/NATIVE_ENGINE.md'
        files['docs/HARDWARE_ACCEPTANCE.md'] = root / 'docs/HARDWARE_ACCEPTANCE.md'
        for name in ('WORKFLOWS.md','SDK_CONTRACTS.md','VISION.md','RESEARCH_READINESS.md'):
            files['docs/'+name]=root/'docs'/name
        files['scripts/render_workflows.py']=root/'scripts/render_workflows.py'
        files['nil-sdk/nil/_workflows.json']=root/'nil-sdk/nil/_workflows.json'
        files['docs/PRETRAINED_CPU.md'] = root / 'docs/PRETRAINED_CPU.md'
        files['scripts/benchmark_rl.py'] = root / 'scripts/benchmark_rl.py'
        files['scripts/benchmark_native.py'] = root / 'scripts/benchmark_native.py'
        files['scripts/benchmark_native_kernels.py'] = root / 'scripts/benchmark_native_kernels.py'
        files['scripts/benchmark_native_reference.py'] = root / 'scripts/benchmark_native_reference.py'
        files['scripts/benchmark_native_pullbacks.py'] = root / 'scripts/benchmark_native_pullbacks.py'
        files['scripts/benchmark_native_losses.py'] = root / 'scripts/benchmark_native_losses.py'
        files['scripts/benchmark_native_graph.py'] = root / 'scripts/benchmark_native_graph.py'
        files['scripts/benchmark_native_jvp.py'] = root / 'scripts/benchmark_native_jvp.py'
        files['scripts/benchmark_native_jacobian.py'] = root / 'scripts/benchmark_native_jacobian.py'
        files['scripts/benchmark_native_layer_norm.py'] = root / 'scripts/benchmark_native_layer_norm.py'
        files['scripts/benchmark_native_causal_lm.py'] = root / 'scripts/benchmark_native_causal_lm.py'
        files['scripts/benchmark_native_decoder_cache.py'] = root / 'scripts/benchmark_native_decoder_cache.py'
        files['scripts/benchmark_native_paged_cache.py'] = root / 'scripts/benchmark_native_paged_cache.py'
        files['scripts/benchmark_native_tiled_attention.py'] = root / 'scripts/benchmark_native_tiled_attention.py'
        files['scripts/benchmark_native_cnn.py'] = root / 'scripts/benchmark_native_cnn.py'
        files['scripts/benchmark_native_conv_workspace.py'] = root / 'scripts/benchmark_native_conv_workspace.py'
        files['scripts/benchmark_native_recurrent.py'] = root / 'scripts/benchmark_native_recurrent.py'
        files['scripts/benchmark_native_scan_backward.py'] = root / 'scripts/benchmark_native_scan_backward.py'
        files['scripts/benchmark_native_matmul_tiles.py'] = root / 'scripts/benchmark_native_matmul_tiles.py'
        files['scripts/benchmark_native_softmax.py'] = root / 'scripts/benchmark_native_softmax.py'
        for name in ("measure_fp64_storage.py", "fp64_buffer.c"):
            path = root / "benchmarks" / "prototypes" / name
            files[path.relative_to(root).as_posix()] = path
        files['scripts/benchmark_rl_coverage.py'] = root / 'scripts/benchmark_rl_coverage.py'
        files['scripts/benchmark_model_coverage.py'] = root / 'scripts/benchmark_model_coverage.py'
        files['scripts/verify_neural.py'] = root / 'scripts/verify_neural.py'
        for name in ('accept_serving.py','_tls_acceptance.py','accept_cgroup.py','accept_backends.py','accept_low_resource.py','accept_pretrained.py','accept_vision.py'):
            files['scripts/'+name]=root/'scripts'/name
        files['scripts/accept_gpu.py'] = root / 'scripts/accept_gpu.py'
        files['scripts/accept_execution.py'] = root / 'scripts/accept_execution.py'
        files['scripts/benchmark_compile.py'] = root / 'scripts/benchmark_compile.py'
        files['scripts/benchmark_workloads.py'] = root / 'scripts/benchmark_workloads.py'
        for path in sorted((root / 'docs/benchmarks').glob('*')):
            if path.is_file():
                files[path.relative_to(root).as_posix()] = path
        for path in sorted((root / "nil-sdk/examples").glob("*.py")):
            files[f"examples/{path.name}"] = path
        for path in sorted((root / "nil-sdk/nil/_help").glob("*/help.md")):
            files[path.relative_to(root).as_posix()] = path
        if (root / "docs/project/SDK_IMPLEMENTATION_REPORT.md").is_file():
            files["docs/project/SDK_IMPLEMENTATION_REPORT.md"] = root / "docs/project/SDK_IMPLEMENTATION_REPORT.md"
        for path in sorted((root / "nil-sdk/tests").glob("*.py")):
            files[path.relative_to(root).as_posix()] = path
        for path in sorted((root / "benchmarks/budgets").glob("*.json")):
            files[path.relative_to(root).as_posix()] = path
        for path in sorted((root / ".github/workflows").glob("sdk*.yml")):
            files[path.relative_to(root).as_posix()] = path
        for path in sorted((root/"deploy").glob("*")):
            if path.is_file():files[path.relative_to(root).as_posix()]=path
        manifest = {
            "schema_version": 1,
            "wheel": wheel.name,
            "dependencies_bundled": False,
            "files": {
                name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()
            },
        }
        output = destination / f"{wheel.stem}-bundle.zip"
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, path in files.items():
                archive.write(path, name)
            archive.writestr("manifest.json", json.dumps(manifest, indent=2))
        print(output)


if __name__ == "__main__":
    main()
