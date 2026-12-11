"""Optional backend discovery and explicit device selection."""

import platform
import random
from importlib import import_module, metadata, util
from typing import Any


class MissingDependencyError(ImportError):
    """An optional backend has not been installed."""


def require(module: str, extra: str) -> Any:
    try:
        return import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name == module or module.startswith(f"{exc.name}."):
            raise MissingDependencyError(
                f"{module} is required for this operation. Install nil-sdk[{extra}] "
                "in your selected Python environment if you want this backend. "
                "NIL does not install or download dependencies automatically."
            ) from exc
        raise


def capabilities() -> dict:
    """Discover packages without importing frameworks or claiming tested hardware."""
    packages = {
        "torch": "torch",
        "numpy": "numpy",
        "transformers": "transformers",
        "peft": "peft",
        "sklearn": "scikit-learn",
        "scipy": "scipy",
        "joblib": "joblib",
        "pandas": "pandas",
        "imblearn": "imbalanced-learn",
        "optuna": "optuna",
        "stable_baselines3": "stable-baselines3",
        "sb3_contrib": "sb3-contrib",
        "gymnasium": "gymnasium",
        "PIL": "Pillow",
        "xgboost": "xgboost",
        "lightgbm": "lightgbm",
        "catboost": "catboost",
        "lifelines": "lifelines",
        "tensorflow": "tensorflow",
        "onnx": "onnx",
        "onnxruntime": "onnxruntime",
        "mlflow": "mlflow",
    }
    result = {}
    for module, distribution in packages.items():
        try:
            version = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            version = None
            if module == "xgboost":
                try:
                    version = metadata.version("xgboost-cpu")
                except metadata.PackageNotFoundError:
                    pass
        result[module] = {"installed": util.find_spec(module) is not None, "version": version}
    return {
        "python": platform.python_version(),
        "platform": platform.system(),
        "packages": result,
        "hardware_verified": False,
    }


def device(name: str = "auto") -> Any:
    torch = require("torch", "torch")
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    selected = torch.device(name)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA requested but unavailable; choose cpu or install a compatible runtime."
        )
    if selected.type == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS requested but unavailable.")
    return selected


def seed(value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("seed must be an integer")
    random.seed(value)
    torch = require("torch", "torch")
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def move(value: Any, target: Any, *, non_blocking: bool = False) -> Any:
    """Move nested tensors without changing non-tensor user metadata."""
    torch = require("torch", "torch")
    if isinstance(value, torch.Tensor):
        return value.to(target, non_blocking=non_blocking)
    if isinstance(value, dict):
        return {k: move(v, target, non_blocking=non_blocking) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(move(v, target, non_blocking=non_blocking) for v in value)
    if isinstance(value, list):
        return [move(v, target, non_blocking=non_blocking) for v in value]
    return value
