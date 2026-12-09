"""NIL model development and agent SDK, with optional compute backends."""
from importlib import import_module

__version__ = "0.2.1"
_EXPORTS = {
    "model": ("nil.catalog", "create"),
    "list_models": ("nil.catalog", "list_models"),
    "register_model": ("nil.catalog", "register"),
    "help": ("nil.documentation", "read_help"),
    "pipeline": ("nil.preprocessing", "pipeline"),
    "fit": ("nil.classical", "fit"),
    "save": ("nil.persistence", "save"),
    "load": ("nil.persistence", "load"),
    "split": ("nil.validation", "split"),
    "cross_validate": ("nil.validation", "cross_validate"),
    "tune": ("nil.validation", "tune"),
    "tool": ("nil.tools.base", "tool"),
    "Domain": ("nil.domain", "Domain"),
    "PersistentMemory": ("nil.memory.store", "PersistentMemory"),
    "HierarchicalMemory": ("nil.memory.hierarchical", "HierarchicalMemory"),
    "Agent": ("nil.agent", "Agent"),
    "EvolutionConfig": ("nil.config", "EvolutionConfig"),
    "Trainer": ("nil.training.trainer", "Trainer"),
    "TrainingConfig": ("nil.training.trainer", "TrainingConfig"),
    "train": ("nil.training.trainer", "train"),
    "evaluate": ("nil.evaluation", "evaluate"),
    "predict": ("nil.inference", "predict"),
    "transform": ("nil.inference", "transform"),
    "Run": ("nil.lifecycle", "Run"),
    "Registry": ("nil.lifecycle", "Registry"),
}
for _name in (
    "EmbodiedSensorium", "SensorFrame", "PhysicalWorldModel", "PhysicalObject",
    "AffordanceQuery", "DynamicMovementPrimitive", "EmbodiedSkillMemory",
    "EmbodiedSkill", "PhysicalSafetyGatekeeper", "STACCRoboticsBridge",
    "AutonomousManipulationDomain",
):
    _EXPORTS[_name] = ("nil.robotics", _name)
<<<<<<< HEAD
_MODULES = {"native", "distributed", "boosting", "forecasting", "ranking", "recommendation", "survival", "datasets", "rl", "execution", "selection", "imbalance", "uncertainty", "streaming", "sklearn", "catalog", "preprocessing", "persistence", "validation", "inspection", "data", "nn", "training", "evaluation", "inference", "optimization",
=======
_MODULES = {"rag", "planning", "probabilistic", "learning", "audio", "multimodal", "graphs", "vision", "coverage", "contracts", "native", "distributed", "boosting", "forecasting", "ranking", "recommendation", "survival", "datasets", "rl", "execution", "selection", "imbalance", "uncertainty", "streaming", "sklearn", "catalog", "preprocessing", "persistence", "validation", "inspection", "data", "nn", "training", "evaluation", "inference", "optimization",
>>>>>>> 17bec2e3755498f23e6bad0829806b8a4f249962
            "generative", "lifecycle", "runtime", "models", "robotics", "classical", "serving"}
__all__ = list(_EXPORTS) + sorted(_MODULES)


def __getattr__(name):
    if name in {"tensor", "Tensor", "optim", "autograd", "no_grad", "inference_mode"}:
        from nil.runtime import require
        value = getattr(require("torch", "torch"), name)
    elif name in _EXPORTS:
        module, symbol = _EXPORTS[name]
        value = getattr(import_module(module), symbol)
    elif name in _MODULES:
        value = import_module(f"nil.{name}")
    else:
        raise AttributeError(f"module 'nil' has no attribute {name!r}")
    globals()[name] = value
    return value
