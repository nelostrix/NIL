"""Inference helpers that preserve native model state and framework access."""

from typing import Any

from nil.runtime import device, move, require


def _is_native_object(value: Any) -> bool:
    if isinstance(value, dict) and {'model', 'history', 'steps'} <= set(value):
        value = value['model']
    from nil._native_module import Module
    return isinstance(value, Module) or type(value).__module__ == 'nil.native'


def predict(model: Any, inputs: Any, device_name: str = "auto", **options: Any) -> Any:
    from nil._classical_common import is_classical, is_rl, unwrap
    if getattr(model, '_nil_centralized_result', False):
        raise TypeError("Centralized RL results use explicit policy mapping result.policies[name].predict(...)")
    if _is_native_object(model):
        raise TypeError("Native models use direct calls model(inputs) rather than nil.predict")
    model = unwrap(model)
    if is_rl(model):
        if device_name != 'auto':
            raise ValueError('Configure RL devices when constructing/loading the native algorithm')
        previous = model.policy.training
        try:
            return model.predict(inputs, **options)
        finally:
            model.policy.set_training_mode(previous)
    if is_classical(model):
        if device_name != "auto":
            raise ValueError("Configure classical devices through native estimator parameters")
        if not callable(getattr(model, "predict", None)):
            raise TypeError("Estimator has no predict method; use nil.transform for feature transformers")
        return model.predict(inputs, **options)
    if options:
        raise ValueError('Neural forward arguments belong in inputs (a dictionary or tuple)')
    torch = require("torch", "torch")
    if not isinstance(model, torch.nn.Module):
        raise TypeError("Neural prediction requires a torch.nn.Module or TrainingResult")
    if device_name == "auto" and any(
        isinstance(module, (
            torch.ao.nn.quantized.dynamic.Linear,
            torch.ao.nn.quantized.dynamic.LSTM,
            torch.ao.nn.quantized.dynamic.GRU,
        ))
        for module in model.modules()
    ):
        device_name = "cpu"
    target = device(device_name)
    previous = model.training
    model.to(target).eval()
    try:
        with torch.inference_mode():
            inputs = move(inputs, target)
            if isinstance(inputs, dict):
                return model(**inputs)
            if isinstance(inputs, tuple):
                return model(*inputs)
            return model(inputs)
    finally:
        model.train(previous)


def transform(model: Any, inputs: Any) -> Any:
    """Transform features through a fitted native classical transformer/pipeline."""
    from nil._classical_common import is_classical, unwrap
    model = unwrap(model)
    if not is_classical(model) or not callable(getattr(model, "transform", None)):
        raise TypeError("nil.transform requires a fitted classical feature transformer")
    return model.transform(inputs)


class OnnxModel:
    def __init__(self, path: Any, providers: list[str] | tuple[str, ...] | None = None) -> None:
        ort = require("onnxruntime", "onnx")
        ort.disable_telemetry_events()
        providers = providers or ["CPUExecutionProvider"]
        unavailable = set(providers) - set(ort.get_available_providers())
        if unavailable:
            raise ValueError(f"ONNX execution providers unavailable: {sorted(unavailable)}")
        self.session = ort.InferenceSession(str(path), providers=providers)

    def predict(self, inputs: Any) -> list[Any]:
        numpy = require("numpy", "onnx")
        names = [item.name for item in self.session.get_inputs()]
        if not isinstance(inputs, dict):
            if len(names) != 1:
                raise ValueError("Multi-input ONNX models require a dictionary")
            inputs = {names[0]: inputs}
        if set(inputs) != set(names):
            raise ValueError(f"Expected ONNX input names {names}")
        return self.session.run(None, {k: numpy.asarray(v) for k, v in inputs.items()})
