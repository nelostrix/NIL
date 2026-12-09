"""Task adapters. Supply a custom step for arbitrary architectures or objectives."""

from collections.abc import Mapping

from nil.runtime import require


class Supervised:
    def __init__(self, loss="mse"):
        torch = require("torch", "torch")
        choices = {
            "mse": torch.nn.MSELoss,
            "cross_entropy": torch.nn.CrossEntropyLoss,
            "bce_logits": torch.nn.BCEWithLogitsLoss,
            "l1": torch.nn.L1Loss,
        }
        self.loss = choices[loss]() if isinstance(loss, str) else loss

    @property
    def reduction(self):
        return getattr(self.loss, "reduction", "mean")

    def normalization_count(self, batch):
        """Use the native mean-loss denominator across uneven microbatches."""
        torch = require("torch", "torch")
        targets = batch[1]
        if self.reduction == "sum":
            return 1.0
        if isinstance(self.loss, torch.nn.CrossEntropyLoss):
            if targets.is_floating_point():
                return targets.numel() / targets.shape[1]
            valid = targets != self.loss.ignore_index
            if self.loss.weight is not None:
                return float(self.loss.weight[targets[valid]].sum().item())
            return float(valid.sum().item())
        return float(targets.numel())

    def __call__(self, model, batch):
        if not isinstance(batch, (list, tuple)) or len(batch) != 2:
            raise ValueError(
                "Supervised batches must be (inputs, targets); use a custom step otherwise"
            )
        inputs, targets = batch
        if isinstance(inputs, dict):
            prediction = model(**inputs)
        elif isinstance(inputs, (list, tuple)):
            prediction = model(*inputs)
        else:
            prediction = model(inputs)
        torch = require("torch", "torch")
        if isinstance(self.loss, (torch.nn.MSELoss, torch.nn.L1Loss, torch.nn.BCEWithLogitsLoss)):
            if prediction.shape != targets.shape:
                raise ValueError(
                    "Output and target shapes must match; implicit broadcasting is disabled"
                )
        return self.loss(prediction, targets)


class ModelLoss:
    """Train a module that returns its loss, or a mapping of named losses."""

    def __init__(self, loss_keys=(), normalization_count=None):
        if not isinstance(loss_keys, (tuple, list)) or any(
            not isinstance(key, str) or not key for key in loss_keys
        ) or len(set(loss_keys)) != len(loss_keys):
            raise ValueError("loss_keys must be unique nonempty strings")
        if normalization_count is not None and not callable(normalization_count):
            raise TypeError("normalization_count must be callable")
        self.loss_keys = tuple(loss_keys)
        self.normalization_count = normalization_count or (lambda batch: 1.0)

    def __call__(self, model, batch):
        if isinstance(batch, Mapping):
            output = model(**batch)
        elif isinstance(batch, (tuple, list)):
            output = model(*batch)
        else:
            output = model(batch)

        torch = require("torch", "torch")
        if self.loss_keys:
            if not isinstance(output, Mapping) or any(key not in output for key in self.loss_keys):
                raise ValueError("Model did not return all requested loss keys")
            terms = [output[key] for key in self.loss_keys]
        elif isinstance(output, Mapping):
            terms = [output.get("loss")]
        else:
            terms = [output if isinstance(output, torch.Tensor) else getattr(output, "loss", None)]
        if any(not isinstance(term, torch.Tensor) or term.ndim != 0 for term in terms):
            raise ValueError("Model must return scalar loss tensors")
        return sum(terms[1:], terms[0])


class CausalLM:
    """Hugging Face-compatible causal LM batch with explicit labels.

    Use nil.generative.text_dataset to mask padding correctly. No assumption that
    padding token IDs differ from EOS: an attention mask carries that distinction.
    """

    def __call__(self, model, batch):
        if not isinstance(batch, dict) or "labels" not in batch:
            raise ValueError("CausalLM batches require input_ids and labels (padding labels=-100)")
        output = model(**batch)
        loss = output.get("loss") if isinstance(output, dict) else output.loss
        if loss is None:
            raise ValueError("Causal model did not return a loss")
        return loss

    def normalization_count(self, batch):
        return float((batch["labels"][..., 1:] != -100).sum().item())


def resolve(task):
    if task in ("regression", "imitation_learning"):
        return Supervised("mse")
    if task == "classification":
        return Supervised("cross_entropy")
    if task in ("binary_classification", "multilabel_classification"):
        return Supervised("bce_logits")
    if task == "model_loss":
        return ModelLoss()
    if task == "causal_lm":
        return CausalLM()
    if callable(task):
        return task
    raise ValueError(
        "Choose regression, classification, binary_classification, multilabel_classification, imitation_learning, causal_lm or a callable"
    )
