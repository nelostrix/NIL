"""Bounded saved-activation storage for eager CPU Torch training."""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from types import MappingProxyType
from weakref import ref

from nil.runtime import require


@dataclass(frozen=True)
class ActivationOffloadConfig:
    """Select an existing scratch directory and byte/file limits for one backward."""

    directory: str
    max_bytes: int
    max_tensor_bytes: int | None = None
    min_tensor_bytes: int = 4096
    max_files: int = 1024

    def __post_init__(self):
        object.__setattr__(self, "directory", str(Path(self.directory).resolve()))
        if self.max_tensor_bytes is None:
            object.__setattr__(self, "max_tensor_bytes", self.max_bytes)
        for name in ("max_bytes", "max_tensor_bytes", "min_tensor_bytes", "max_files"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not self.min_tensor_bytes <= self.max_tensor_bytes <= self.max_bytes:
            raise ValueError("Require min_tensor_bytes <= max_tensor_bytes <= max_bytes")


@dataclass(frozen=True)
class _SavedTensor:
    tensor: object
    version: int
    slot: int | None = None
    shape: tuple = ()
    size: int = 0
    digest: bytes = b""


@contextmanager
def activation_offload(config):
    """Spill eligible saved tensors during one eager CPU forward/backward scope."""
    if not isinstance(config, ActivationOffloadConfig):
        raise TypeError("config must be an ActivationOffloadConfig")
    torch = require("torch", "torch")
    usage = {"files": 0, "written_bytes": 0, "read_bytes": 0}
    lock = Lock()
    active = True

    with TemporaryDirectory(prefix="nil-activations-", dir=config.directory) as temporary:
        scratch = Path(temporary)

        def tensor_bytes(tensor):
            return memoryview(tensor.reshape(-1).view(torch.uint8).numpy())

        def pack(tensor):
            if tensor.device.type != "cpu":
                raise ValueError("Activation offload supports CPU tensors only")
            version = tensor._version
            size = tensor.numel() * tensor.element_size()
            if (
                tensor.layout != torch.strided or tensor.dtype != torch.float32
                or not tensor.is_contiguous() or tensor.is_neg()
                or tensor.is_leaf or tensor._base is not None
                or size < config.min_tensor_bytes
            ):
                return _SavedTensor(tensor.detach(), version)
            if size > config.max_tensor_bytes:
                raise ValueError("Saved activation exceeds max_tensor_bytes")
            with lock:
                if usage["files"] >= config.max_files or usage["written_bytes"] + size > config.max_bytes:
                    raise ValueError("Saved activations exceed the scratch budget")
                slot = usage["files"]
                payload = tensor_bytes(tensor.detach())
                with (scratch / str(slot)).open("xb") as stream:
                    if stream.write(payload) != size:
                        raise OSError("Could not write the full saved activation")
                digest = sha256(payload).digest()
                usage["files"] += 1
                usage["written_bytes"] += size
            return _SavedTensor(ref(tensor), version, slot, tuple(tensor.shape), size, digest)

        def unpack(saved):
            if not active:
                raise RuntimeError("Backward must run inside the activation offload scope")
            if torch.is_grad_enabled():
                raise ValueError("Activation offload supports first-order gradients only")
            tensor = saved.tensor if saved.slot is None else saved.tensor()
            if tensor is not None and tensor._version != saved.version:
                raise RuntimeError("A saved tensor was modified in place before backward")
            if saved.slot is None:
                return tensor
            del tensor
            restored = torch.empty(saved.shape, dtype=torch.float32, device="cpu")
            payload = tensor_bytes(restored)
            with (scratch / str(saved.slot)).open("rb") as stream:
                if stream.readinto(payload) != saved.size or stream.read(1):
                    raise ValueError("Saved activation length differs from its manifest")
            if sha256(payload).digest() != saved.digest:
                raise ValueError("Saved activation failed its integrity check")
            with lock:
                usage["read_bytes"] += saved.size
            return restored

        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            try:
                yield MappingProxyType(usage)
            finally:
                active = False
