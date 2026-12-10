"""Single-device Ascend support for the standard SFT trainer."""

from contextlib import contextmanager

import torch
from lightning.pytorch.accelerators import Accelerator
from torch.nn import functional as F


class AscendVisionCrossEntropy(torch.nn.Module):
    """Keep per-token loss and gradients on device and compute the mean in host FP64."""

    def forward(self, logits, targets):
        if logits.dtype != torch.float32 or logits.ndim != 2 or logits.shape[0] != targets.numel() or targets.numel() == 0:
            raise ValueError("Expected compact FP32 logits and masked vision answer targets")
        per_token = F.cross_entropy(logits, targets, reduction="none")
        return per_token.to(device="cpu", dtype=torch.float64).mean().to(device=logits.device, dtype=logits.dtype)


@contextmanager
def chunked_wkv_fit(model):
    from rwkvtune.models.rwkv7.model import RWKV7TimeMix

    layers = [(layer, layer.npu_chunked_wkv) for layer in model.modules() if isinstance(layer, RWKV7TimeMix)]
    if not layers:
        raise ValueError("npu_chunked_wkv requires native RWKV-7 time-mix layers")
    try:
        for layer, _ in layers:
            layer.npu_chunked_wkv = True
        yield
    finally:
        for layer, original in layers:
            layer.npu_chunked_wkv = original


def ascend_device():
    try:
        import torch_npu  # noqa: F401 - registers the NPU device with PyTorch
    except ImportError as exc:
        raise RuntimeError("Ascend SFT requires torch-npu matched to PyTorch and CANN") from exc
    if not torch.npu.is_available():
        raise RuntimeError("Ascend SFT requires a visible NPU")
    return torch.device("npu", 0)


class AscendAccelerator(Accelerator):
    """Expose one visible Ascend card to Lightning."""

    def setup_device(self, device):
        torch.npu.set_device(device)

    def teardown(self):
        pass

    def get_device_stats(self, device):
        return {}

    @staticmethod
    def parse_devices(devices):
        if devices != 1:
            raise ValueError("Ascend SFT currently supports one device")
        return 1

    @staticmethod
    def get_parallel_devices(devices):
        return [ascend_device()]

    @staticmethod
    def auto_device_count():
        return 1

    @staticmethod
    def is_available():
        try:
            ascend_device()
        except RuntimeError:
            return False
        return True

    @staticmethod
    def name():
        return "npu"
