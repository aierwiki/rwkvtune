"""Copies from the host to a device that do not make the host wait."""
import torch


def upload(t, device):
    """The host tensor t on ``device``, same values as ``t.to(device)``.

    That call, like ``torch.tensor(..., device=...)``, copies from ordinary host memory and first waits for all the work
    queued on the GPU: a few index tensors per pass are enough to keep the host from launching ahead of it. From pinned
    memory the copy is queued like a kernel, and the caching host allocator keeps the pinned block until it has run."""
    if torch.device(device).type != 'cuda' or t.device.type != 'cpu':
        return t.to(device)
    return t.pin_memory().to(device, non_blocking=True)
