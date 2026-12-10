"""Portable projector and LoRA weights for the frozen-base vision recipe."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


def is_vision_adapter_parameter(name):
    return name.startswith("projector.") or name.endswith((".lora_A", ".lora_B"))


def read_vision_adapter(path):
    path = Path(path)
    if path.is_dir():
        safetensors = path / "adapter.safetensors"
        path = safetensors if safetensors.is_file() else path / "adapter.pt"
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        weights = load_file(str(path), device="cpu")
    else:
        weights = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(weights, dict) or not weights or any(
        not isinstance(name, str) or not is_vision_adapter_parameter(name) or not torch.is_tensor(tensor)
        for name, tensor in weights.items()
    ):
        raise ValueError("Vision adapter must contain only projector and LoRA tensors")
    sidecar = path.with_suffix(".json")
    metadata = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}
    return weights, metadata


def apply_vision_adapter(model, weights):
    has_lora = any(name.endswith((".lora_A", ".lora_B")) for name in weights)
    expected = {name for name, _ in model.named_parameters()
                if name.startswith("projector.") or (has_lora and is_vision_adapter_parameter(name))}
    if set(weights) != expected:
        raise ValueError(f"Vision adapter keys differ. Missing={sorted(expected - set(weights))}, "
                         f"unexpected={sorted(set(weights) - expected)}")
    model.load_state_dict(weights, strict=False)


def save_vision_adapter(model, output_dir, metadata):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    state = {name: value.detach().cpu() for name, value in model.named_parameters()
             if is_vision_adapter_parameter(name)}
    with TemporaryDirectory(prefix=".vision-adapter-", dir=output_dir) as temporary:
        path = Path(temporary) / "adapter.pt"
        torch.save(state, path)
        path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        path.with_suffix(".json").replace(output_dir / "adapter.json")
        path.replace(output_dir / "adapter.pt")
    return output_dir / "adapter.pt"
