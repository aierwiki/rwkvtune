"""
AutoModel - Automatic RWKV model loading
Inspired by Transformers AutoModel design
"""

import json
import os
import threading
from inspect import signature
from pathlib import Path
import torch
from typing import Optional, Union
from .configuration import RWKVConfig


MODEL_MAPPING = {
    "rwkv7": "RWKV7Model",
}


def read_pth(path, mapped, **kwargs):
    """``torch.load`` of a .pth file to the CPU.

    mapped: the tensors are views of the file's pages. For weights that are copied on, to a GPU or into a model: they take
    no host memory on the way. Whoever keeps the tensors must not map them, writing over the file would change them.
    A thread reads the file ahead of the copying: a file that is not in the page cache would otherwise come in the small
    pieces of page faults."""
    if mapped:
        try:
            state = torch.load(path, map_location="cpu", mmap=True, **kwargs)
        except RuntimeError:   # not a zip archive (an old PyTorch saved it), or a file system that cannot map files
            pass
        else:
            threading.Thread(target=_read_through, args=(path,), daemon=True).start()
            return state
    return torch.load(path, map_location="cpu", **kwargs)


def _read_through(path, block=16 << 20):
    buffer = bytearray(block)
    try:
        with open(path, "rb", buffering=0) as f:
            while f.readinto(buffer):
                pass
    except OSError:
        pass


def _straight_to(device):
    """Whether weights go from the file's pages to this device. Measured on NVIDIA GPUs only: any other device gets them
    from host memory."""
    return str(device).startswith("cuda") and getattr(torch.version, "hip", None) is None


def check_tensors(source, missing, unexpected, strict=False, allow_missing=()):
    """Make an error that names the tensors out of what ``load_state_dict(..., strict=False)`` returned for ``source``.

    A tensor of the model that the file lacks would keep its random initial value, and nothing would say so. Only those the
    caller names may be missing (``allow_missing``: the beginnings of their names). Tensors that are not the model's are
    ignored, unless strict."""
    allowed = (allow_missing,) if isinstance(allow_missing, str) else tuple(allow_missing)
    lost = [name for name in missing if not name.startswith(allowed)]
    if lost or (strict and unexpected):
        said = [f"{source} does not hold the weights of this model."]
        if lost:
            said.append(f"Not in it are {len(lost)} of the model's tensors: {_listed(lost)}.")
        if unexpected:
            said.append(f"Not the model's are {len(unexpected)} of its tensors: {_listed(unexpected)}.")
        if lost:
            said.append("To let some start from their initial values, name them: "
                        "AutoModel.from_pretrained(..., allow_missing=(...)).")
        raise ValueError(" ".join(said))
    if missing:
        print(f"Not in {source}, left at their initial values: {_listed(missing)}")


def _listed(names, most=20):
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


class AutoModel:
    """
    AutoModel - Automatically select and load the appropriate RWKV model.
    
    Selects the corresponding model class based on the model_type field in config.
    
    Usage:
        # Load from directory
        model = AutoModel.from_pretrained("path/to/model")
        
        # Load from config and weights
        config = RWKVConfig.from_json_file("config.json")
        model = AutoModel.from_config(config)
        model.load_state_dict(torch.load("model.pth"))
    """
    
    @staticmethod
    def _get_model_class(model_type: str):
        """
        Get the model class for the given model_type.
        
        Args:
            model_type: Model type (e.g., "rwkv7")
            
        Returns:
            Model class
        """
        if model_type not in MODEL_MAPPING:
            raise ValueError(
                f"Unsupported model type: {model_type}\n"
                f"Supported model types: {list(MODEL_MAPPING.keys())}"
            )
        
        model_class_name = MODEL_MAPPING[model_type]
        
        if model_type == "rwkv7":
            from rwkvtune.models.rwkv7 import RWKV7Model
            return RWKV7Model
        
        raise NotImplementedError(f"Model type {model_type} is not yet implemented")
    
    @classmethod
    def from_config(cls, config: RWKVConfig, **kwargs):
        """
        Create model from config (without loading weights).
        
        Args:
            config: RWKV config object
            **kwargs: Additional arguments passed to model constructor
            
        Returns:
            Model instance
        """
        model_class = cls._get_model_class(config.model_type)
        return model_class(config, **kwargs)
    
    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        device: Optional[Union[str, torch.device]] = "cpu",
        dtype: Optional[Union[str, torch.dtype]] = None,
        **kwargs
    ):
        """
        Load model from path (supports directory or file).
        
        Args:
            model_path: Model path, can be:
                - Directory: contains config.json and weights (model.pth, etc.)
                - File: .pth weight file (will look for config.json in same directory)
            device: Device ("cpu", "cuda", "cuda:0", etc.)
            dtype: Data type ("fp32", "fp16", "bf16" or torch.dtype)
            **kwargs: Additional arguments
                - strict: Tensors of the file that are not the model's are an error, too (default False: they are
                  ignored; True for a bare .pth file)
                - allow_missing: Tensors the file may lack, by the beginnings of their names, e.g. ("head.",): they
                  keep their initial values. Any other tensor that is missing is an error (default: none may be)
                - load_weights: Whether to load weights (default True)
                - low_cpu_mem_usage: Take the loaded tensors as the parameters: several times faster for a model
                  directory, and no second copy in host memory. Off by default, because the initial values it skips draw
                  from the global random generator: what is drawn after loading (LoRA weights, the order of the data)
                  differs with it, for the same seed (default False)
                
        Returns:
            Model instance with loaded weights
            
        Examples:
            # Load from directory
            model = AutoModel.from_pretrained("path/to/model_dir")
            
            # Load from weight file
            model = AutoModel.from_pretrained("path/to/model.pth", dtype="bf16")
        """
        if os.path.isdir(model_path):
            config_dir = model_path
            weight_file = None
            
            for filename in ["model.pth", "pytorch_model.pth", "model.safetensors"]:
                candidate = os.path.join(model_path, filename)
                if os.path.exists(candidate):
                    weight_file = candidate
                    break
        
        elif os.path.isfile(model_path):
            weight_file = model_path
            config_dir = os.path.dirname(model_path)
            
            if not config_dir:
                config_dir = "."
        
        else:
            raise ValueError(
                f"Path does not exist: {model_path}\n"
                f"model_path should be a model directory or weight file (.pth)"
            )
        
        config_file = Path(config_dir, "config.json")
        if not config_file.is_file() and weight_file is not None and weight_file.endswith(".pth"):
            # An official RWKV-7 release (a bare .pth): read the architecture off the weights.
            return cls._from_official_pth(weight_file, device=device, dtype=dtype, strict=kwargs.pop("strict", True),
                                          allow_missing=kwargs.pop("allow_missing", ()))
        metadata = json.loads(config_file.read_text(encoding="utf-8"))
        if metadata.get("model_type") == "rwkv7_vision_reader" and os.path.isdir(model_path):
            from rwkvtune.vision.reader.export import load_model

            return load_model(model_path, device=device or "cpu",
                              dtype={"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}.get(
                                  dtype, dtype) or torch.bfloat16)
        if metadata.get("model_type") == "rwkv7_vision" and os.path.isdir(model_path):
            from rwkvtune.vision.checkpoint import VisionCheckpoint

            if not kwargs.pop("load_weights", True):
                raise ValueError("A complete vision checkpoint requires its pretrained weights")
            return VisionCheckpoint.from_pretrained(model_path, config=metadata).load_model(device=device, dtype=dtype)
        official_hf = metadata.get("model_type") == "rwkv7" and "num_hidden_layers" in metadata
        if official_hf:
            config = RWKVConfig(
                n_layer=metadata["num_hidden_layers"], n_embd=metadata["hidden_size"],
                vocab_size=metadata["vocab_size"], head_size_a=metadata["head_dim"],
                ctx_len=metadata.get("max_position_embeddings", 4096),
                dim_ffn=metadata.get("intermediate_size"),
                dim_att_lora=metadata["decay_low_rank_dim"],
                dim_gate_lora=metadata["gate_low_rank_dim"], dim_mv_lora=metadata["v_low_rank_dim"],
            )
        else:
            config = RWKVConfig.from_dict(metadata)
        load_weights = kwargs.pop("load_weights", True)
        allow_missing = kwargs.pop("allow_missing", ())
        low_cpu_mem_usage = (bool(kwargs.pop("low_cpu_mem_usage", False)) and load_weights and not allow_missing
                             and "assign" in signature(torch.nn.Module.load_state_dict).parameters)
        if low_cpu_mem_usage:   # its tensors come from the file
            with torch.device("meta"):
                model = cls.from_config(config)
        else:
            model = cls.from_config(config)
        
        if dtype is not None:
            if isinstance(dtype, str):
                dtype_map = {
                    "float32": torch.float32,
                    "fp32": torch.float32,
                    "float16": torch.float16,
                    "fp16": torch.float16,
                    "bfloat16": torch.bfloat16,
                    "bf16": torch.bfloat16,
                }
                dtype = dtype_map.get(dtype.lower(), torch.float32)
            
            model = model.to(dtype=dtype)
        
        if load_weights:
            if official_hf:
                cls._load_official_hf_weights(model, Path(model_path), weight_file, assign=low_cpu_mem_usage,
                                              allow_missing=allow_missing)
                return model.to(device) if device is not None else model
            if weight_file is None:
                raise FileNotFoundError(
                    f"Weight file not found. Supported filenames:\n"
                    f"  - model.pth\n"
                    f"  - pytorch_model.pth\n"
                    f"  - model.safetensors\n"
                    f"In directory: {config_dir}"
                )
            
            strict = kwargs.pop("strict", False)
            
            if weight_file.endswith(".safetensors"):
                try:
                    from safetensors.torch import load_file
                    state_dict = load_file(weight_file)
                except ImportError:
                    raise ImportError(
                        "safetensors is required to load .safetensors format:\n"
                        "  pip install safetensors"
                    )
            else:
                state_dict = read_pth(weight_file, mapped=not low_cpu_mem_usage or _straight_to(device))
            
            if isinstance(state_dict, dict) and "model" in state_dict:
                state_dict = state_dict["model"]
            
            if low_cpu_mem_usage:
                model = cls._from_tensors(config, state_dict, dtype, strict,
                                          copy=not _straight_to(device) and weight_file.endswith(".safetensors"))
                if model is not None:
                    return model.to(device) if device is not None else model
                model = cls.from_config(config)
                if dtype is not None:
                    model = model.to(dtype=dtype)
            
            check_tensors(weight_file, *model.load_state_dict(state_dict, strict=False), strict, allow_missing)
        
        if device is not None:
            model = model.to(device)
        
        return model

    @classmethod
    def _from_tensors(cls, config, tensors, dtype=None, strict=False, copy=False):
        """The model with the loaded tensors as its parameters: no random values are made first only to be replaced, and
        there is no second copy in host memory. copy: the parameters are to be copies (the tensors are views of a file).
        None if a tensor is missing or has another shape, which is for ``load_state_dict`` of a complete model to sort
        out: weights stored in another way, initial values for what the file may lack, or an error message."""
        with torch.device("meta"):
            model = cls.from_config(config)
        if dtype is not None:
            model = model.to(dtype=dtype)
        own = model.state_dict()
        if (any(k not in tensors or tensors[k].shape != v.shape for k, v in own.items())
                or (strict and len(tensors) != len(own))):
            return None
        model.load_state_dict({k: tensors[k].to(v.dtype, copy=copy).contiguous() for k, v in own.items()}, assign=True)
        return None if any(t.is_meta for t in (*model.parameters(), *model.buffers())) else model

    @staticmethod
    def config_from_state_dict(state_dict, **overrides):
        """RWKVConfig of an official RWKV-7 (x070) state dict: sizes are read off the weight shapes."""
        n_layer = 1 + max(int(k.split(".")[1]) for k in state_dict if k.startswith("blocks."))
        vocab_size, n_embd = state_dict["emb.weight"].shape
        n_head, head_size = state_dict["blocks.0.att.r_k"].reshape(-1, state_dict["blocks.0.att.r_k"].shape[-1]).shape
        w1, a1, g1 = (state_dict[f"blocks.0.att.{n}1"] for n in ("w", "a", "g"))
        if a1.shape[1] != w1.shape[1]:
            raise ValueError(f"a1 rank {a1.shape[1]} differs from w1 rank {w1.shape[1]}; RWKV7TimeMix ties them")
        v1 = state_dict.get("blocks.1.att.v1")
        values = dict(n_layer=n_layer, n_embd=n_embd, vocab_size=vocab_size, head_size_a=head_size,
                      dim_att_lora=w1.shape[1], dim_gate_lora=g1.shape[1],
                      dim_mv_lora=v1.shape[1] if v1 is not None else 32,
                      dim_ffn=state_dict["blocks.0.ffn.key.weight"].shape[0])
        assert n_head * head_size == n_embd, (n_head, head_size, n_embd)
        values.update(overrides)
        return RWKVConfig(**values)

    @classmethod
    def _from_official_pth(cls, weight_file, device="cpu", dtype=None, strict=True, allow_missing=()):
        state_dict = read_pth(weight_file, mapped=_straight_to(device), weights_only=True)
        config = cls.config_from_state_dict(state_dict)
        if isinstance(dtype, str):
            dtype = {"float32": torch.float32, "fp32": torch.float32, "float16": torch.float16,
                     "fp16": torch.float16, "bfloat16": torch.bfloat16, "bf16": torch.bfloat16}[dtype.lower()]
        with torch.device("meta"):
            model = cls.from_config(config)
        if dtype is not None:
            state_dict = {k: v.to(dtype) if v.is_floating_point() else v for k, v in state_dict.items()}
        missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
        check_tensors(weight_file, missing, unexpected, strict, allow_missing)
        if missing:   # allowed: a model with its initial values takes the others
            model = cls.from_config(config).to(dtype=state_dict["emb.weight"].dtype)
            model.load_state_dict(state_dict, strict=False)
        return model.to(device) if device is not None else model

    @staticmethod
    def _load_official_hf_weights(model, path, weight_file, *, assign=False, allow_missing=()):
        from safetensors.torch import load_file

        index = path / "model.safetensors.index.json"
        if path.is_dir() and index.is_file():
            mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            shards = sorted({path / filename for filename in mapping.values()})
        elif weight_file is not None and Path(weight_file).suffix == ".safetensors":
            shards = [Path(weight_file)]
        else:
            raise FileNotFoundError(f"Missing official RWKV safetensors weights in {path}")

        weights = {}
        expected = model.state_dict() if assign else {}
        for shard in shards:
            for name, tensor in load_file(str(shard)).items():
                for prefix in ("model.", "rwkv7."):
                    if name.startswith(prefix):
                        name = name[len(prefix):]
                if name in weights:
                    raise ValueError(f"Duplicate RWKV tensor {name!r} in {shard}")
                if name in expected:
                    tensor = tensor.to(dtype=expected[name].dtype)
                weights[name] = tensor
        found = model.load_state_dict(weights, strict=False, **({"assign": True} if assign else {}))
        check_tensors(path, *found, True, allow_missing)
    
    @classmethod
    def save_pretrained(
        cls,
        model,
        save_directory: str,
        save_format: str = "pth",
        **kwargs
    ):
        """
        Save model to directory.
        
        Args:
            model: Model to save
            save_directory: Save directory
            save_format: Save format ("pth" or "safetensors")
            **kwargs: Additional arguments
        """
        os.makedirs(save_directory, exist_ok=True)
        
        if hasattr(model, "config"):
            model.config.save_pretrained(save_directory)
        else:
            print("Warning: Model has no config attribute, cannot save config")
        
        if save_format == "safetensors":
            try:
                from rwkvtune.utils.safetensors_io import save_safetensors
                weight_file = os.path.join(save_directory, "model.safetensors")
                save_safetensors(model.state_dict(), weight_file)
            except ImportError:
                raise ImportError(
                    "safetensors is required to save .safetensors format:\n"
                    "  pip install safetensors"
                )
        else:
            weight_file = os.path.join(save_directory, "model.pth")
            torch.save(model.state_dict(), weight_file)
        
        print(f"Model saved to: {save_directory}")
