"""
PEFT Model Utilities - inspired by peft-main design
"""

import os
import json
import torch
import torch.nn as nn
from pathlib import Path
from typing import Optional, List, Dict, Any, Union

from .config import LoraConfig
from .lora import LoraLinear


def get_peft_model(
    model: nn.Module,
    peft_config: LoraConfig,
) -> nn.Module:
    """
    Apply LoRA to a model - inspired by peft-main design
    
    Args:
        model: Base model (RWKV7Model)
        peft_config: LoRA configuration
    
    Returns:
        Model with LoRA applied (modified in-place)
    
    Example:
        ```python
        from rwkvtune import AutoModel
        from rwkvtune.peft import LoraConfig, get_peft_model
        
        model = AutoModel.from_pretrained("path/to/model")
        
        lora_config = LoraConfig(r=64, lora_alpha=128)
        model = get_peft_model(model, lora_config)
        
        # Now model has LoRA applied
        # Only LoRA parameters and modules_to_save are trainable
        ```
    """
    replaced_count = _replace_modules_with_lora(model, peft_config)
    
    if replaced_count == 0:
        import warnings
        warnings.warn(
            f"No matching target modules found for LoRA replacement. "
            f"target_modules={peft_config.target_modules}"
        )
    
    _freeze_base_model(model)
    _unfreeze_lora_params(model)
    _unfreeze_modules_to_save(model, peft_config)
    _add_peft_methods(model, peft_config)
    
    trainable_params, total_params = _count_parameters(model)
    print(f"LoRA applied:")
    print(f"  - Replaced {replaced_count} modules")
    print(f"  - Trainable params: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.2f}%)")
    
    return model


def is_peft_model(model: nn.Module) -> bool:
    """Check if model has PEFT applied"""
    return getattr(model, '_is_peft_model', False)


def _listed(names, most=20):
    names = list(names)
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


def base_names(model: nn.Module) -> Dict[str, str]:
    """The names of the model's tensors by their names in the base model: a LoRA layer keeps the tensors of the layer it
    wraps as ``base_layer``."""
    return {name.replace('.base_layer.', '.'): name for name in model.state_dict()}


def adapter_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """What a LoRA run trains, by names of the base model: the LoRA matrices, and the tensors that are trained along with
    them (``modules_to_save``: the LayerNorms by default). With the base model they are the trained model; the LoRA
    matrices alone are not. Empty if the model has no LoRA."""
    trained = {name for name, p in model.named_parameters() if p.requires_grad}
    state = model.state_dict()
    lora = {name: tensor for name, tensor in state.items() if 'lora_' in name.lower()}
    if not lora:
        return {}
    along = {name.replace('.base_layer.', '.'): tensor for name, tensor in state.items()
             if name in trained and name not in lora}
    return {**lora, **along}


def merge_lora(state: Dict[str, torch.Tensor], model: nn.Module) -> Dict[str, torch.Tensor]:
    """``state``, tensors by their names in ``model``, as the weights of the base model with the LoRA of ``model`` merged:
    what ``AutoModel.from_pretrained`` reads. Nothing is changed in place."""
    state = dict(state)
    for name, module in model.named_modules():
        weight = f"{name}.base_layer.weight"
        if isinstance(module, LoraLinear) and weight in state and f"{name}.lora_A" in state:
            a, b = state.pop(f"{name}.lora_A"), state.pop(f"{name}.lora_B")
            if not module.merged:   # in host memory: a GPU in training need not hold these weights twice
                state[weight] = (state[weight] + ((b @ a) * module.scaling).to(state[weight])).cpu()
    return {name.replace('.base_layer.', '.'): tensor for name, tensor in state.items()}


def merged_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """The weights of the model with its LoRA merged, by the names of the base model. The model stays as it is: adding
    the LoRA to its weights and taking it off again afterwards does not give the same weights back to the last bit."""
    return merge_lora(model.state_dict(), model)


def read_adapter(path: Union[str, Path]) -> Dict[str, torch.Tensor]:
    """The tensors of an adapter file: ``adapter_model.bin`` or ``.safetensors``, or the older ``lora_weights.pth``."""
    if str(path).endswith('.safetensors'):
        from safetensors.torch import load_file
        return load_file(str(path))
    state = torch.load(str(path), map_location='cpu')
    return state.get('lora_state_dict', state)


def load_adapter(model: nn.Module, state_dict: Dict[str, torch.Tensor], source="the adapter") -> List[str]:
    """Put the tensors of an adapter into a model that has its LoRA layers: the LoRA matrices, and the tensors that were
    trained along with them, by their names in the base model. Each has to be a tensor of the model, with its shape: a
    ValueError names those that are not, and nothing is loaded then (they used to be left out without a word). Returns
    the model's LoRA matrices that the adapter lacks; they stay as they are."""
    names, own = base_names(model), model.state_dict()
    stray = [name for name, tensor in state_dict.items() if name not in names or own[names[name]].shape != tensor.shape]
    if stray:
        raise ValueError(f"{source} does not fit this model: {len(stray)} of its {len(state_dict)} tensors are not the "
                         f"model's, or have another shape: {_listed(stray)}")
    # not the model's own load_state_dict, which reads how a whole model is stored off the names it is given
    nn.Module.load_state_dict(model, {names[name]: tensor for name, tensor in state_dict.items()}, strict=False)
    loaded = {names[name] for name in state_dict}
    return [name for name in own if 'lora_' in name.lower() and name not in loaded]


def load_peft_model(
    model: nn.Module,
    peft_model_path: Union[str, Path],
    adapter_name: str = "default",
) -> nn.Module:
    """
    Load LoRA weights from directory (similar to peft.PeftModel.from_pretrained)
    
    Automatically handles:
    - Reading adapter_config.json or lora_config.json
    - Applying LoRA structure
    - Loading weights with device and dtype matching
    
    Args:
        model: Base model
        peft_model_path: LoRA weights directory (contains adapter_config.json and adapter_model.bin)
        adapter_name: Adapter name (default "default")
    
    Returns:
        Model with LoRA applied
    
    Example:
        ```python
        from rwkvtune import AutoModel
        from rwkvtune.peft import load_peft_model
        
        model = AutoModel.from_pretrained("path/to/base_model", device="cuda", dtype=torch.bfloat16)
        
        model = load_peft_model(model, "path/to/lora_checkpoint")
        ```
    """
    peft_model_path = Path(peft_model_path)
    
    if not peft_model_path.exists():
        raise ValueError(f"LoRA directory does not exist: {peft_model_path}")
    
    config_file = peft_model_path / "adapter_config.json"
    if not config_file.exists():
        config_file = peft_model_path / "lora_config.json"
    
    if not config_file.exists():
        raise ValueError(
            f"LoRA config file not found: {peft_model_path}\n"
            f"Requires adapter_config.json or lora_config.json"
        )
    
    with open(config_file, 'r', encoding='utf-8') as f:
        config_dict = json.load(f)
    
    lora_config = LoraConfig(
        r=config_dict.get('r', 64),
        lora_alpha=config_dict.get('lora_alpha', 128),
        lora_dropout=config_dict.get('lora_dropout', 0.0),
        target_modules=config_dict.get('target_modules', None),
        modules_to_save=config_dict.get('modules_to_save', None),
        use_rslora=config_dict.get('use_rslora', False),
    )
    
    model = get_peft_model(model, lora_config)
    
    weights_file = peft_model_path / "adapter_model.bin"
    if not weights_file.exists():
        weights_file = peft_model_path / "adapter_model.safetensors"
    if not weights_file.exists():
        weights_file = peft_model_path / "lora_weights.pth"
    
    if not weights_file.exists():
        raise ValueError(
            f"LoRA weights file not found: {peft_model_path}\n"
            f"Requires adapter_model.bin, adapter_model.safetensors or lora_weights.pth"
        )
    
    model.load_lora_weights(str(weights_file))
    
    return model


def _replace_modules_with_lora(model: nn.Module, config: LoraConfig) -> int:
    """
    Replace target modules with LoraLinear
    
    Returns:
        Number of replaced modules
    """
    target_modules = config.target_modules
    if isinstance(target_modules, str):
        target_modules = [target_modules]
    
    replaced_count = 0
    modules_to_replace = []
    
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if _is_target_module(name, target_modules):
                modules_to_replace.append((name, module))
    
    for name, module in modules_to_replace:
        parent = _get_parent_module(model, name)
        attr_name = name.split('.')[-1]
        
        lora_layer = LoraLinear(
            base_layer=module,
            r=config.r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            use_rslora=config.use_rslora,
            init_lora_weights=config.init_lora_weights,
        )
        
        setattr(parent, attr_name, lora_layer)
        replaced_count += 1
    
    return replaced_count


def _is_target_module(name: str, target_modules: List[str]) -> bool:
    """Check if module is a target module (name contains any target string)"""
    for target in target_modules:
        if target in name:
            return True
    return False


def _get_parent_module(model: nn.Module, name: str) -> nn.Module:
    """Get parent module of a named module"""
    parts = name.split('.')
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent


def _freeze_base_model(model: nn.Module):
    """Freeze all parameters"""
    for param in model.parameters():
        param.requires_grad = False


def _unfreeze_lora_params(model: nn.Module):
    """Unfreeze LoRA parameters"""
    for name, param in model.named_parameters():
        if 'lora_A' in name or 'lora_B' in name:
            param.requires_grad = True


def _unfreeze_modules_to_save(model: nn.Module, config: LoraConfig):
    """Unfreeze modules_to_save"""
    if config.modules_to_save is None:
        return
    
    for name, param in model.named_parameters():
        for module_name in config.modules_to_save:
            if module_name in name:
                param.requires_grad = True
                break


def _count_parameters(model: nn.Module) -> tuple:
    """Count trainable and total parameters"""
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    return trainable_params, total_params


def _add_peft_methods(model: nn.Module, config: LoraConfig):
    """Add PEFT helper methods and attributes"""
    model._peft_config = config
    model._is_peft_model = True
    
    def disable_adapter():
        """Disable all LoRA adapters"""
        for module in model.modules():
            if isinstance(module, LoraLinear):
                module.disable_adapter()
    
    def enable_adapter():
        """Enable all LoRA adapters"""
        for module in model.modules():
            if isinstance(module, LoraLinear):
                module.enable_adapter()
    
    def merge_adapter():
        """Merge all LoRA weights into base layers"""
        for module in model.modules():
            if isinstance(module, LoraLinear):
                module.merge()
    
    def get_merged_state_dict() -> Dict[str, torch.Tensor]:
        """The weights of the model with its LoRA merged, by the names of the base model (``merged_state_dict``), whether
        ``merge_adapter`` was called before or not."""
        return {name: tensor.clone() for name, tensor in merged_state_dict(model).items()}
    
    def unmerge_adapter():
        """Remove all LoRA weights from base layers"""
        for module in model.modules():
            if isinstance(module, LoraLinear):
                module.unmerge()
    
    def get_lora_state_dict() -> Dict[str, torch.Tensor]:
        """Get all LoRA parameters"""
        state_dict = {}
        for name, module in model.named_modules():
            if isinstance(module, LoraLinear):
                state_dict[f"{name}.lora_A"] = module.lora_A.data.clone()
                state_dict[f"{name}.lora_B"] = module.lora_B.data.clone()
        return state_dict
    
    def save_lora_weights(path: str):
        """Save what the LoRA run trains: the LoRA matrices and the tensors trained along with them."""
        state_dict = {name: tensor.clone() for name, tensor in adapter_state_dict(model).items()}
        torch.save({
            'lora_state_dict': state_dict,
            'config': {
                'r': config.r,
                'lora_alpha': config.lora_alpha,
                'lora_dropout': config.lora_dropout,
                'target_modules': config.target_modules,
                'modules_to_save': config.modules_to_save,
                'use_rslora': config.use_rslora,
            }
        }, path)
        print(f"LoRA weights saved to: {path}")
    
    def load_lora_weights(path: str):
        """
        Load an adapter file: its LoRA matrices and the tensors that were trained along with them (``load_adapter``:
        a tensor of the file that is not the model's is an error).
        
        Automatically handles device and dtype matching with base model.
        Supports adapter_model.bin, adapter_model.safetensors and lora_weights.pth formats.
        """
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        
        state_dict = read_adapter(path)
        missing_keys = load_adapter(model, state_dict, path)
        if missing_keys:
            import warnings
            warnings.warn(f"Missing LoRA weights: {missing_keys}")
        
        # An adapter written before 2026-12-23 holds the LoRA matrices only, whatever was trained along with them
        trained = {name for name, p in model.named_parameters() if p.requires_grad}
        along = [name for name, own in base_names(model).items() if 'lora_' not in own.lower() and own in trained]
        absent = [name for name in along if name not in state_dict]
        if absent:
            print(f"Not in {path}, left as in the base model: {len(absent)} of the {len(along)} tensors that its settings "
                  f"train besides LoRA (modules_to_save={config.modules_to_save}): {_listed(absent, 6)}")
        
        print(f"LoRA weights loaded: {path} (device: {device}, dtype: {dtype})")
    
    model.disable_adapter = disable_adapter
    model.enable_adapter = enable_adapter
    model.merge_adapter = merge_adapter
    model.unmerge_adapter = unmerge_adapter
    model.get_lora_state_dict = get_lora_state_dict
    model.get_merged_state_dict = get_merged_state_dict
    model.save_lora_weights = save_lora_weights
    model.load_lora_weights = load_lora_weights
