"""Resuming a run: what the trainers' lightning modules and callbacks share.

A resumed run takes the steps that are done already without training (``skip_until_step`` of them, so that the data order,
the schedule and DeepSpeed advance), then restores the optimizer state and goes on."""
import os

import torch
from lightning.pytorch.strategies import Strategy

from rwkvtune.peft.lora import LoraLinear
from rwkvtune.peft.peft_model import _listed, base_names, read_adapter


class NothingToResume(Exception):
    """The directory to resume from holds no checkpoint: the run starts from the beginning (a run that is always started
    with ``resume_from_checkpoint``, the first time). Whatever else goes wrong when a run resumes is an error: it used to
    be printed, and the run then went on from the weights it was created with."""


class ResumeHooks:
    """What a trainer tells its module about the run to resume, and what the module does with it when the steps that are
    done have been passed over. (The infinite-context module lacked two of these: its runs could not be resumed.)"""
    skip_until_step = 0                # steps to pass over without training
    resume_checkpoint_path = None      # where the optimizer state is restored from at the first step that trains
    disable_optimizer_resume = False   # the number of devices changed: DeepSpeed's optimizer state does not fit
    resume_model_weights_path = None   # the weights once more at that step, for DeepSpeed (it has taken its steps by then)
    resume_weights_too = False         # DeepSpeed restores the weights with its optimizer state: there is no file of them

    def set_skip_steps(self, steps: int):
        self.skip_until_step = steps

    def set_resume_checkpoint_path(self, path: str):
        self.resume_checkpoint_path = path

    def set_resume_model_weights_path(self, path: str):
        self.resume_model_weights_path = path

    def set_disable_optimizer_resume(self, disable: bool = True):
        self.disable_optimizer_resume = disable

    def _reload_optimizer_state(self):
        if not self.resume_checkpoint_path:
            return
        path, self.resume_checkpoint_path = self.resume_checkpoint_path, None   # once
        if not self.disable_optimizer_resume:
            restore_optimizer_state(self.trainer, path, self.resume_weights_too)

    def _held_by_deepspeed(self) -> bool:
        """Whether DeepSpeed keeps the parameters to itself (stage 3): outside a forward pass they are empty then."""
        return any(hasattr(p, 'ds_tensor') for p in self.parameters())

    def _resume_before_first_trained_step(self):
        """Called by every step that trains: the first one of a resumed run puts the checkpoint's state back."""
        if self.global_step == self.skip_until_step and self.resume_checkpoint_path:
            if self.resume_model_weights_path:
                path, self.resume_model_weights_path = self.resume_model_weights_path, None
                # Not where DeepSpeed holds the parameters: the weights went in before it took them, and the steps that
                # were passed over leave them as they are.
                if not self._held_by_deepspeed():
                    load_run_weights(self, path, path)
            self._reload_optimizer_state()


def nothing_trained_since_resume(trainer, pl_module) -> bool:
    """Whether a resumed run has not trained yet, the moment its last skipped step is taken included. A checkpoint written
    now would hold an optimizer whose state is still to be restored, and may bear the name of the very checkpoint the run
    is about to restore it from."""
    skipped = getattr(pl_module, 'skip_until_step', 0)
    return skipped > 0 and trainer.global_step <= skipped


def weights_file(folder, module):
    """The file of a checkpoint's folder that holds the weights of the run by themselves: what a LoRA run trains (its
    adapter), else the whole model. None if there is none (the trainer's own checkpoint holds them as well)."""
    names = ['model.pth']
    if any(isinstance(m, LoraLinear) for m in module.modules()):
        names = ['adapter_model.bin', 'adapter_model.safetensors'] + names
    return next((os.path.join(folder, name) for name in names if os.path.isfile(os.path.join(folder, name))), None)


def load_run_weights(module, state_dict, source) -> None:
    """Put the weights of a checkpoint into a trainer's module (``state_dict``: the tensors, or the file to read).

    Their names may be the module's own (a Lightning checkpoint: ``model.…``), the model's (``model.pth``), or the base
    model's where the model has LoRA layers (an adapter, a merged model). Every tensor has to be taken, with its shape: a
    ValueError names those that are not. They used to be left out without a word: an adapter file or a ``model.pth`` gave
    a run not one tensor, and the run said that its weights were loaded.

    A tensor that the checkpoint lacks is an error as well where the run trains all of its model. Where it trains a part
    (LoRA, an adapter), a checkpoint may hold less than is trained: an adapter written before 2026-12-23 holds the LoRA
    matrices only, a merged model none. That is said, and those tensors stay as they are."""
    if isinstance(state_dict, (str, os.PathLike)):
        state_dict = read_adapter(state_dict)
    lightning = any(name.startswith('model.') for name in state_dict)
    target = module if lightning else module.model
    own = target.state_dict()
    names = {**base_names(target), **{name: name for name in own}}
    lora = {name for name in own if 'lora_' in name.lower()}
    if lora and not lightning and any('.base_layer.' in name for name in state_dict):
        raise ValueError(f"{source} was written by an earlier version, with the names of LoRA layers: whether its LoRA is "
                         f"added to its weights as well cannot be told from the file. Resume from the run's adapter file "
                         f"or from its trainer_state.ckpt.")
    stray = [name for name, tensor in state_dict.items() if name not in names or own[names[name]].shape != tensor.shape]
    if stray:
        raise ValueError(f"{source} does not hold the weights of this run: {len(stray)} of its {len(state_dict)} tensors "
                         f"are not the model's, or have another shape: {_listed(stray)}")
    torch.nn.Module.load_state_dict(target, {names[name]: tensor for name, tensor in state_dict.items()}, strict=False)
    loaded = {names[name] for name in state_dict}
    if lora and not lora & loaded and any('.base_layer.' in name for name in loaded):
        # a whole model, a LoRA that it had merged: on top of it the LoRA starts from nothing
        for m in target.modules():
            if isinstance(m, LoraLinear):
                m.lora_B.data.zero_()
        print(f"{source} holds a whole model and no LoRA: the LoRA layers start from nothing on top of it")
        loaded |= lora
    lacking = [name for name, p in target.named_parameters() if p.requires_grad and name not in loaded]
    if lacking and all(p.requires_grad for p in target.parameters()):
        raise ValueError(f"{source} does not hold the weights of this run: it lacks {len(lacking)} of the model's tensors: "
                         f"{_listed(lacking)}")
    if lacking:
        print(f"Not in {source}, left as they are: {len(lacking)} of the tensors that the run trains: {_listed(lacking, 6)}")


def restore_optimizer_state(trainer, path, weights_too=False) -> bool:
    """Put the optimizer state of the checkpoint at ``path`` into the trainer's optimizers. False if it holds none or it
    does not fit: training then goes on with a fresh one, and says so.

    weights_too: the run's weights come from here as well (DeepSpeed restores them with its optimizer, and the trainer found
    no file to take them from). Then a failure is an error: the run would go on from the weights it was created with.

    The learning rates stay as they are: the schedule has set them for the step to come, the checkpoint holds those of
    the last step before it was written."""
    strategy = trainer.strategy
    rates = [[group.get('lr') for group in optimizer.param_groups] for optimizer in trainer.optimizers]
    print(f"\n[Resume] Restoring the optimizer state from: {path}")
    try:
        if type(strategy).load_checkpoint is not Strategy.load_checkpoint:   # DeepSpeed restores its engine from its files
            strategy.load_checkpoint(path)
        else:   # the base class only reads the file and returns what it holds
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)   # (it holds the run's config object)
            if 'optimizer_states' not in checkpoint:
                print("[Resume] The checkpoint holds weights only: the optimizer starts fresh")
                return False
            strategy.load_optimizer_state_dict(checkpoint)
    except Exception as e:
        if weights_too:
            raise RuntimeError(f"Cannot resume from {path}: neither the weights nor the optimizer state were restored "
                               f"({e})") from e
        print(f"[Resume] WARNING: optimizer state NOT restored, training goes on with a fresh optimizer: {e}")
        return False
    finally:
        for optimizer, before in zip(trainer.optimizers, rates):
            for group, lr in zip(optimizer.param_groups, before):
                if lr is not None:
                    group['lr'] = lr
    print("[Resume] Optimizer state restored")
    return True
