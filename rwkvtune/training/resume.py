"""Resuming a run: what the trainers' lightning modules and callbacks share.

A resumed run takes the steps that are done already without training (``skip_until_step`` of them, so that the data order,
the schedule and DeepSpeed advance), then restores the optimizer state and goes on."""
import torch
from lightning.pytorch.strategies import Strategy


def nothing_trained_since_resume(trainer, pl_module) -> bool:
    """Whether a resumed run has not trained yet, the moment its last skipped step is taken included. A checkpoint written
    now would hold an optimizer whose state is still to be restored, and may bear the name of the very checkpoint the run
    is about to restore it from."""
    skipped = getattr(pl_module, 'skip_until_step', 0)
    return skipped > 0 and trainer.global_step <= skipped


def restore_optimizer_state(trainer, path) -> bool:
    """Put the optimizer state of the checkpoint at ``path`` into the trainer's optimizers. False if it holds none or it
    does not fit: training then goes on with a fresh one, and says so.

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
        print(f"[Resume] WARNING: optimizer state NOT restored, training goes on with a fresh optimizer: {e}")
        return False
    finally:
        for optimizer, before in zip(trainer.optimizers, rates):
            for group, lr in zip(optimizer.param_groups, before):
                if lr is not None:
                    group['lr'] = lr
    print("[Resume] Optimizer state restored")
    return True
