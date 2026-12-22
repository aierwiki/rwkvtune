"""
Training callbacks for Pretrain and SFT
"""
import os
import time
import json
import math
import shutil
import torch
from typing import Optional, Any
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.plugins.io import TorchCheckpointIO
from lightning.pytorch.strategies import Strategy

from rwkvtune.models.rwkv7.config import SimpleTrainConfig
from rwkvtune.peft.peft_model import merge_lora
from rwkvtune.training.resume import nothing_trained_since_resume
from rwkvtune.utils.background_save import BackgroundSaver


class _HandOver(TorchCheckpointIO):
    """Gives the checkpoint a trainer is about to write to ``add(checkpoint, path)``."""

    def __init__(self, add):
        super().__init__()
        self.add = add

    def save_checkpoint(self, checkpoint, path, storage_options=None):
        self.add(checkpoint, path)


class TrainingCallback(Callback):
    """Training callback - handles logging and model saving"""
    
    def __init__(
        self, 
        config: SimpleTrainConfig, 
        tokenizer: Optional[Any] = None,
        model_path: Optional[str] = None,
        lora_config: Optional[dict] = None,
    ):
        """
        Args:
            config: Training configuration
            tokenizer: Tokenizer object (optional), saved with model if provided
            model_path: Original model path (optional), used to infer config
            lora_config: LoRA config dict (optional), used when saving LoRA weights
        """
        super().__init__()
        self.config = config
        self.tokenizer = tokenizer
        self.model_path = model_path
        self.lora_config = lora_config
        self.loss_file = os.path.join(config.proj_dir, "loss_data.jsonl")
        
        # A resumed run keeps the loss history it is continuing; only a fresh run starts the file anew.
        if os.path.exists(self.loss_file) and not getattr(config, "resume_from_checkpoint", None):
            os.remove(self.loss_file)
        
        self.logger = None
        self.saved_checkpoints_queue = []
        self.saver = BackgroundSaver() if getattr(config, "background_save", False) else None
    
    def _init_logger(self):
        """Initialize logger"""
        if self.logger is not None:
            return

        try:
            rank = int(os.environ.get('RANK', os.environ.get('LOCAL_RANK', '0')))
        except Exception:
            rank = 0
        if rank != 0:
            return

        config = self.config
        
        if config.report_to.lower() == "swanlab":
            self.logger = None
        
        elif config.report_to.lower() == "tensorboard":
            try:
                from torch.utils.tensorboard import SummaryWriter
                run_name = config.run_name if config.run_name else f"rwkv7-{time.strftime('%Y%m%d-%H%M%S')}"
                log_dir = os.path.join(config.proj_dir, "tensorboard", run_name)
                self.logger = SummaryWriter(log_dir=log_dir)
            except ImportError:
                print("Error: tensorboard not installed, please run: pip install tensorboard")
                self.logger = None
        else:
            print(f"Warning: Unsupported report_to value: {config.report_to}, only 'swanlab' or 'tensorboard' supported")
            self.logger = None

    def _batches_per_epoch(self, trainer) -> int:
        """Micro-batches each device runs per epoch.

        ``config.epoch_steps`` counts batches over all devices; the trainers cap every device at
        ``epoch_steps // devices`` (``limit_train_batches``), which ``trainer.num_training_batches`` reports
        (also when the dataset is shorter than the cap)."""
        batches = getattr(trainer, 'num_training_batches', None)
        if isinstance(batches, float) and not math.isfinite(batches):
            batches = None
        if batches is None and self.config.epoch_steps is not None:
            batches = int(self.config.epoch_steps) // max(1, int(getattr(self.config, 'devices', 1) or 1))
        if batches is None:
            raise ValueError(
                "Unable to infer the batches per epoch because trainer.num_training_batches is infinite/unknown. "
                "Please set --epoch_steps to a finite integer (map-style dataset required)."
            )
        batches = int(batches)
        if batches <= 0:
            raise ValueError(f"Invalid batches per epoch {batches!r}. Please set --epoch_steps to a positive integer.")
        return batches

    def _optimizer_steps_per_epoch(self, trainer) -> int:
        """Optimizer steps per epoch, counted the way Lightning steps: once per ``accumulate_grad_batches``
        micro-batches, plus once for a final partial window (unless the strategy, e.g. DeepSpeed, accumulates
        on its own and carries the remainder)."""
        batches = self._batches_per_epoch(trainer)
        accumulate = max(1, int(getattr(trainer, 'accumulate_grad_batches', 1) or 1))
        strategy = getattr(trainer, 'strategy', None)
        if getattr(strategy, 'handles_gradient_accumulation', False):
            return max(1, batches // accumulate)
        return math.ceil(batches / accumulate)

    def schedule_position(self, trainer):
        """(optimizer step about to be taken, 1-based; total optimizer steps of the schedule).

        Counts optimizer steps (``trainer.global_step``), not micro-batches, so gradient accumulation and
        multi-device runs follow the whole cosine; ``max_steps`` shortens the schedule to where training stops.
        ``epoch_begin`` offsets the position, as in RWKV-LM."""
        config = self.config
        per_epoch = self._optimizer_steps_per_epoch(trainer)
        offset = int(getattr(config, 'epoch_begin', 0) or 0) * per_epoch
        total = per_epoch * int(config.epoch_count)
        max_steps = getattr(trainer, 'max_steps', -1)
        if max_steps is not None and max_steps > 0:
            total = min(total, offset + max_steps)
        return offset + int(trainer.global_step) + 1, total

    def lr_at(self, step: int, total: int) -> float:
        """Linear warm-up to ``lr_init`` over ``warmup_steps``, then cosine to ``lr_final`` at ``total``."""
        config = self.config
        if config.warmup_steps > 0 and step < config.warmup_steps:
            return config.lr_init * step / config.warmup_steps
        if config.lr_final == config.lr_init or config.epoch_count == 0 or config.warmup_steps >= total:
            return config.lr_init
        progress = (step - config.warmup_steps) / max(1, total - config.warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        return config.lr_final + (config.lr_init - config.lr_final) * (0.5 + 0.5 * math.cos(math.pi * progress))
    
    def _log_metrics(self, metrics, step):
        """Log metrics to logging system"""
        if self.logger is None:
            return
        
        config = self.config
        
        if config.report_to.lower() == "swanlab":
            self.logger.log(metrics, step=step)
        elif config.report_to.lower() == "tensorboard":
            for key, value in metrics.items():
                self.logger.add_scalar(key, value, step)
    
    def write_data(self, loss_data, t_cost, kt_s):
        """Write training data to file"""
        with open(self.loss_file, 'a') as f:
            json.dump({
                "loss": float(loss_data),
                "t_cost": t_cost,
                "kt_s": kt_s
            }, f)
            f.write('\n')
    
    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        """Set the learning rate of the optimizer step this micro-batch belongs to (warm-up + cosine).

        Every micro-batch of an accumulation window sees the same ``global_step``, so the rate is the one the
        window's optimizer step uses."""
        lr = self.lr_at(*self.schedule_position(trainer))

        for param_group in trainer.optimizers[0].param_groups:
            if "my_lr_scale" in param_group:
                param_group["lr"] = lr * param_group["my_lr_scale"]
            else:
                param_group["lr"] = lr
        
        trainer.my_lr = lr
        self._skipped = trainer.global_step < getattr(pl_module, 'skip_until_step', 0)
        
        if not hasattr(trainer, 'rwkvzen_callback_inited'):
            trainer.rwkvzen_callback_inited = True
            if trainer.is_global_zero:
                trainer.my_avg_loss = 0.0
                trainer.my_accumulation_counter = 0
                trainer.my_optimizer_step = 0
                trainer.my_time_ns = time.time_ns()
                trainer.my_loss_sum = 0.0
                trainer.my_loss_count = 0
                trainer.my_epoch_loss = 0.0
                
                trainer.my_log = open(
                    os.path.join(self.config.proj_dir, "train_log.txt"), "a"
                )
                trainer.my_log.write(f"\n{'='*80}\n")
                trainer.my_log.write(f"Training started: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                trainer.my_log.write(f"Config: {vars(self.config)}\n")
                trainer.my_log.write(f"{'='*80}\n")
                trainer.my_log.flush()
                
                if self.config.report_to:
                    self._init_logger()
    
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        """End of training batch"""
        config = self.config
        
        if isinstance(outputs, dict):
            loss = outputs.get('loss')
        else:
            loss = outputs
        if loss is None:   # a step that a resumed run passes over, where the module steps its optimizer itself
            loss = torch.zeros((), device=pl_module.device)
        
        # Multi-GPU sync (all_reduce is collective operation)
        if trainer.world_size > 1:
            import torch.distributed as dist
            loss_for_sync = loss.clone().detach()
            dist.all_reduce(loss_for_sync, op=dist.ReduceOp.SUM)
            loss = loss_for_sync / float(trainer.world_size)
        
        # Restore original loss value (Lightning auto-normalizes)
        loss = loss * float(trainer.accumulate_grad_batches)
        loss = loss.item()

        # Per-device micro-batches so far (checkpoint names and the resume skip check count per device).
        real_batch = batch_idx + 1 + trainer.current_epoch * self._batches_per_epoch(trainer)

        if trainer.is_global_zero and self._skipped:   # a resumed run passes over this step: it has no loss to record
            trainer.my_optimizer_step, trainer.my_time_ns = trainer.global_step, time.time_ns()
        elif trainer.is_global_zero:
            if not hasattr(trainer, 'my_time_ns'):
                trainer.my_time_ns = time.time_ns()
            if not hasattr(trainer, 'my_loss_sum'):
                trainer.my_loss_sum = 0.0
            if not hasattr(trainer, 'my_loss_count'):
                trainer.my_loss_count = 0
            if not hasattr(trainer, 'my_epoch_loss'):
                trainer.my_epoch_loss = 0.0
            
            t_now = time.time_ns()
            kt_s = 0
            t_cost = 0
            
            try:
                token_per_step = config.ctx_len * config.micro_bsz * config.devices
                t_cost = (t_now - trainer.my_time_ns) / 1e9
                kt_s = token_per_step / t_cost / 1000
                t_cost = 1.0 / t_cost
            except:
                pass
            
            trainer.my_time_ns = t_now
            trainer.my_loss_sum += loss
            trainer.my_loss_count += 1
            trainer.my_epoch_loss = trainer.my_loss_sum / trainer.my_loss_count
            
            pl_module.log("REAL it/s", t_cost, prog_bar=True, on_step=True, logger=False, sync_dist=False)
            pl_module.log("Kt/s", kt_s, prog_bar=True, on_step=True, logger=False, sync_dist=False)
            pl_module.log("lr", trainer.my_lr, prog_bar=True, on_step=True, logger=False, sync_dist=False)
            pl_module.log("sum_loss", trainer.my_epoch_loss, prog_bar=True, on_step=True, logger=False, sync_dist=False)
            pl_module.log("loss", loss, prog_bar=True, on_step=True, logger=False, sync_dist=False)

            if trainer.accumulate_grad_batches is not None and trainer.accumulate_grad_batches > 1:
                if not hasattr(trainer, 'my_avg_loss'):
                    trainer.my_avg_loss = 0.0
                if not hasattr(trainer, 'my_accumulation_counter'):
                    trainer.my_accumulation_counter = 0
                
                trainer.my_accumulation_counter += 1
                trainer.my_avg_loss += loss / trainer.accumulate_grad_batches
                
                if trainer.my_accumulation_counter >= trainer.accumulate_grad_batches:
                    self.write_data(trainer.my_avg_loss, t_cost, kt_s)
                    
                    if trainer.logger is not None:
                        pl_module.log("train/loss", trainer.my_avg_loss, 
                                     prog_bar=False, logger=True, on_step=True, sync_dist=False)
                        pl_module.log("train/lr", trainer.my_lr, 
                                     prog_bar=False, logger=True, on_step=True, sync_dist=False)
                        if kt_s > 0:
                            pl_module.log("train/throughput_kt_s", kt_s, 
                                         prog_bar=False, logger=True, on_step=True, sync_dist=False)
                    
                    if self.logger is not None:
                        metrics = {
                            "train/loss": trainer.my_avg_loss,
                            "train/lr": trainer.my_lr,
                        }
                        if kt_s > 0:
                            metrics["train/throughput_kt_s"] = kt_s
                        self._log_metrics(metrics, trainer.my_optimizer_step)
                    
                    trainer.my_avg_loss = 0.0
                    trainer.my_accumulation_counter = 0
                    trainer.my_optimizer_step += 1
            else:
                self.write_data(loss, t_cost, kt_s)
                
                if trainer.logger is not None:
                    pl_module.log("train/loss", loss, 
                                 prog_bar=False, logger=True, on_step=True, sync_dist=False)
                    pl_module.log("train/lr", trainer.my_lr, 
                                 prog_bar=False, logger=True, on_step=True, sync_dist=False)
                    if kt_s > 0:
                        pl_module.log("train/throughput_kt_s", kt_s, 
                                     prog_bar=False, logger=True, on_step=True, sync_dist=False)
                
                if self.logger is not None:
                    metrics = {
                        "train/loss": loss,
                        "train/lr": trainer.my_lr,
                    }
                    if kt_s > 0:
                        metrics["train/throughput_kt_s"] = kt_s
                    self._log_metrics(metrics, trainer.my_optimizer_step)
                trainer.my_optimizer_step += 1

        # Save by batch count (all ranks must call for DeepSpeed collective ops)
        if config.save_every_n_batches > 0:
            if real_batch > 0 and real_batch % config.save_every_n_batches == 0:
                self._save_checkpoint(trainer, pl_module, batch=real_batch)
    
    def _save_checkpoint(self, trainer, pl_module, epoch=None, batch=None):
        """Save checkpoint (supports LoRA mode)"""
        # Skip saving during dummy forward phase using samples_seen_at_resume
        if batch is not None and hasattr(pl_module, 'samples_seen_at_resume'):
            current_samples = batch * self.config.micro_bsz * self.config.devices
            if current_samples <= pl_module.samples_seen_at_resume:
                return

        if nothing_trained_since_resume(trainer, pl_module):
            return

        from rwkvtune.training.model_save_utils import save_checkpoint_with_lora_support
        
        config = self.config
        
        if batch is not None:
            checkpoint_name = f"rwkv7-batch{batch}"
        elif epoch is not None:
            checkpoint_name = f"rwkv7-epoch{epoch + 1}"
        else:
            checkpoint_name = "rwkv7-final"

        if getattr(pl_module, "vision_recipe", None) is not None:
            model_dir = os.path.join(config.proj_dir, checkpoint_name)
            if config.save_optimizer_state:
                os.makedirs(model_dir, exist_ok=True)
                target = os.path.join(model_dir, "trainer_state.ckpt")
                trainer.save_checkpoint(f"{target}.tmp")
                if trainer.is_global_zero:
                    os.replace(f"{target}.tmp", target)
            if trainer.is_global_zero:
                pl_module.save_adapter(model_dir)
                self._rotate_checkpoints(model_dir)
            return
        
        if trainer.is_global_zero:
            print(f"\nSaving checkpoint: {checkpoint_name}")
        
        use_lora = getattr(config, 'use_lora', False)
        lora_save_mode = getattr(config, 'lora_save_mode', 'lora_only')
        lora_config = getattr(self, 'lora_config', None)
        
        if use_lora and trainer.is_global_zero:
            print(f"  LoRA mode: {lora_save_mode}")
        
        try:
            # Save PyTorch Lightning checkpoint for resume training
            # Place .ckpt in model directory to keep output dir clean
            model_dir = os.path.join(config.proj_dir, checkpoint_name)
            # All ranks need directory for DeepSpeed sharded writes
            os.makedirs(model_dir, exist_ok=True)
            
            ckpt_path = os.path.join(model_dir, "trainer_state.ckpt")
            tmp_path = f"{ckpt_path}.tmp"
            
            save_optimizer_state = getattr(config, 'save_optimizer_state', True)
            if self._writes_in_background(trainer):
                self._save_in_background(trainer, ckpt_path, not save_optimizer_state, lambda save: save_checkpoint_with_lora_support(
                    lightning_module=pl_module,
                    save_directory=config.proj_dir,
                    checkpoint_name=checkpoint_name,
                    tokenizer=self.tokenizer,
                    model_path=self.model_path,
                    use_lora=use_lora,
                    lora_save_mode=lora_save_mode,
                    lora_config=lora_config,
                    is_main_process=trainer.is_global_zero,
                    save=save,
                ))
                return

            if trainer.is_global_zero:
                print(f"Saving training state: {ckpt_path} (tmp: {tmp_path})")
                print(f"   Save optimizer state: {save_optimizer_state}")
            
            # Use temp path to prevent file corruption on write interruption
            # trainer.save_checkpoint is a collective operation - all ranks must call
            trainer.strategy.barrier()
            
            trainer.save_checkpoint(tmp_path, weights_only=not save_optimizer_state)
            
            # Atomic rename - rank 0 only
            if trainer.is_global_zero:
                if os.path.exists(ckpt_path):
                    if os.path.isdir(ckpt_path):
                        shutil.rmtree(ckpt_path)
                    else:
                        os.remove(ckpt_path)

                # Move directory if DeepSpeed generated a folder
                if os.path.isdir(tmp_path):
                    shutil.move(tmp_path, ckpt_path)
                else:
                    os.rename(tmp_path, ckpt_path)

                print(f"Checkpoint saved: {ckpt_path}")

                self._rotate_checkpoints(model_dir)
            
            # Wait for rank 0 to complete file operations
            trainer.strategy.barrier()

            # Call on all ranks - internally handles collective ops and writes on rank 0 only
            save_checkpoint_with_lora_support(
                lightning_module=pl_module,
                save_directory=config.proj_dir,
                checkpoint_name=checkpoint_name,
                tokenizer=self.tokenizer,
                model_path=self.model_path,
                use_lora=use_lora,
                lora_save_mode=lora_save_mode,
                lora_config=lora_config,
                is_main_process=trainer.is_global_zero,
            )

            if str(getattr(config, 'strategy', '')).lower() == 'deepspeed_stage_3':
                export_ok = True
                export_err = None
                trainer.strategy.barrier()
                if trainer.is_global_zero:
                    try:
                        from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

                        state_dict = get_fp32_state_dict_from_zero_checkpoint(ckpt_path)

                        while any(k.startswith('model.') for k in state_dict.keys()):
                            state_dict = {k[6:]: v for k, v in state_dict.items()}
                        while any(k.startswith('module.') for k in state_dict.keys()):
                            state_dict = {k[7:]: v for k, v in state_dict.items()}
                        while any(k.startswith('_forward_module.') for k in state_dict.keys()):
                            state_dict = {k[len('_forward_module.'):]: v for k, v in state_dict.items()}
                        while any(k.startswith('net.') for k in state_dict.keys()):
                            state_dict = {k[4:]: v for k, v in state_dict.items()}
                        # by the names of the base model, a LoRA merged: what from_pretrained and a resumed run read
                        state_dict = merge_lora(state_dict, pl_module.model)

                        save_dtype = str(getattr(config, 'precision', 'fp32')).lower()
                        if save_dtype == 'bf16':
                            state_dict = {
                                k: (v.to(dtype=torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point() else v)
                                for k, v in state_dict.items()
                            }
                        elif save_dtype == 'fp16':
                            state_dict = {
                                k: (v.to(dtype=torch.float16) if torch.is_tensor(v) and v.is_floating_point() else v)
                                for k, v in state_dict.items()
                            }

                        full_model_path = os.path.join(model_dir, 'model.pth')
                        torch.save(state_dict, full_model_path)
                        print(f"Full weights exported: {full_model_path}")
                    except Exception as e:
                        export_ok = False
                        export_err = e
                        print(f"Failed to export full weights: {e}")

                trainer.strategy.barrier()
                if (not export_ok) and trainer.is_global_zero:
                    raise export_err
            
        except Exception as e:
            # Fail-fast: print error, sync barrier, then re-raise
            if trainer.is_global_zero:
                print(f"Save failed: {e}")
            try:
                trainer.strategy.barrier()
            except Exception:
                pass
            raise
    
    def _writes_in_background(self, trainer):
        """Whether the thread writes this run's checkpoints: asked for, and the strategy leaves writing to its CheckpointIO
        (DeepSpeed and FSDP write files of their own, on every rank)."""
        if self.saver is None:
            return False
        if type(trainer.strategy).save_checkpoint is Strategy.save_checkpoint:
            return True
        if trainer.is_global_zero:
            print(f"background_save: {type(trainer.strategy).__name__} writes its checkpoints itself; training waits for them")
        return False

    def _save_in_background(self, trainer, ckpt_path, weights_only, save_weights):
        """One checkpoint, written by the thread: training goes on once its tensors are copied (queued on a GPU).

        ckpt_path, which resuming looks for, is there only once the checkpoint's other files are, and only then do older
        checkpoints go. save_weights(save): writes the model's files with ``save(obj, path)``."""
        def done():
            print(f"Checkpoint saved: {ckpt_path}")
            self._rotate_checkpoints(os.path.dirname(ckpt_path))

        strategy = trainer.strategy
        with self.saver.files(done if trainer.is_global_zero else None) as add:
            if trainer.is_global_zero and os.path.exists(ckpt_path):   # an earlier run's
                shutil.rmtree(ckpt_path) if os.path.isdir(ckpt_path) else os.remove(ckpt_path)
            checkpoint_io, strategy.checkpoint_io = strategy.checkpoint_io, _HandOver(add)
            try:
                trainer.save_checkpoint(ckpt_path, weights_only=weights_only)   # all ranks call it, rank 0 gets the checkpoint
            finally:
                strategy.checkpoint_io = checkpoint_io
            save_weights(add)

    def _finish_saving(self, trainer):
        """The last checkpoint is there when training returns, on every rank, or its error is raised."""
        if self.saver is None:
            return
        error = None
        try:
            self.saver.wait()
        except Exception as e:
            error = e
            print(f"Save failed: {e}")
        trainer.strategy.barrier()
        if error is not None:
            raise error

    def on_exception(self, trainer, pl_module, exception):
        """Training failed: finish the checkpoint that is being written, and leave the error that counts alone."""
        if self.saver is not None:
            try:
                self.saver.wait()
            except Exception as e:
                print(f"Save failed: {e}")

    def _rotate_checkpoints(self, new_ckpt_path):
        """Manage checkpoint count, delete old checkpoints"""
        limit = getattr(self.config, 'save_total_limit', 0)
        if limit <= 0:
            return
            
        self.saved_checkpoints_queue.append(new_ckpt_path)
        
        while len(self.saved_checkpoints_queue) > limit:
            old_ckpt = self.saved_checkpoints_queue.pop(0)
            if os.path.exists(old_ckpt):
                try:
                    print(f"Deleting old checkpoint (limit={limit}): {old_ckpt}")
                    if os.path.isdir(old_ckpt):
                        shutil.rmtree(old_ckpt)
                    else:
                        os.remove(old_ckpt)
                except Exception as e:
                    print(f"Failed to delete old checkpoint: {e}")
            else:
                print(f"Old checkpoint not found, skipping: {old_ckpt}")

    def on_train_epoch_end(self, trainer, pl_module):
        """Called at training epoch end"""
        config = self.config
        
        # Reset epoch loss accumulators (all ranks need consistency)
        trainer.my_loss_sum = 0.0
        trainer.my_loss_count = 0
        trainer.my_epoch_loss = 0.0

        # Epoch save - all ranks must participate (collective operation)
        if (config.epoch_save > 0 and 
            trainer.current_epoch % config.epoch_save == 0) or \
           (trainer.current_epoch == config.epoch_count - 1):
            self._save_checkpoint(trainer, pl_module, epoch=trainer.current_epoch)

        # Logging only on rank 0
        if trainer.is_global_zero:
            if 'train_loss' in trainer.callback_metrics:
                avg_loss = trainer.callback_metrics['train_loss'].item()
            else:
                avg_loss = 0.0
                
            log_msg = (
                f"Epoch {trainer.current_epoch + 1} | "
                f"Loss: {avg_loss:.6f} | "
                f"Perplexity: {math.exp(avg_loss) if avg_loss > 0 else float('inf'):.4f} | "
                f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            )
            trainer.my_log.write(log_msg)
            trainer.my_log.flush()
            
            if self.logger is not None:
                epoch_metrics = {
                    "train/epoch_loss": avg_loss,
                    "train/epoch_perplexity": math.exp(avg_loss) if avg_loss > 0 else float('inf'),
                    "train/epoch": trainer.current_epoch + 1,
                }
                log_step = getattr(trainer, 'my_optimizer_step', trainer.global_step)
                self._log_metrics(epoch_metrics, log_step)
            
            if hasattr(trainer, 'my_accumulation_loss_sum'):
                trainer.my_accumulation_loss_sum = 0.0
                trainer.my_accumulation_loss_count = 0
    
    def on_train_end(self, trainer, pl_module):
        """Training end cleanup"""
        if trainer.is_global_zero and self.logger is not None:
            if self.config.report_to.lower() == "tensorboard":
                self.logger.close()
                print("TensorBoard logger closed")
            elif self.config.report_to.lower() == "swanlab":
                print("SwanLab logs saved")
        self._finish_saving(trainer)

