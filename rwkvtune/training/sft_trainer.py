"""
SFT (Supervised Fine-Tuning) Trainer - Following trl-main design
"""
import os
import time
import torch
import lightning as pl
from lightning import Trainer
from pathlib import Path
from typing import Optional, Union, Any
from torch.utils.data import DataLoader

from rwkvtune.training.sft_config import SFTConfig
from rwkvtune.training.lightning_module import RWKV7LightningModule
from rwkvtune.training.lightning_module_infctx import RWKV7InfctxLightningModule
from rwkvtune.data.order import sampler_for
from rwkvtune.training.callbacks import TrainingCallback
from rwkvtune.peft.peft_model import merged_state_dict
from rwkvtune.training.resume import NothingToResume, load_run_weights, weights_file
from rwkvtune.models.rwkv7.operators import load_wkv_operator
from rwkvtune.models.rwkv7.packed import packing

# torch.compile configuration
# Following RWKV-PEFT: do not set allow_unspec_int_on_nn_module
# Benefits:
#   1. @torch.compile compatible with DeepSpeed checkpoint
#   2. Gradient checkpoint works properly (saves memory)
#   3. Some recompilation warnings (normal, can be ignored)



# HuggingFace Dataset support
try:
    from datasets import Dataset as HFDataset, IterableDataset as HFIterableDataset
    _has_datasets = True
except ImportError:
    _has_datasets = False
    HFDataset = None
    HFIterableDataset = None


class SFTTrainer:
    """

    SFT (Supervised Fine-Tuning) Trainer - Following trl-main and GRPO design
    
    Features:
    1. Supports two initialization methods: new API (model param) and old API (config)
    2. User handles data preprocessing, passes processed HuggingFace Dataset
    3. Automatically loads model architecture from model_config
    4. Supports chat format, instruction tuning, and various SFT scenarios
    
    Example 1 - New API (recommended, consistent with GRPOTrainer):
        ```python
        from rwkvtune.training import SFTConfig, SFTTrainer
        from rwkvtune import AutoModel, AutoTokenizer
        from datasets import Dataset
        
        # Create config
        config = SFTConfig(
            ctx_len=2048,
            micro_bsz=4,
            epoch_count=10,
        )
        
        # Create trainer (auto-loads model and tokenizer)
        trainer = SFTTrainer(
            model="/path/to/model",        # Model path
            args=config,                   # Config
            train_dataset=dataset,         # Dataset
            processing_class=tokenizer,    # Optional tokenizer
        )
        trainer.train()
        ```
    
    Example 2 - Old API (backward compatible):
        ```python
        from rwkvtune.training import SFTConfig, SFTTrainer
        
        # Create config
        config = SFTConfig(
            model_config="rwkv7-0.1b",
            load_model="/path/to/model.pth",
            ctx_len=2048,
            micro_bsz=4,
            epoch_count=10,
        )
        
        # Create trainer
        trainer = SFTTrainer(config=config, train_dataset=dataset)
        trainer.train()
        ```
    """
    
    @classmethod
    def for_vision(cls, base, tower=None, train_dataset=None, args=None, **vision_options):
        """Train from a complete vision directory or a text base plus a separate tower."""
        from rwkvtune.vision.checkpoint import vision_checkpoint
        from rwkvtune.vision.sft import build_vision_sft

        if train_dataset is None:
            raise ValueError("Provide train_dataset as image/question/answer rows or a Parquet file")
        if tower is None:
            checkpoint = vision_checkpoint(base)
            if checkpoint is None:
                raise ValueError("Provide a vision checkpoint directory or specify the separate vision tower")
            base, tower = checkpoint.base, checkpoint.tower
            vision_options = checkpoint.training_options() | vision_options
        if args is None:
            device = "gpu" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
            args = SFTConfig(accelerator=device, micro_bsz=1, grad_cp=0, lr_init=1e-5, lr_final=1e-5,
                             warmup_steps=0, weight_decay=0.01, grad_clip=0, save_optimizer_state=False)
        if args.seed >= 0:
            pl.seed_everything(args.seed)
        model, tokenizer, dataset = build_vision_sft(base, tower, train_dataset, args, **vision_options)
        return cls(model=model, args=args, train_dataset=dataset, processing_class=tokenizer)

    def __init__(
        self,
        model: Union[str, torch.nn.Module],
        args: Optional[SFTConfig] = None,
        train_dataset: Optional[Union[HFDataset, HFIterableDataset]] = None,
        processing_class: Optional[Any] = None,
        lora_config: Optional[dict] = None,
    ):
        """
        Args:
            model: Model (required). Can be:
                - String: Model path (dir or .pth), calls AutoModel.from_pretrained()
                - torch.nn.Module: Instantiated model object
            args: SFT training config
            train_dataset: HuggingFace Dataset (required, must contain input_ids and labels)
                - User handles data loading and preprocessing
                - Must contain tokenized input_ids and labels
                - labels with -100 indicate positions to ignore (usually prompt)
            processing_class: Tokenizer (optional)
            lora_config: LoRA config dict (optional), used when saving LoRA weights
        """
        
        if args is None:
            args = SFTConfig()
        self.config = args
        self.lora_config = lora_config
        
        # Validate dataset
        if train_dataset is None:
            raise ValueError(
                "train_dataset is required!\n"
                "Please use HuggingFace Dataset, e.g.:\n"
                "  from datasets import Dataset\n"
                "  dataset = Dataset.from_list([{'input_ids': [...], 'labels': [...]}, ...])\n"
                "  trainer = SFTTrainer(model=model, train_dataset=dataset)\n"
            )
        
        if not _has_datasets:
            raise ImportError(
                "datasets library required!\n"
                "Please run: pip install datasets"
            )
        
        if not isinstance(train_dataset, (HFDataset, HFIterableDataset)):
            raise TypeError(
                f"train_dataset must be HuggingFace Dataset, got {type(train_dataset)}\n"
                "Please use Dataset.from_list(samples) to create dataset."
            )
        
        # Validate required fields
        if 'input_ids' not in train_dataset.column_names:
            raise ValueError(
                f"train_dataset must contain 'input_ids' field!\n"
                f"Current fields: {train_dataset.column_names}\n"
                "Ensure each sample has 'input_ids' and 'labels' fields."
            )
        
        if 'labels' not in train_dataset.column_names:
            raise ValueError(
                f"train_dataset must contain 'labels' field!\n"
                f"Current fields: {train_dataset.column_names}\n"
                "For SFT, labels typically use -100 for prompt and real tokens for completion."
            )
        
        print(f"Using HuggingFace Dataset: {len(train_dataset)} samples")
        print(f"  Fields: {train_dataset.column_names}")
        
        self.dataset = train_dataset
        
        
        Path(self.config.proj_dir).mkdir(parents=True, exist_ok=True)
        
        
        if self.config.seed >= 0:
            pl.seed_everything(self.config.seed)
        
        # Setup model
        print("Initializing model...")
        self.model = self._setup_model(model)
        self.model_path = model if isinstance(model, str) else None
        from rwkvtune.models.multimodal import MultimodalRWKV7Model
        self.vision_model = isinstance(self.model, MultimodalRWKV7Model)
        self.vision_recipe = getattr(self.model, "vision_recipe", None)
        if getattr(self.config, "npu_host_loss_mean", False) and (not self.vision_model or self.vision_recipe is None):
            raise ValueError("npu_host_loss_mean requires a frozen-tower vision SFT recipe")
        if self.vision_model and self.config.train_type == "infctx":
            raise ValueError("Vision SFT requires standard RWKV training")
        
        # Load model config into self.config (for Lightning module)
        self._load_model_config_for_lightning()
        
        # Setup tokenizer
        print("Initializing tokenizer...")
        self.tokenizer = self._setup_tokenizer(processing_class)
        
        # Setup environment variables
        self._setup_environment()
        if self.config.accelerator == "npu" and (
            self.config.train_type != "normal" or self.config.devices != 1
            or self.config.strategy != "auto" or self.config.precision != "fp32"
        ):
            raise ValueError("Ascend SFT requires standard single-device training with strategy='auto' and precision='fp32'")
        
        # Create Lightning module
        print("Creating Lightning module...")
        
        # Select module based on training type
        if self.config.train_type == 'infctx':
            print(f"Using infinite context training mode (train_type={self.config.train_type})")
            print(f"  Sequence length: {self.config.ctx_len}, chunk size: {self.config.chunk_ctx}")
            print("Loading RWKV7 infinite context operator...")
            from rwkvtune.models.rwkv7.operators import load_cuda_operator_infctx
            load_cuda_operator_infctx()
            # infctx mode does not support direct model input
            # Build a fresh RWKV7Infctx inside the module, copy base weights from
            # the source model, then apply PEFT inside. Copying a PeftModel's
            # state_dict into a plain model would silently DROP LoRA weights and
            # degrade a LoRA run to full-param training (caught by rehearse).
            self.lightning_module = RWKV7InfctxLightningModule(
                self.config, model=model,
                lora_config=(self.lora_config if getattr(self.config, 'use_lora', False) else None),
            )
        else:
            print(f"Using standard training mode (train_type={self.config.train_type})")
            device_type = os.environ["RWKV_DEVICE"]
            print(f"Loading RWKV7 {device_type.upper()} standard training operator...")
            try:
                load_wkv_operator(device=device_type, for_inference=False,
                                  head_size=self.config.head_size_a)
            except Exception as e:
                # CPU-only machines cannot JIT the CUDA kernel; fall back so that
                # rehearsal/debug runs still work.
                print(f"[WARN] {device_type} operator load failed ({e}); using CPU operator")
                load_wkv_operator(device='cpu', for_inference=False,
                                  head_size=self.config.head_size_a)

            # Pass external model directly (supports LoRA)
            # Use the passed model directly instead of copying weights
            # This preserves LoRA frozen state and model structure
            if model is not None:
                print("Using passed model directly (preserving LoRA frozen state)...")
                if self.vision_model:
                    from rwkvtune.training.vision_lightning import RWKV7VisionLightningModule
                    self.lightning_module = RWKV7VisionLightningModule(self.config, model=self.model)
                    # peft 只解冻 LoRA 目标 —— 视觉投影器必须可训: 冻结随机投影器
                    # 虽然数学上仍可学(固定线性映射保信息), 但产物不含它, 推理不可复现
                    _vcore = self.lightning_module.model   # LoRA is applied in place (no PEFT wrapper)
                    if self.vision_recipe is None:
                        _vcore.projector.requires_grad_(True)
                    projector_params = sum(p.numel() for p in _vcore.projector.parameters() if p.requires_grad)
                    print(f"[vision] Trainable projector parameters: {projector_params:,}")
                else:
                    self.lightning_module = RWKV7LightningModule(self.config, model=self.model)
                print("Model loaded to Lightning module")
            else:
                self.lightning_module = RWKV7LightningModule(self.config)
        
        print(f"\nModel parameters: {sum(p.numel() for p in self.lightning_module.parameters()) / 1e6:.2f}M")
        print(f"Trainable parameters: {sum(p.numel() for p in self.lightning_module.parameters() if p.requires_grad) / 1e6:.2f}M")
        
        # Create Lightning Trainer
        self.trainer = self._create_trainer()
        
        print("SFTTrainer initialization complete\n")
    
    def _setup_model(self, model: Union[str, torch.nn.Module]) -> torch.nn.Module:
        """
        Setup model（follows trl-main design）
        
        Args:
            model: Model path or instantiated model
                - String: Model path (dir or .pth), calls AutoModel.from_pretrained()
                - torch.nn.Module: Instantiated model object
            
        Returns:
            model: Model object
        """
        from rwkvtune import AutoModel
        
        if isinstance(model, str):
            # String: model path (dir or file)
            print(f"Loading model from path: {model}")
            # Load to CPU to avoid extra GPU memory usage
            # Lightning/DeepSpeed will distribute to GPUs automatically
            model_obj = AutoModel.from_pretrained(model, device="cpu")
            print("Model loaded (CPU)")
            return model_obj
            
        elif isinstance(model, torch.nn.Module):
            # Instantiated model
            print(f"Using instantiated model: {type(model).__name__}")
            return model
        else:
            raise TypeError(
                f"Invalid model type: {type(model)}\n"
                f"Expected str (model path) or torch.nn.Module (model object)"
            )
    
    def _setup_tokenizer(self, processing_class: Optional[Any]):
        """
        Setup tokenizer（follows trl-main design）
        
        Args:
            processing_class: User-provided tokenizer (optional)
            
        Returns:
            tokenizer object
        """
        if processing_class is not None:
            # User provided tokenizer
            print(f"Using user-provided tokenizer: {type(processing_class).__name__}")
            return processing_class
        elif self.model_path is not None:
            # Auto-load tokenizer from model_path
            print(f"Loading tokenizer from model path: {self.model_path}")
            from rwkvtune import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            print("Tokenizer loaded")
            return tokenizer
        else:
            # Cannot auto-load tokenizer, require user to provide
            raise ValueError(
                "Cannot auto-load tokenizer. Please provide via:\n"
                "  1. Pass processing_class parameter：SFTTrainer(model=..., processing_class=tokenizer, ...)\n"
                "  2. Pass model path (string)：SFTTrainer(model='path/to/model', ...)\n"
                "     （Will auto-load tokenizer from that path）"
            )
    
    def _load_model_config_for_lightning(self):
        """
        Load model config for Lightning module（new API）
        
        Extract config from loaded model and fill into config
        Also pass training params to model config (bidirectional sync)
        """
        try:
            # Get config from model
            if hasattr(self.model, 'config'):
                model_config = self.model.config
                
                # ========== 1. Read architecture params from model config ==========
                # Fill required architecture params
                self.config.n_layer = model_config.n_layer
                self.config.n_embd = model_config.n_embd
                self.config.vocab_size = model_config.vocab_size
                self.config.head_size_a = model_config.head_size_a
                
                # LORA dimensions
                self.config.dim_att_lora = getattr(model_config, 'dim_att_lora', 32)
                self.config.dim_gate_lora = getattr(model_config, 'dim_gate_lora', 128)
                self.config.dim_mv_lora = getattr(model_config, 'dim_mv_lora', 32)
                
                # Derived params
                self.config.dim_att = self.config.n_embd
                # All released World/G1 checkpoints use a 4x FFN (official train.py
                # defaults to 3.5x only for brand-new pretraining). Default to 4x so
                # released checkpoints load; pass dim_ffn explicitly to override.
                self.config.dim_ffn = self.config.n_embd * 4
                
                # ========== 2. Pass training params to model config ==========
                # Model forward checks these params
                # If not passed, model uses defaults, training params won't take effect
                
                # Gradient checkpoint (to reduce activation memory)
                model_config.grad_cp = self.config.grad_cp
                model_config.grad_cp_layers = self.config.grad_cp_layers
                
                # Context length (may differ from pretraining)
                model_config.ctx_len = self.config.ctx_len
                
                print("Config loaded from model")
                print(f"  Architecture: {self.config.n_layer}layers, {self.config.n_embd}dims, {self.config.vocab_size}vocab")
                print(f"  LORA dims: att={self.config.dim_att_lora}, gate={self.config.dim_gate_lora}, mv={self.config.dim_mv_lora}")
                print(f"  Training params: grad_cp={self.config.grad_cp}, ctx_len={self.config.ctx_len}")
            else:
                raise ValueError("Model has no config attribute, cannot load config")
                
        except Exception as e:
            print("Error: Cannot load config from model")
            print(f"   {str(e)}")
            raise
    
    def _setup_environment(self):
        """Setup environment variables"""
        config = self.config
        
        # Set device type based on accelerator
        device_type = 'cuda' if config.accelerator == 'gpu' and torch.cuda.is_available() else 'cpu'
        
        if config.accelerator == 'cpu':
            print("\n" + "⚠️ " * 20)
            print("Using CPU training mode (not optimized, slow performance)")
            print(f"Recommended config: n_layer≤6, n_embd≤512, ctx_len≤512, micro_bsz≤2")
            print(f"Current config: n_layer={config.n_layer}, n_embd={config.n_embd}, ctx_len={config.ctx_len}")
            print("⚠️ " * 20 + "\n")
        elif config.accelerator == 'mps':
            print("Using MPS with the portable PyTorch RWKV7 operator")
        elif config.accelerator == "npu":
            from rwkvtune.training.ascend import ascend_device

            ascend_device()
            device_type = "npu"
        
        os.environ["RWKV_MY_TESTING"] = config.my_testing
        os.environ["RWKV_CTXLEN"] = str(config.ctx_len)
        os.environ["RWKV_HEAD_SIZE_A"] = str(config.head_size_a)
        os.environ["RWKV_FLOAT_MODE"] = config.precision
        os.environ["RWKV_JIT_ON"] = "0"
        os.environ["WKV"] = device_type
        os.environ["RWKV_DEVICE"] = device_type
        os.environ["FUSED_KERNEL"] = "0"
        os.environ["RWKV_TRAIN_TYPE"] = "none"
        
        # CUDA optimizations (GPU mode only)
        if device_type == 'cuda' and not getattr(torch.version, "hip", None):
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.enabled = True
            if config.precision in ["bf16", "fp16"]:
                torch.backends.cudnn.allow_tf32 = True
                torch.backends.cuda.matmul.allow_tf32 = True
            else:
                torch.backends.cudnn.allow_tf32 = False
                torch.backends.cuda.matmul.allow_tf32 = False
    
    def _create_trainer(self) -> Trainer:
        """Create Lightning Trainer"""
        config = self.config
        
        # Adjust config based on accelerator type
        accelerator = config.accelerator if config.accelerator in ['cpu', 'gpu', 'mps', 'npu'] else 'gpu'
        
        # Precision settings
        precision = config.precision
        if accelerator in ('cpu', 'mps'):
            if precision in ["bf16", "fp16"]:
                print(f"Using fp32 for {accelerator.upper()} training")
                precision = 32
            elif precision == "fp32":
                precision = 32
        else:
            if precision == "fp32":
                precision = 32
            elif precision == "fp16":
                precision = 16
            # Keep bf16 as string
        
        # Strategy settings
        strategy = config.strategy
        if accelerator in ('cpu', 'mps'):
            strategy = 'auto'
            devices = 1
        else:
            devices = config.devices
            # 🔧 CRITICAL FIX: Pass string directly to Lightning, do not manually create DeepSpeedStrategy
            # Following RWKV-PEFT train.py line 253: pass directly 'deepspeed_stage_2'
            # Lightning uses correct default DeepSpeed config (no offload optimizer)
            # 
            # Previous error: manually creating DeepSpeedStrategy with offload_optimizer=(devices>1)
            #    Caused optimizer state offload on multi-GPU:
            #    - Uneven memory (GPU4: 48GB, GPU5: 27GB, 21GB diff!)
            #    - Slow training (0.59 vs 0.96 it/s)
            #    - Loss not converging
            # 
            # Fix: pass string directly, Lightning auto-config (offload_optimizer=False)
            #    - Balanced memory (<2GB diff between GPUs)
            #    - Fast (~0.96 it/s)
            #    - Fully aligned with RWKV-PEFT!
            pass  # Keep strategy as string, no extra processing
        
        # Create callback（pass tokenizer, model_path and lora_config for saving）
        callbacks = [TrainingCallback(
            config=config, 
            tokenizer=getattr(self, 'tokenizer', None),
            model_path=getattr(self, 'model_path', None),
            lora_config=getattr(self, 'lora_config', None),
        )]
        
        # Config logger（SwanLab using official Lightning integration）
        pl_logger = False
        if config.report_to and config.report_to.lower() == "swanlab":
            try:
                from swanlab.integration.pytorch_lightning import SwanLabLogger
                run_name = config.run_name if config.run_name else f"rwkv7-{time.strftime('%Y%m%d-%H%M%S')}"
                pl_logger = SwanLabLogger(
                    project="rwkvtune",
                    experiment_name=run_name,
                    config=vars(config),
                )
                print(f"SwanLab Logger created: {run_name}")
            except ImportError:
                print("swanlab not installed: pip install swanlab")
            except Exception as e:
                print(f"SwanLab initialization failed: {e}")
        
        # Create trainer kwargs（following RWKV-PEFT best practices）
        if accelerator == "npu":
            from lightning.pytorch.strategies import SingleDeviceStrategy
            from rwkvtune.training.ascend import AscendAccelerator, ascend_device

            accelerator = AscendAccelerator()
            strategy = SingleDeviceStrategy(device=ascend_device())
        trainer_kwargs = dict(
            accelerator=accelerator,
            strategy=strategy,
            devices=devices,
            num_nodes=1,
            precision=precision,
            max_epochs=config.epoch_count,
            max_steps=getattr(config, "max_steps", -1),
            accumulate_grad_batches=config.accumulate_grad_batches,
            # infctx uses manual optimization and clips gradients itself inside
            # training_step; Lightning forbids Trainer-level clipping there.
            gradient_clip_val=(config.grad_clip if config.train_type != 'infctx' else None),
            callbacks=callbacks,
            enable_checkpointing=False,
            logger=pl_logger,
            num_sanity_val_steps=0,
            # Log frequency（from config）
            log_every_n_steps=config.log_every_n_steps if pl_logger else int(1e20),
            # Disable validation check following RWKV-PEFT
            check_val_every_n_epoch=int(1e20),  # Avoid unnecessary validation
            # Disable ModelSummary for DeepSpeed Stage 3 compatibility
            enable_model_summary=False,
            # Progress bar enabled with SwanLabLogger
            # （）
            enable_progress_bar=True,
        )
        
        # epoch_steps meaning（following RWKV-PEFT trainer.py line 52）
        # epoch_steps is total physical batches across all GPUs
        # RWKV-PEFT formula: total_optimizer_steps = epoch_steps / devices / accumulate_grad_batches
        # Each GPU trains: epoch_steps / devices physical batches
        # Lightning limit_train_batches is batches per GPU
        #
        # When epoch_steps=None, do not set limit_train_batches
        # Lightning uses distributed sampler automatically(use_distributed_sampler=True, default), 
        # Distributes dataset evenly across GPUs, each GPU processes len(dataset) // devices samples
        if config.epoch_steps is not None:
            # User specified epoch_steps（total physical batches across all GPUs）
            # Calculate batches per GPU
            batches_per_device = config.epoch_steps // config.devices
            trainer_kwargs['limit_train_batches'] = batches_per_device
            print(f"Total steps per epoch (all GPUs): {config.epoch_steps}")
            print(f"Batches per GPU: {batches_per_device}")
            print(f"Optimizer updates per epoch: {batches_per_device // config.accumulate_grad_batches}")
        # else: do not set limit_train_batches, use full dataset（Lightning shards automatically）
        
        trainer = Trainer(**trainer_kwargs)
        
        return trainer
    
    def _collate_fn(self, batch):
        """
        DataLoader collate function
        
        Convert HuggingFace Dataset list format to tensor
        Handle variable length sequences: pad to longest in batch, max ctx_len, length multiple of 16
        """
        import torch
        
        IGNORE_INDEX = -100
        pad_token_id = 0  # RWKV tokenizer uses 0 as padding token
        CHUNK_LEN = 16  # RWKV7 WKV operator requires sequence length multiple of 16
        
        # Calculate max length: max ctx_len, multiple of 16
        max_len = (self.config.ctx_len // CHUNK_LEN) * CHUNK_LEN
        completion_pairs = None
        sft_rows = len(batch)
        if self.vision_recipe and self.vision_recipe.get("counterpart_mode") == "completion":
            from rwkvtune.vision.processing import append_counterpart_examples

            batch, completion_pairs = append_counterpart_examples(batch)
        
        # Extract input_ids and labels, convert to tensor
        input_ids = [torch.as_tensor(item['input_ids'], dtype=torch.long) for item in batch]
        labels = [torch.as_tensor(item['labels'], dtype=torch.long) for item in batch]
        if self.vision_model:
            for i, (ids, lab) in enumerate(zip(input_ids, labels)):
                if ids.ndim != 1 or ids.shape != lab.shape or len(ids) > max_len or not (lab != IGNORE_INDEX).any():
                    raise ValueError(f"Vision batch row {i} must fit the context and contain shifted supervision")
        
        # First truncate to max_len (prevent oversized samples)
        input_ids = [ids[:max_len] for ids in input_ids]
        labels = [lab[:max_len] for lab in labels]
        
        # Calculate longest sequence in batch
        batch_max_len = max(len(ids) for ids in input_ids) if input_ids else 0
        
        # Limit padding max length: max_len, multiple of 16
        pad_max_len = min(batch_max_len, max_len)
        
        # Round up to multiple of 16 (RWKV7 requirement)
        if pad_max_len % CHUNK_LEN != 0:
            pad_max_len = ((pad_max_len // CHUNK_LEN) + 1) * CHUNK_LEN
            
        # Ensure not exceeding max_len (truncate if rounded up)
        # Note: may truncate last few tokens, minor impact with large max_len
        if pad_max_len > max_len:
            pad_max_len = max_len
        
        # Padding helper function
        # Note: pad_sequence only pads to batch max length。
        # If pad_max_len > batch_max_len (due to rounding), pad_sequence is insufficient。
        # Therefore we need manual padding。
        def pad_to_len(t, length, value):
            if len(t) >= length:
                return t[:length]
            else:
                return torch.cat([t, torch.full((length - len(t),), value, dtype=t.dtype)], dim=0)
        
        lengths = [len(ids) for ids in input_ids]
        input_ids = [pad_to_len(ids, pad_max_len, pad_token_id) for ids in input_ids]
        labels = [pad_to_len(lab, pad_max_len, IGNORE_INDEX) for lab in labels]
        
        # Convert to Tensor
        input_ids = torch.stack(input_ids)
        labels = torch.stack(labels)

        out_batch = {"input_ids": input_ids, "labels": labels}
        if not self.vision_model and packing(self.model):
            out_batch["lengths"] = lengths

        if self.vision_model:
            from rwkvtune.vision.processing import collate_vision_fields, counterpart_indices, first_answer_difference

            encoder = self.model.vision_encoder
            out_batch.update(collate_vision_fields(batch, input_ids, self.model.image_token_id,
                                                   encoder.embed_dim, getattr(encoder, "spatial_merge_size", None)))
            # Counted here on the host, so the model need not read the count back from the device every step.
            out_batch["image_token_count"] = int((input_ids == self.model.image_token_id).sum())
            if completion_pairs is not None:
                out_batch["completion_pairs"] = torch.tensor(completion_pairs, dtype=torch.long).reshape(-1, 4)
                out_batch["sft_rows"] = sft_rows
            elif self.vision_recipe and self.vision_recipe.get("counterpart_weight", 0):
                pairs = counterpart_indices(batch)
                targets = [row[row != IGNORE_INDEX].tolist() for row in labels]
                out_batch["counterparts"] = torch.tensor(pairs, dtype=torch.long).reshape(-1, 2)
                out_batch["counterpart_offsets"] = torch.tensor(
                    [first_answer_difference(targets[a], targets[b]) for a, b in pairs], dtype=torch.long)
            if self.vision_recipe and self.vision_recipe.get("reference_margin_weight", 0):
                references = [(i, row["reference_alternative"], row["reference_margin"])
                              for i, row in enumerate(batch[:sft_rows]) if row.get("reference_margin") is not None]
                indices, alternatives, targets = zip(*references, strict=True) if references else ([], [], [])
                out_batch["reference_rows"] = torch.tensor(indices, dtype=torch.long)
                out_batch["reference_alternatives"] = torch.tensor(alternatives, dtype=torch.long)
                out_batch["reference_targets"] = torch.tensor(targets, dtype=torch.float32)
            return out_batch

        # 多模态透传: pixel_values(逐样本 [t_i,3,H,W] 沿帧维拼接) + grid_thw 逐行
        if any("pixel_values" in item for item in batch):
            pixel_chunks, grid_rows = [], []
            for item in batch:
                if "pixel_values" not in item:
                    continue
                pc = item["pixel_values"]
                if not torch.is_tensor(pc):
                    pc = torch.tensor(pc, dtype=torch.float32)  # HF/Arrow 存 list
                pixel_chunks.append(pc)
                g = item["grid_thw"]
                if not torch.is_tensor(g):
                    g = torch.tensor(g, dtype=torch.long)
                if g.ndim == 1:
                    g = g.unsqueeze(0)
                grid_rows.append(g)
            pixel_values = torch.cat(pixel_chunks, dim=0)  # [Σt, 3, H, W]
            grid_thw = torch.cat(grid_rows, dim=0)         # [Σn_img, 3]
            out_batch["pixel_values"] = pixel_values
            out_batch["grid_thw"] = grid_thw
        return out_batch

    def train(self):
        """Start training"""
        if getattr(self.config, "npu_chunked_wkv", False):
            from rwkvtune.training.ascend import chunked_wkv_fit

            with chunked_wkv_fit(self.model):
                return self._train()
        return self._train()

    def _train(self):
        print("\n" + "="*80)
        print("Starting SFT training")
        print("="*80 + "\n")
        
        # Create DataLoader (aligned with RWKV-PEFT)
        # 
        if not getattr(self.config, 'dataloader_shuffle', True):
            print("✓ DataLoader shuffle: False (using pre-shuffled/sorted data order)")
        data = self.dataset
        if getattr(self.config, "read_arrow_features_directly", False):
            from rwkvtune.vision.processing import ArrowVisionRows

            data = ArrowVisionRows(data)
            print("Reading cached vision features directly from Arrow")
        shuffle = getattr(self.config, 'dataloader_shuffle', True)
        dataloader = DataLoader(
            data,
            batch_size=self.config.micro_bsz,
            shuffle=shuffle,
            # Not to shuffle: a sampler that Lightning leaves in its place. (With several processes it replaced the
            # loader's own by one that shuffles, and the rows were read in another order every epoch.)
            sampler=sampler_for(data, shuffle),
            num_workers=self.config.num_workers,  # RWKV-PEFT uses 1, avoids uneven memory
            persistent_workers=False,  # RWKV-PEFT config: False
            pin_memory=True if self.config.accelerator == 'gpu' else False,
            drop_last=self.vision_recipe is None,
            collate_fn=self._collate_fn,  # Add collate function
        )

        if self.vision_recipe is not None:
            from rwkvtune.vision.sft import parked_tower

            checkpoint = self.config.resume_from_checkpoint
            if checkpoint and Path(checkpoint).is_dir():
                checkpoint = str(Path(checkpoint) / "trainer_state.ckpt")
            # Recipe batches carry cached tower features: the frozen tower stays on the host during the fit.
            with parked_tower(self.lightning_module.model):
                self.trainer.fit(self.lightning_module, dataloader, ckpt_path=checkpoint)
            return
        
        # Handle resume training (Dummy Forward strategy)
        if self.config.resume_from_checkpoint:
            ckpt_path = self.config.resume_from_checkpoint
            
            # Must be a directory
            if not os.path.isdir(ckpt_path):
                raise ValueError(f"❌ Error: resume_from_checkpoint must be a directory: {ckpt_path}")

            # Case 1: Points directly to checkpoint directory (e.g. output/rwkv7-batch480), contains trainer_state.ckpt
            if os.path.exists(os.path.join(ckpt_path, 'trainer_state.ckpt')):
                ckpt_path = os.path.join(ckpt_path, 'trainer_state.ckpt')
                print(f"📂 Detected checkpoint directory, loading: {ckpt_path}")
            
            # Case 2: Points to parent directory with multiple checkpoints (e.g. output/)
            else:
                # 1. Find subdirs containing trainer_state.ckpt (new format)
                subdirs = [d for d in os.listdir(ckpt_path) if os.path.isdir(os.path.join(ckpt_path, d))]
                valid_subdirs = []
                for d in subdirs:
                    if os.path.exists(os.path.join(ckpt_path, d, 'trainer_state.ckpt')):
                        valid_subdirs.append(d)
                
                if valid_subdirs:
                    # Sort subdirs by modification time
                    valid_subdirs.sort(key=lambda x: os.path.getmtime(os.path.join(ckpt_path, x)), reverse=True)
                    latest_subdir = valid_subdirs[0]
                    ckpt_path = os.path.join(ckpt_path, latest_subdir, 'trainer_state.ckpt')
                    print(f"📂 Detected new format checkpoint dir, selecting latest: {ckpt_path}")
                
                else:
                    # 2. Look for .ckpt files (old format compatibility)
                    ckpt_files = [f for f in os.listdir(ckpt_path) if f.endswith('.ckpt')]
                    
                    if ckpt_files:
                        # Prefer last.ckpt
                        if 'last.ckpt' in ckpt_files:
                            ckpt_path = os.path.join(ckpt_path, 'last.ckpt')
                        else:
                            # Sort by modification time
                            ckpt_files.sort(key=lambda x: os.path.getmtime(os.path.join(ckpt_path, x)), reverse=True)
                            ckpt_path = os.path.join(ckpt_path, ckpt_files[0])
                        print(f"📂 Detected old format .ckpt file, selecting latest: {ckpt_path}")
                    
                    # 3. If no .ckpt, look for adapter_model.bin (LoRA)
                    elif os.path.exists(os.path.join(ckpt_path, 'adapter_model.bin')):
                        ckpt_path = os.path.join(ckpt_path, 'adapter_model.bin')
                        print(f"📂 Detected directory, selecting LoRA weights: {ckpt_path}")
                    
                    # 4. Otherwise assume directory is DeepSpeed checkpoint
                    else:
                        print(f"📂 Detected directory without .ckpt/bin, assuming DeepSpeed checkpoint: {ckpt_path}")

            print(f"\n🔄 Preparing to resume from checkpoint: {ckpt_path}")
            
            try:
                # 1. Load checkpoint metadata (CPU)
                # Note: PyTorch 2.6+ defaults weights_only=True, which does not support custom classes (like SFTConfig)
                # Therefore we explicitly set weights_only=False
                metadata_path = ckpt_path
                if os.path.isdir(ckpt_path):
                    # DeepSpeed Stage 2/3: Lightning ckpt is usually a directory, metadata in *_model_states.pt
                    candidates = [
                        os.path.join(ckpt_path, 'checkpoint', 'mp_rank_00_model_states.pt'),
                    ]
                    for candidate in candidates:
                        if os.path.isfile(candidate):
                            metadata_path = candidate
                            break

                    if metadata_path == ckpt_path:
                        # Fallback: scan directory for *_model_states.pt
                        for root, _, files in os.walk(ckpt_path):
                            for filename in files:
                                if filename.endswith('_model_states.pt'):
                                    metadata_path = os.path.join(root, filename)
                                    break
                            if metadata_path != ckpt_path:
                                break

                    try:
                        rank = int(os.environ.get('RANK', os.environ.get('LOCAL_RANK', '0')))
                    except Exception:
                        rank = 0
                    if rank == 0:
                        print(f"   [DEBUG] DeepSpeed checkpoint dir, metadata load path: {metadata_path}")

                if os.path.isdir(metadata_path):
                    raise NothingToResume(ckpt_path)
                checkpoint = torch.load(metadata_path, map_location='cpu', weights_only=False)

                # 2.1 Read old checkpoint config (for elastic resume)
                saved_devices = checkpoint.get('devices', None)
                saved_micro_bsz = checkpoint.get('micro_bsz', None)
                saved_accum = checkpoint.get('accumulate_grad_batches', None)

                # 2.1.1 Backward compat: old checkpoint may not have saved devices。
                # For DeepSpeed checkpoint (dir), try to infer saved world size from mp_rank_XX_model_states.pt。
                if saved_devices is None:
                    try:
                        # metadata_path is usually: <ds_ckpt_root>/checkpoint/mp_rank_00_model_states.pt
                        # Therefore ds_ckpt_root = dirname(dirname(metadata_path))
                        ds_checkpoint_root = os.path.dirname(os.path.dirname(metadata_path))
                        ds_state_dir = os.path.join(ds_checkpoint_root, 'checkpoint')
                        if os.path.isdir(ds_state_dir):
                            mp_files = [
                                f for f in os.listdir(ds_state_dir)
                                if f.startswith('mp_rank_') and f.endswith('_model_states.pt')
                            ]
                            if mp_files:
                                saved_devices = len(mp_files)
                    except Exception:
                        pass
                
                # 2. Get processed sample count
                if 'samples_seen' in checkpoint:
                    samples_seen = checkpoint['samples_seen']
                    print(f"   Processed samples (samples_seen): {samples_seen}")
                else:
                    # Fallback: estimate from global_step (assuming config unchanged)
                    # Note: estimate may be wrong if config changed
                    print("⚠️  Checkpoint missing 'samples_seen', Estimating from global_step...")
                    global_step = checkpoint.get('global_step', 0)
                    # Assuming config unchanged (strong assumption)
                    samples_seen = global_step * self.config.micro_bsz * self.config.devices * self.config.accumulate_grad_batches
                    print(f"   Estimated samples: {samples_seen} (based on current config)")

                # 3. Calculate steps to skip with current config
                # samples_per_step = micro_bsz * devices * accumulate_grad_batches
                samples_per_step = self.config.micro_bsz * self.config.devices * self.config.accumulate_grad_batches
                target_global_step = samples_seen // samples_per_step
                
                print(f"   Samples per step: {samples_per_step}")
                print(f"   Target skip steps (target_global_step): {target_global_step}")
                
                # 4. Setup model state
                self.lightning_module.set_skip_steps(target_global_step)
                self.lightning_module.samples_seen_at_resume = samples_seen

                # 4.1 Elastic resume (world size change) handling
                # DeepSpeed ZeRO2/3 optimizer state is sharded by world size。
                # If devices change on resume, forcing optimizer state restore often causes DeepSpeed internal state inconsistency
                # （e.g. backward stage IndexError / bucket mismatch）。
                # Therefore:
                # - devices unchanged: allow optimizer state restore (delayed load)
                # - devices changed: elastic mode, restore weights only, skip optimizer state
                elastic_mode = (saved_devices is not None and int(saved_devices) != int(self.config.devices))
                if elastic_mode:
                    print(
                        f"⚠️  [Elastic Resume] Detected devices change: saved_devices={saved_devices} -> current_devices={self.config.devices}. "
                        f"Will skip DeepSpeed optimizer state restore (weights only + Dummy Forward for data alignment)。"
                    )
                    self.lightning_module.set_disable_optimizer_resume(True)
                else:
                    self.lightning_module.set_disable_optimizer_resume(False)

                # Lazy load optimizer (if elastic_mode=True, LightningModule ignores this path)
                self.lightning_module.set_resume_checkpoint_path(ckpt_path)
                
                # 5. Load model weights (state_dict)
                # Note: We manually load weights instead of letting Trainer load, 
                # Because we start Dummy Forward from global_step=0
                print("   Loading model weights...")
                # Check if DeepSpeed checkpoint (directory)
                if os.path.isdir(ckpt_path):
                    # Our checkpoint structure：
                    #   rwkv7-batchXX/
                    #     trainer_state.ckpt        (Lightning/DeepSpeed training state)
                    #     model.pth                 (rank0 exported loadable weights)
                    #     adapter_model.bin         (what a LoRA run trains)
                    # DeepSpeed restores the weights together with its optimizer state, which it cannot do once the number
                    # of devices has changed: the weights then come from the file beside its directory.
                    folder = os.path.dirname(ckpt_path) if ckpt_path.endswith('trainer_state.ckpt') else ckpt_path
                    weights = weights_file(folder, self.lightning_module)
                    if weights:
                        load_run_weights(self.lightning_module, weights, weights)
                        self.lightning_module.set_resume_model_weights_path(weights)
                        print(f"✅ Model weights loaded (from {weights})")
                    elif elastic_mode:
                        raise FileNotFoundError(
                            f"Cannot resume from {ckpt_path} on another number of devices: there is no model.pth or "
                            f"adapter_model.bin in {folder} to take the weights from"
                        )
                    else:
                        self.lightning_module.resume_weights_too = True
                        print(f"   No weights file in {folder}: DeepSpeed restores the weights with its optimizer state")
                else:
                    # Standard .ckpt file or .bin weights file
                    if 'state_dict' in checkpoint:
                        state_dict = checkpoint['state_dict']
                    else:
                        # Assuming pure weights file (e.g. adapter_model.bin)
                        print("⚠️  Checkpoint missing 'state_dict', Assuming file is state_dict itself (LoRA weights only)")
                        state_dict = checkpoint
                    
                    # The names are the module's ("model.xxx", a Lightning checkpoint) or the model's (an adapter file)
                    load_run_weights(self.lightning_module, state_dict, ckpt_path)
                    print("✅ Model weights loaded")

            except NothingToResume:
                print(f"📂 No checkpoint in {ckpt_path}: training starts from the beginning")

        # Start training
        self.trainer.fit(self.lightning_module, dataloader)
        
        print("\n" + "="*80)
        print("Training complete！")
        print("="*80)
    
    def save_model(self, output_dir: Optional[str] = None, *, complete_vision: bool = False):
        """
        Save model (supports LoRA mode)
        
        Args:
            output_dir: Output directory. If None, uses config.proj_dir
            complete_vision: Include the frozen vision and RWKV components in a new final directory.
        """
        from rwkvtune.training.model_save_utils import save_checkpoint_with_lora_support
        
        if output_dir is None:
            output_dir = self.config.proj_dir

        if self.vision_recipe is not None:
            if self.trainer.is_global_zero:
                if complete_vision:
                    from rwkvtune.vision.checkpoint import save_vision_checkpoint

                    return save_vision_checkpoint(self.lightning_module.model, Path(output_dir) / "final",
                                                  self.vision_recipe)
                return self.lightning_module.save_adapter(Path(output_dir) / "final")
            return None

        if complete_vision:
            raise ValueError("complete_vision requires a vision SFT model")
        
        use_lora = getattr(self.config, 'use_lora', False)
        lora_save_mode = getattr(self.config, 'lora_save_mode', 'lora_only')
        
        print(f"\n💾 Saving final model to: {output_dir}")
        if use_lora:
            print(f"  LoRA mode: {lora_save_mode}")
        
        # Use LoRA-compatible save function
        try:
            save_checkpoint_with_lora_support(
                lightning_module=self.lightning_module,
                save_directory=output_dir,
                checkpoint_name="final",
                tokenizer=getattr(self, 'tokenizer', None),
                model_path=getattr(self, 'model_path', None),
                use_lora=use_lora,
                lora_save_mode=lora_save_mode,
                lora_config=getattr(self, 'lora_config', None),
            )
        except Exception as e:
            # If saving full model fails, fall back to saving weights only
            print(f"⚠️  Failed to save full model: {e}")
            print(f"   Falling back to saving weights only...")
            
            os.makedirs(output_dir, exist_ok=True)
            state_dict = {
                (k[len("model."):] if k.startswith("model.") else k): v
                for k, v in merged_state_dict(self.lightning_module).items()
            }
            
            save_path = os.path.join(output_dir, "final_model.pth")
            torch.save(state_dict, save_path)
            print(f"✓ Weights saved: {save_path}")
