# RWKVTune

An easy-to-use, extensible training toolkit for RWKV language models. Inspired by HuggingFace [trl](https://github.com/huggingface/trl), RWKVTune brings the same familiar Trainer-style API to the RWKV ecosystem -- if you've used `trl`, you'll feel right at home.

[![PyPI version](https://badge.fury.io/py/rwkvtune.svg)](https://badge.fury.io/py/rwkvtune)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

> **[中文文档 (Chinese Documentation)](README_zh.md)**

## Why RWKVTune?

- **trl-style API**: Same `Config + Trainer + Dataset` workflow you already know. Define a config, pass a model and dataset to a Trainer, and call `.train()` -- that's it.
- **Minimal boilerplate**: Go from raw model weights to a trained model in under 20 lines of Python. Shell script wrappers for common workflows are included.
- **RWKV-native**: Purpose-built for RWKV-7 architecture with optimized inference kernels, chunked prefill, and RWKV-specific LoRA targets.
- **Full pipeline coverage**: Pre-training, SFT, GRPO (RLHF), LoRA merging, model hub creation, and generation testing -- all in one package.

## Features

- **Three Training Paradigms** (trl-compatible Trainer API)
  - `PretrainTrainer`: Continue pre-training from existing models
  - `SFTTrainer`: Supervised Fine-Tuning for instruction following
  - `GRPOTrainer`: Group Relative Policy Optimization for RLHF

- **Efficient Training**
  - Multi-GPU training with DeepSpeed ZeRO Stage 2/3
  - Gradient checkpointing for memory efficiency
  - Mixed precision training (bf16 / fp16 / fp32)
  - Gradient accumulation

- **Parameter-Efficient Fine-Tuning (PEFT)**
  - LoRA with customizable target modules
  - One-command LoRA weight merging

- **Advanced Capabilities**
  - Infinite context training via chunked BPTT
  - HuggingFace Datasets integration
  - Checkpoint resume and elastic training
  - Multiple GRPO loss functions: DAPO / DR-GRPO / BNPO / GRPO
  - Completion post-processing hook for custom rollout filtering
  - Rollout data saving for analysis and debugging
  - Logging integration: SwanLab / WandB / TensorBoard

- **CLI Tools**
  - `rwkvtune-merge-lora`: Merge LoRA adapters into base model
  - `rwkvtune-create-hub`: Create standard model directory

## Installation

### From PyPI (Recommended)

```bash
pip install rwkvtune
```

### From Source

```bash
git clone https://github.com/aierwiki/rwkvtune.git
cd rwkvtune
pip install -e .
```

### With DeepSpeed Support

```bash
pip install rwkvtune[deepspeed]
```

### A Compiler for the GPU Kernels

The GPU kernels are compiled when a machine uses them for the first time, a minute or two in all; this takes `g++` and CUDA's `nvcc`. On a machine without a CUDA toolkit pip can install the compiler, beside the CUDA libraries that PyTorch brought along, and rwkvtune finds it there:

```bash
pip install "cuda-toolkit[nvcc]"
```

On AMD cards the same kernels are built with ROCm's `hipcc`: install a ROCm build of PyTorch first; `cuda-toolkit` is not needed. The recurrence has its own code for them (models with head size 64), tested on a Radeon PRO W7900D (RDNA 3) with ROCm 10.0.

### Development Installation

```bash
pip install rwkvtune[dev]
```

### Ascend NPU

Install the [matching PyTorch, TorchNPU, and CANN releases](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md) for your host. Select Ascend with `SFTConfig(accelerator="npu", devices=1, precision="fp32", strategy="auto")`. This config runs standard SFT on `npu:0` with the PyTorch RWKV-7 recurrence and optimizer.

Set `npu_chunked_wkv=True` in the same config to use the 16-token chunked WKV recurrence during training. In an OpenI 910B2 comparison with 192 visual tokens and a 256-token context, 160 projector updates took 304 seconds. The trainer restores the model's previous operator setting when the fit exits.

## Model Preparation

Before training, convert RWKV model weights into the RWKVTune standard hub-style directory.

### Option 1: Convert with rwkvtune-create-hub

```bash
rwkvtune-create-hub \
    --output-dir models/rwkv7-0.1b \
    --model-file /path/to/rwkv7-0.1b.pth \
    --config-name rwkv7-0.1b
```

The resulting directory layout:

```
models/rwkv7-0.1b/
  config.json
  model.pth
  tokenizer_config.json
  vocab.txt
  generation_config.json
```

### Option 2: Download from ModelScope

```python
from modelscope import snapshot_download
model_dir = snapshot_download('aierwiki/rwkv7-g1d-0.1b')
```

## Quick Start

### Supervised Fine-Tuning (SFT)

```python
from rwkvtune import AutoModel, AutoTokenizer
from rwkvtune.training import SFTConfig, SFTTrainer
from datasets import Dataset

# Load model and tokenizer
model = AutoModel.from_pretrained("/path/to/model")
tokenizer = AutoTokenizer.from_pretrained("/path/to/model")

# Prepare dataset (must contain 'input_ids' and 'labels' fields)
def prepare_data(example):
    prompt = f"User: {example['instruction']}\n\nAssistant: "
    completion = example['output']
    prompt_ids = tokenizer.encode(prompt)
    completion_ids = tokenizer.encode(completion)
    input_ids = prompt_ids + completion_ids
    labels = [-100] * len(prompt_ids) + completion_ids
    return {"input_ids": input_ids, "labels": labels}

dataset = Dataset.from_list([...]).map(prepare_data)

# Configure training
config = SFTConfig(
    ctx_len=2048,
    micro_bsz=4,
    epoch_count=3,
    lr_init=2e-5,
    lr_final=1e-6,
    precision="bf16",
)

# Create trainer and start training
trainer = SFTTrainer(
    model=model,
    args=config,
    train_dataset=dataset,
    processing_class=tokenizer,
)
trainer.train()
```

### Vision SFT

Install `pip install -e '.[vision]'`. `SFTTrainer.for_vision()` accepts rows with ordered `images`, a `question`, and an `answer`, or a Parquet file with those columns. It trains a projector over frozen RWKV7 and Qwen3.5 components, with optional word-embedding alignment and LoRA. `save_model()` exports a portable `adapter.pt` with its `adapter.json` recipe. See the [vision training example](README_zh.md#多图视觉-sft).

A complete vision directory uses `config.json` with `model_type: rwkv7_vision` and `format_version: 1`. Its `text_model`, `vision_tower`, and `adapter` fields point to relative paths. The directory contains the frozen RWKV model and tokenizer, the vision tower and processor, and the projector and LoRA weights with `adapter.json`. Pass the directory to `AutoModel.from_pretrained()` and `AutoTokenizer.from_pretrained()`, or resume the vision recipe with `SFTTrainer.for_vision(base="./vision-model", train_dataset="train.parquet", args=config)`. After training, `trainer.save_model("./export", complete_vision=True)` writes the complete checkpoint under `./export/final`.

Pass `feature_cache_file` to write precomputed image features in Arrow batches and memory-map them during training. The file must be new and its parent directory must exist. Set `feature_cache_dtype="float16"` to store the existing half-precision feature values in half precision on disk. The default storage type is `float32`. Set `clear_image_cache_after_arrow_batch=True` to bound the in-memory image cache during the write. Images reused across write batches will be encoded again. Both options require `feature_cache_file`.

Pass `init_adapter` and `freeze_lora=True` to train the projector while preserving the loaded LoRA tensors. Each training row must include images, and the export retains both the new projector and the original LoRA tensors.

Set `counterpart_weight` above zero to add a loss for paired evidence. Give both rows the same `counterpart_id` and question, and supply different ordered evidence with the same number of images. The loss compares the two answers at the first differing target token, allowing a shared beginning in structured replies. Keep each pair in the same micro-batch on one device with `dataloader_shuffle=False`. Leave the ID empty as `None` for unpaired examples.

Use `counterpart_mode="per_image_token"` to apply `softplus(1 − margin)` to each image's gold-versus-alternative logit margin at the first differing token. For structured judgments, put the verdict before the observations to target the verdict token. This mode uses the existing forward pass and keeps the generation cross-entropy.

A `counterpart_id` can also contain four rows in one micro-batch. Order them as question 1 with inputs A and B, then question 2 with the same inputs A and B. The first and fourth answers must match, as must the second and third, with distinct answers for the two diagonals. The loss compares answers along both axes using the same forward pass.

Use `counterpart_mode="completion"` to compare the mean token log probability of each full answer, including its end marker. The trainer scores each answer with the other image evidence for its own question, using cached features. It applies cross-entropy to the original rows and a ranking loss across the two answers and two sets of evidence. This mode adds one scored row per paired example to the forward pass. Adapter metadata and trainer state record the mode.

For replay, `reference_margin_weight` can add a smooth L1 loss to retain an earlier checkpoint's answer margin. On a replay row, set `reference_margin` to `{"alternative": " B", "value": 0.75}` when the row's answer is `" A"` and the earlier model's logit for `" A"` minus its logit for `" B"` was `0.75`. Use the exact same prompt and image evidence for the earlier score. Both answers must be distinct single tokens. Negative target margins are valid. This uses the existing forward pass and can be combined with counterpart loss. Leave `reference_margin` off rows without a replay target.

A row may set a positive integer `vision_pool_grid` for all its images. Rows without an override use the global `pool_grid`. Counterpart rows share a pooling budget. The adapter records the training schedule for optimizer resume and retains the global inference default.

An image dictionary can include a `region` list such as `[0.25, 0.5, 0.5, 0.75]`. Coordinates are normalized left, top, right, bottom bounds over the original pixels. The encoder sees the whole image. The selected region retains the merged tokens that overlap the box, and `pool_grid` applies to those tokens. Different regions of the same image can be paired evidence.

`projector_lr_scale` and `lora_lr_scale` multiply the SFT learning rate for the projector and LoRA parameter groups. Their defaults are 1.0 and 0.2. The training recipe saves both values and checks them when resuming optimizer state.

Pass `mps_chunked_wkv=True` to opt into the experimental chunked training operator with `accelerator="mps"`. Adapter metadata records the training choice, and adapters load in the standard format on other devices.

Set a row's optional `answer_prefix` to a fixed string already supplied by the inference caller. The trainer encodes it after the assistant prompt as context and starts supervision at `answer`. Paired rows share the same prefix.

### SFT with LoRA

```python
from rwkvtune import AutoModel
from rwkvtune.peft import LoraConfig, get_peft_model
from rwkvtune.training import SFTConfig, SFTTrainer

model = AutoModel.from_pretrained("/path/to/model")

# Apply LoRA
lora_config = LoraConfig(
    r=64,
    lora_alpha=128,
    lora_dropout=0.0,
)
model = get_peft_model(model, lora_config)

config = SFTConfig(
    ctx_len=2048,
    micro_bsz=4,
    epoch_count=3,
)

trainer = SFTTrainer(
    model=model,
    args=config,
    train_dataset=dataset,
)
trainer.train()
```

### Vision reader: training from scratch, or going on from a complete model

`rwkvtune.vision.reader` trains a reader for a frozen RWKV-7 that reads the question before it looks at the image: the weights of the RWKV and of the Qwen3.5 vision tower stay as they are, and without an image the output is bit-identical to the original model's. Install with `pip install -e '.[vision]'`.

The data are Parquet files with at least three columns: `image` (the bytes of an image file), `question` and `answer`. Optional: `images` (several images of one message, a list of bytes), `turns` (later questions about the same image, JSON of `[[question, answer], ...]`), `think` (the reasoning before the answer), `kind` (`mc` for multiple choice: the options are shuffled in training), `system` (a system message; rows that teach function calls have the list of the functions in it), `history` (the conversation before the images' message, JSON of `[[question, answer], ...]`, text only). An answer longer than `--max-answer-chars` (2,000) is cut there, and the end of such a row is not taught as the end of an answer.

```bash
# go on from the directory of a complete model: its RWKV weights, vision tower, reader weights and input format; options given here win
python -m rwkvtune.vision.reader.train --init ./reader-model --data 'my_data/*.parquet' --out runs/mine \
    --steps 2000 --batch 16 --lr 2e-5 --ema 0.99 --grad-ckpt

# from scratch
python -m rwkvtune.vision.reader.train --rwkv rwkv7-g1m-1.5b.pth --qwen Qwen3.5-0.8B/ --data 'data/*.parquet@2,more/*.parquet' \
    --out runs/r1 --steps 40000 --lora-rank 128 --prefix 16 --boundary --ema 0.999 --grad-ckpt

# export a complete directory, which rwkvserve loads; --rwkv and --qwen may also be another directory's text_model/model.pth and vision_tower/
python -m rwkvtune.vision.reader.export --ckpt runs/mine/last.pt --rwkv ./reader-model/text_model/model.pth \
    --qwen ./reader-model/vision_tower --out ./my-model
```

`glob@N` is a sampling weight, `--resume` goes on from `<out>/last.pt`, and several GPUs run the same command under `torchrun`. Asking about an image in Python:

```python
from PIL import Image
from rwkvtune.vision.reader.export import load_model

model = load_model('./reader-model')
sample = {'image': Image.open('photo.jpg').convert('RGB'), 'question': 'How many people are there?'}
print(model.generate([sample], max_new=64)[0])                 # think=True: the reasoning first, the answer is returned
```

### GRPO Training

```python
from rwkvtune import AutoModel, AutoTokenizer
from rwkvtune.training import GRPOConfig, GRPOTrainer
from rwkvtune.peft import LoraConfig
from datasets import Dataset

# Define reward function
def reward_func(prompts, completions, **kwargs):
    rewards = []
    for completion in completions:
        rewards.append(1.0 if "correct" in completion else 0.0)
    return rewards

# Prepare dataset (must contain 'prompt' and 'input_ids' fields)
dataset = Dataset.from_list([
    {"prompt": "What is 2+2?", "input_ids": [...]},
])

# Configure GRPO
config = GRPOConfig(
    micro_bsz=1,
    num_generations=8,
    max_prompt_length=2048,
    max_completion_length=512,
    steps_per_generation=8,
    temperature=1.0,
    top_p=0.95,
    lr_init=1e-6,
    lr_final=1e-7,
    accumulate_grad_batches=8,
    loss_type="dapo",
    beta=0.04,
    save_rollout_steps=16,
)

# LoRA config
lora_config = LoraConfig(r=64, lora_alpha=128)

# Create trainer
trainer = GRPOTrainer(
    model="/path/to/model",
    reward_funcs=reward_func,
    args=config,
    train_dataset=dataset,
    peft_config=lora_config,
)
trainer.train()
```

### Continue Pre-training

```python
from rwkvtune import AutoModel
from rwkvtune.training import PretrainConfig, PretrainTrainer
from datasets import Dataset

# Prepare dataset (must contain 'input_ids' and 'labels' fields)
dataset = Dataset.from_list([
    {"input_ids": [...], "labels": [...]},
])

config = PretrainConfig(
    ctx_len=4096,
    micro_bsz=8,
    epoch_count=1,
    lr_init=3e-4,
)

trainer = PretrainTrainer(
    model="/path/to/model",
    args=config,
    train_dataset=dataset,
)
trainer.train()
```

The trainer trains the model it is given, from the weights that model has. To pretrain from random initial values, give it a model made with `AutoModel.from_config(config)`.

## CLI Tools

### rwkvtune-create-hub -- Create Standard Model Directory

Convert raw RWKV `.pth` weight files into a HuggingFace-style model directory that can be loaded with `AutoModel.from_pretrained()`.

Loading checks the weights: a tensor of the model that the files lack is an error that names it. A part that is meant to start from its initial values is named by the caller: `AutoModel.from_pretrained(path, allow_missing=("head.",))`.

```bash
rwkvtune-create-hub \
    --output-dir models/rwkv7-0.1b \
    --model-file /path/to/rwkv7-0.1b.pth \
    --config-name rwkv7-0.1b
```

Key arguments:

| Argument | Description |
|----------|-------------|
| `--output-dir` | Output directory (required) |
| `--model-file` | Path to model weight file (required) |
| `--config-name` | Predefined model config name (required), see table below |
| `--ctx-len` | Override default context length |
| `--chat-template` | Chat template file path (.jinja format) |
| `--link-weights` | Create symlink instead of copying weights (saves disk space) |
| `--save-format` | Weight save format: pth (default) / safetensors |
| `--overwrite` | Overwrite existing directory |
| `--verbose` | Show verbose output |

Available model configs:

| config-name | Layers | Dim | Params |
|-------------|--------|-----|--------|
| rwkv7-0.1b | 12 | 768 | 0.1B |
| rwkv7-0.4b | 24 | 1024 | 0.4B |
| rwkv7-1.5b | 24 | 2048 | 1.5B |
| rwkv7-2.9b | 32 | 2560 | 2.9B |
| rwkv7-7.2b | 32 | 4096 | 7.2B |
| rwkv7-13.3b | - | - | 13.3B |

### rwkvtune-merge-lora -- Merge LoRA Weights

After training, merge LoRA adapter weights into the base model to produce a standalone model.

An adapter holds the LoRA matrices and the tensors that were trained along with them (`modules_to_save`: the LayerNorms by default). One written before 2026-12-23 holds the LoRA matrices only, and reading it says so: with the base model it is not quite the model that was trained. A tensor of an adapter that is not the base model's, or has another shape, is an error that names it.

```bash
rwkvtune-merge-lora \
    --base-model models/rwkv7-g1d-0.1b \
    --lora-model output_sft/rwkv7-epoch3 \
    --output models/rwkv7-g1d-0.1b-merged
```

Key arguments:

| Argument | Description |
|----------|-------------|
| `--base-model`, `-b` | Base model directory (required) |
| `--lora-model`, `-l` | LoRA model directory containing adapter_model.bin (required) |
| `--output`, `-o` | Output directory for merged model (required) |
| `--device` | Device for merging: cuda / cpu (default: cpu) |
| `--precision` | Weight precision: fp32 / fp16 / bf16 (default: bf16) |
| `--save-format` | Output format: pth (default) / safetensors |

After merging, the tool automatically:
- Merges LoRA adapters into base weights
- Updates config.json (syncs eos_token_id, etc.)
- Copies tokenizer files (prefers LoRA model's version)
- Creates merge_info.json with merge metadata

## Example Scripts

The `examples/` directory provides ready-to-use training scripts:

| Script | Description |
|--------|-------------|
| `run_sft_single_gpu.sh` | Single-GPU SFT training with LoRA support |
| `run_grpo_single_gpu.sh` | Single-GPU GRPO training |
| `run_sft_grpo_single_gpu.sh` | SFT + GRPO combined pipeline |
| `run_test_generation.sh` | Model generation testing |
| `train_sft_single_gpu.py` | SFT training Python script |
| `train_grpo_single_gpu.py` | GRPO training Python script |
| `test_generation.py` | Generation test Python script |

### Usage

```bash
cd examples/

# SFT training
MODEL_PATH=/path/to/model DATA_FILE=data/train.jsonl ./run_sft_single_gpu.sh

# GRPO training
./run_grpo_single_gpu.sh

# Test generation
./run_test_generation.sh
```

Shell scripts are configured via environment variables at the top of each file, which can also be overridden from the command line:

```bash
MODEL_PATH=models/rwkv7-0.4b CTX_LEN=4096 MICRO_BSZ=4 ./run_sft_single_gpu.sh
```

## Multi-GPU Training

RWKVTune supports multi-GPU training via PyTorch Lightning:

```python
config = SFTConfig(
    devices=4,                          # Number of GPUs
    strategy="deepspeed_stage_2",       # DeepSpeed ZeRO Stage 2
    precision="bf16",
)
```

## Configuration Reference

### SFTConfig / PretrainConfig

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `ctx_len` | int | 2048 | Context length |
| `micro_bsz` | int | 4 | Batch size per GPU |
| `epoch_count` | int | 10 | Number of training epochs |
| `epoch_steps` | int | None | Steps per epoch limit (None = full dataset) |
| `epoch_save` | int | 1 | Save interval by epoch |
| `save_every_n_batches` | int | 0 | Save interval by batch (0 = disabled) |
| `save_total_limit` | int | 2 | Max checkpoints to keep |
| `background_save` | bool | False | Write checkpoints in a thread (also pretraining): training waits for the copies to host memory only, which needs room for one checkpoint. Older checkpoints go once the new one is whole. DeepSpeed writes its own files and is not affected |
| `robust_loss` | str | None | `huber:0.05` or `gce:0.5`: bound the loss of target tokens the model finds nearly impossible (wrong or ambiguous labels), also pretraining and `--robust-loss` of the vision reader. None = cross-entropy |
| `lr_init` | float | 3e-4 | Initial learning rate |
| `lr_final` | float | 1e-5 | Final learning rate |
| `warmup_steps` | int | 50 | Warmup steps |
| `weight_decay` | float | 0.0 (SFT) / 0.01 (Pretrain) | Weight decay |
| `accumulate_grad_batches` | int | 1 | Gradient accumulation steps |
| `grad_cp` | int | 1 | Gradient checkpointing (0 = off, 1 = on) |
| `grad_cp_layers` | int | -1 | With `grad_cp=1`: recompute only the first N blocks and keep the activations of the rest (-1 = all). As small as memory allows is fastest; results are identical |
| `grad_clip` | float | 1.0 | Gradient clipping threshold |
| `devices` | int | 1 | Number of GPUs |
| `precision` | str | bf16 | Training precision |
| `strategy` | str | auto | Training strategy (auto / ddp / deepspeed_stage_2 / deepspeed_stage_3) |
| `train_type` | str | normal | Training mode (normal / infctx) |
| `resume_from_checkpoint` | str | None | Checkpoint path for resuming. A checkpoint that cannot be read or does not fit the model is an error; a directory that holds no checkpoint yet starts the run from the beginning |
| `dataloader_shuffle` | bool | True | Shuffle the rows every epoch. False reads them in the order they are in, with several processes as well (DDP, DeepSpeed): each process takes every n-th row |
| `report_to` | str | "" | Logging backend (swanlab / tensorboard / empty string) |

**Fused kernels (CUDA and ROCm, bf16, opt-in by environment variable):** same outputs, faster; anything they do not cover
keeps the eager code.

| Variable | Effect |
|----------|--------|
| `RWKVTUNE_FUSED_MIX=1` | The six token shifts of time mix in one kernel. The gradients of the six mixing vectors are summed over positions in a fixed order (each tile of 16 rows, then the tiles in turn), not in eager's: the same bits every run, also with `RWKVTUNE_FUSED_BLOCK` and `RWKVTUNE_PACKED`, which use this kernel's backward |
| `RWKVTUNE_FUSED_CMIX=1` | Channel mix's token shift in one kernel, its squared ReLU inside the value projection's autograd node: one tensor of `dim_ffn` channels less to keep per layer when the value map trains or carries an adapter |
| `RWKVTUNE_FUSED_RELU2=1` | Channel mix's squared ReLU in one kernel (part of `RWKVTUNE_FUSED_CMIX`) |
| `RWKVTUNE_FUSED_TMIX=1` | Time mix between its linear maps as one autograd node, bit-identical including all gradients. About 30% less activation memory: spend it on a smaller `grad_cp_layers` or a larger batch. `RWKVTUNE_FUSED_TMIX_KEEP=1` gives part of that memory back for speed |
| `RWKVTUNE_FUSED_BLOCK=1` | A whole block as one autograd node launched from C++, bit-identical (only the sums over positions in the gradients of the six mixing vectors run in another order, as with `RWKVTUNE_FUSED_MIX`). Half the CPU time to launch a block, so a fast GPU no longer waits for Python, and about a quarter of the eager activation memory. Covers frozen and training weights and LoRA on the linear maps. Set the switches above as well: they serve wherever this one does not apply, and `RWKVTUNE_FUSED_TMIX_KEEP=1` trades memory for speed here too |
| `RWKVTUNE_PACKED=1` | Batches of samples of different lengths without their padding (`models/rwkv7/packed.py`): only the positions that exist are computed and kept, in SFT, pretraining and the vision reader; image-position adapters gain even without padding, because their positions lie side by side. The one switch here that is not bit-identical: matrix products of another shape round differently (measured against fp32 gradients the error is the same). The L2 term on the logits then covers real positions only. A batch of full sequences is computed as before. Uses the one-call block above, whether or not its own switch is set |

### GRPOConfig

**Core GRPO parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `num_generations` | int | 8 | Completions per prompt (G) |
| `num_iterations` | int | 1 | Training iterations per batch |
| `steps_per_generation` | int | 1 | Training steps per rollout |
| `micro_bsz` | int | 1 | Prompts per GPU per batch |

**Generation parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `max_prompt_length` | int | 512 | Max prompt length (tokens) |
| `max_completion_length` | int | 256 | Max completion length (tokens) |
| `temperature` | float | 1.0 | Sampling temperature |
| `top_p` | float | 1.0 | Nucleus sampling threshold |
| `top_k` | int | 0 | Top-K sampling (0 = disabled) |
| `repetition_penalty` | float | 1.0 | Repetition penalty (>1 to suppress) |

**Loss and optimization:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `loss_type` | str | dapo | Loss type: dapo / dr_grpo / bnpo / grpo |
| `epsilon` | float | 0.2 | PPO clip lower bound |
| `epsilon_high` | float | None | PPO clip upper bound (None = same as epsilon) |
| `scale_rewards` | str | group | Advantage normalization: group / batch / none |
| `advantage_clip` | float | None | Clamp advantages to [-clip, +clip] |
| `low_reward_threshold` | float | None | Low-quality group suppression threshold |
| `low_reward_scale` | float | 0.01 | Advantage scale factor for low-quality groups |

**KL divergence penalty:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `beta` | float | 0.0 | KL penalty coefficient (0 = disabled) |
| `kl_approximator` | str | schulman | KL approximation method |

**Reward functions:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `reward_weights` | List[float] | None | Weights for multiple reward functions |

**Checkpointing and logging:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `save_every_n_batches` | int | 0 | Save interval by batch (0 = disabled) |
| `save_total_limit` | int | 2 | Max checkpoints to keep |
| `save_rollout_steps` | int | 0 | Rollout data save interval (0 = disabled) |
| `save_rollout_path` | str | None | Rollout data save directory |
| `report_to` | str | None | Logging backend: swanlab / wandb |

**RWKV generation optimization:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `prefill_chunk_size` | int | 2048 | Chunked prefill size |
| `max_prefill_batch_size` | int | -1 | Max prefill batch size (-1 = unlimited) |
| `max_decode_batch_size` | int | -1 | Max decode batch size (-1 = unlimited) |
| `logprob_batch_size` | int | None | Log-prob computation chunk size (memory optimization) |

### LoraConfig

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `r` | int | 64 | LoRA rank |
| `lora_alpha` | int | 128 | LoRA alpha |
| `lora_dropout` | float | 0.0 | LoRA dropout |
| `target_modules` | list | auto | Modules to apply LoRA to |

## Advanced Features

### Infinite Context Training

Train on ultra-long sequences via chunked processing and truncated BPTT:

```python
config = SFTConfig(
    train_type="infctx",
    ctx_len=32768,
    chunk_ctx=512,
    truncated_bptt=True,
    grad_cp=1,
)
```

### GRPO Completion Post-Processing Hook

Insert custom post-processing logic after rollout generation and before reward computation (e.g., truncating at stop words, appending EOS):

```python
import torch

def my_postprocessor(prompts, completions, completion_ids, masks, tokenizer, **extra_fields):
    # 1. Text-level processing (truncation, cleanup, etc.)
    new_completions = [process(text) for text in completions]

    # 2. Re-encode into token IDs and rebuild masks
    B_G, C = completion_ids.shape
    new_ids = torch.zeros(B_G, C, dtype=completion_ids.dtype, device=completion_ids.device)
    new_masks = torch.zeros(B_G, C, dtype=masks.dtype, device=completion_ids.device)
    for i, text in enumerate(new_completions):
        token_ids = tokenizer.encode(text)
        n = min(len(token_ids), C)
        new_ids[i, :n] = torch.tensor(token_ids[:n], dtype=completion_ids.dtype)
        new_masks[i, :n] = True

    return {"completions": new_completions, "completion_ids": new_ids, "masks": new_masks}

trainer = GRPOTrainer(
    model="/path/to/model",
    reward_funcs=reward_func,
    args=config,
    train_dataset=dataset,
    completion_postprocess_fn=my_postprocessor,
)
```

Post-processing function contract:
- Input: prompts (list of prompt texts), completions (list of generated texts), completion_ids (token ID tensor [B*G, C]), masks (bool mask tensor [B*G, C]), tokenizer, and any extra dataset fields
- Output: a dict with keys `completions`, `completion_ids`, and `masks`
- After text modification, re-encode via `tokenizer.encode()` to produce new completion_ids -- the old token IDs may no longer match the modified text
- Returned tensors must keep the same [B*G, C] shape; pad with 0 if shorter, truncate if longer

### Multiple Reward Functions

GRPOTrainer supports combining multiple reward functions with weights:

```python
def format_reward(prompts, completions, **kwargs):
    return [1.0 if is_well_formatted(c) else 0.0 for c in completions]

def quality_reward(prompts, completions, **kwargs):
    return [score_quality(c) for c in completions]

trainer = GRPOTrainer(
    model="/path/to/model",
    reward_funcs=[format_reward, quality_reward],
    args=GRPOConfig(reward_weights=[0.5, 1.0]),
    train_dataset=dataset,
)
```

### Rollout Data Saving

Save prompt, completion, and reward data from each rollout for analysis and debugging:

```python
config = GRPOConfig(
    save_rollout_steps=16,
    save_rollout_path="output_grpo/rollouts",
)
```

## Typical Workflow

### Full Pipeline: SFT -> LoRA Merge -> GRPO

```bash
# 1. SFT training
cd examples/
./run_sft_single_gpu.sh

# 2. Merge LoRA weights
rwkvtune-merge-lora \
    --base-model models/rwkv7-g1d-0.1b \
    --lora-model output_sft/rwkv7-epoch3 \
    --output models/rwkv7-sft-merged

# 3. GRPO training (on top of the SFT model)
MODEL_PATH=models/rwkv7-sft-merged ./run_grpo_single_gpu.sh

# 4. Merge GRPO LoRA weights
rwkvtune-merge-lora \
    --base-model models/rwkv7-sft-merged \
    --lora-model output_grpo/rwkv7-batch512 \
    --output models/rwkv7-final

# 5. Test generation
./run_test_generation.sh
```

## Model Support

Currently supported architectures:
- RWKV-7 (all sizes: 0.1B, 0.4B, 1.5B, 2.9B, 7.2B, 13.3B)

## Requirements

- Python >= 3.8
- PyTorch >= 2.0.0
- Lightning >= 2.0.0
- transformers >= 4.30.0
- datasets >= 2.12.0
- CUDA (recommended for training)

## License

Apache License 2.0 -- see the [LICENSE](LICENSE) file for details.

## Citation

```bibtex
@software{rwkvtune,
  title = {RWKVTune: RWKV Model Training Toolkit},
  year = {2024},
  url = {https://github.com/aierwiki/rwkvtune}
}
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments

- [RWKV](https://github.com/BlinkDL/RWKV-LM) - The original RWKV implementation
- [RWKV-PEFT](https://github.com/JL-er/RWKV-PEFT) - Reference for PEFT implementation
- [trl](https://github.com/huggingface/trl) - API design inspiration
