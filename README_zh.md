# RWKVTune

RWKV 模型训练工具库 -- 借鉴 HuggingFace [trl](https://github.com/huggingface/trl) 的 Trainer API 设计，为 RWKV 生态提供简洁易用、可扩展的统一训练框架。

[![PyPI version](https://badge.fury.io/py/rwkvtune.svg)](https://badge.fury.io/py/rwkvtune)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

> **[English Documentation](README.md)**

## 为什么选择 RWKVTune?

- **trl 风格 API**: 采用与 trl 一致的 `Config + Trainer + Dataset` 工作流。定义配置、传入模型和数据集、调用 `.train()` 即可开始训练，用过 trl 的开发者可以零成本上手。
- **极简上手**: 不到 20 行 Python 代码即可完成从原始模型到训练完成的全流程。同时提供 Shell 脚本封装，改几个变量就能跑。
- **RWKV 原生优化**: 专为 RWKV-7 架构设计，内置优化推理内核、分块 Prefill、RWKV 专用 LoRA 目标模块等。
- **全流程覆盖**: 预训练、SFT、GRPO (RLHF)、LoRA 合并、模型目录创建、生成测试 -- 一个包搞定。

## 核心特性

- **三大训练范式** (trl 风格 Trainer API)
  - `PretrainTrainer`: 继续预训练
  - `SFTTrainer`: 监督微调
  - `GRPOTrainer`: GRPO 强化学习对齐

- **高效训练**
  - 多 GPU，DeepSpeed ZeRO Stage 2/3
  - 梯度检查点降低显存
  - 混合精度 (bf16 / fp16 / fp32)
  - 梯度累积

- **参数高效微调 (PEFT)**
  - LoRA 支持，可自定义目标模块
  - 一键合并 LoRA 权重

- **高级功能**
  - 无限上下文训练
  - HuggingFace Datasets 集成
  - 断点续训
  - 多种 GRPO 损失: DAPO / DR-GRPO / BNPO / GRPO
  - Rollout 后处理钩子
  - Rollout 数据保存
  - 日志: SwanLab / WandB / TensorBoard

- **CLI 工具**
  - `rwkvtune-merge-lora`: 合并 LoRA 权重
  - `rwkvtune-create-hub`: 创建标准模型目录

## 安装

```bash
pip install rwkvtune

# 源码安装
git clone https://github.com/aierwiki/rwkvtune.git
cd rwkvtune && pip install -e .

# DeepSpeed 支持
pip install rwkvtune[deepspeed]
```

GPU 算子在一台机器上第一次用到时现场编译，一共一两分钟，需要 `g++` 和 CUDA 的 `nvcc`。机器上没有 CUDA 工具包时，可以用 pip 装编译器，它和 PyTorch 自带的 CUDA 库放在一起，rwkvtune 会自己找到：

```bash
pip install "cuda-toolkit[nvcc]"
```

AMD 显卡上，同样的算子用 ROCm 的 `hipcc` 编译：先装好 ROCm 版 PyTorch 即可，不需要 `cuda-toolkit`。循环核为 AMD 单独写了一份（头大小为 64 的模型），在 Radeon PRO W7900D（RDNA 3）、ROCm 10.0 上测过。

## 模型准备

训练前将 RWKV 权重转换为标准 hub 目录。

### 使用 rwkvtune-create-hub

```bash
rwkvtune-create-hub \
    --output-dir models/rwkv7-0.1b \
    --model-file /path/to/rwkv7-0.1b.pth \
    --config-name rwkv7-0.1b
```

目录结构:

```
models/rwkv7-0.1b/
  config.json
  model.pth
  tokenizer_config.json
  vocab.txt
  generation_config.json
```

### 从 ModelScope 下载

```python
from modelscope import snapshot_download
model_dir = snapshot_download('aierwiki/rwkv7-g1d-0.1b')
```

## 快速上手

### 监督微调 (SFT)

```python
from rwkvtune import AutoModel, AutoTokenizer
from rwkvtune.training import SFTConfig, SFTTrainer
from datasets import Dataset

model = AutoModel.from_pretrained("/path/to/model")
tokenizer = AutoTokenizer.from_pretrained("/path/to/model")

def prepare_data(example):
    prompt = f"User: {example['instruction']}\n\nAssistant: "
    completion = example['output']
    prompt_ids = tokenizer.encode(prompt)
    completion_ids = tokenizer.encode(completion)
    input_ids = prompt_ids + completion_ids
    labels = [-100] * len(prompt_ids) + completion_ids
    return {"input_ids": input_ids, "labels": labels}

dataset = Dataset.from_list([...]).map(prepare_data)

config = SFTConfig(
    ctx_len=2048, micro_bsz=4, epoch_count=3,
    lr_init=2e-5, lr_final=1e-6, precision="bf16",
)

trainer = SFTTrainer(
    model=model, args=config,
    train_dataset=dataset, processing_class=tokenizer,
)
trainer.train()
```

### SFT + LoRA

```python
from rwkvtune import AutoModel
from rwkvtune.peft import LoraConfig, get_peft_model
from rwkvtune.training import SFTConfig, SFTTrainer

model = AutoModel.from_pretrained("/path/to/model")
lora_config = LoraConfig(r=64, lora_alpha=128, lora_dropout=0.0)
model = get_peft_model(model, lora_config)

config = SFTConfig(ctx_len=2048, micro_bsz=4, epoch_count=3)
trainer = SFTTrainer(model=model, args=config, train_dataset=dataset)
trainer.train()
```

### 多图视觉 SFT

安装 `pip install -e '.[vision]'`。训练数据每行包含有序 `images`、`question` 和 `answer`，支持 Parquet 或 Python 数据集。`images` 中可用本地图片路径、图片字节或 Pillow 图片。视觉塔目录包含 Qwen3.5 处理器、模型配置和提取后的 `tower.safetensors`。

```python
from rwkvtune import SFTConfig, SFTTrainer

config = SFTConfig(
    proj_dir="output_vision", accelerator="mps", precision="fp32",
    ctx_len=256, micro_bsz=1, epoch_count=3, max_steps=240,
    grad_cp=0, grad_clip=0, warmup_steps=0, lr_init=1e-5, lr_final=1e-5,
    weight_decay=0.01, save_optimizer_state=False,
)
trainer = SFTTrainer.for_vision(
    base="models/RWKV7-G1k-1.5B",
    tower="models/qwen3.5-0.8b",
    train_dataset="vision_train.parquet",
    args=config,
    anchor_dataset="vision_labels.parquet",  # 每行一张图和一个概念标签
    anchor_steps=300,
    pixel_tokens=64,
    pool_grid=1,
)
trainer.train()
adapter = trainer.save_model()  # output_vision/final/adapter.pt
```

默认冻结 RWKV 和视觉塔，训练线性投影器。`anchor_dataset` 启用官方 RWKV 词向量对齐，`init_adapter` 从已有 `adapter.pt` 接着训练。`pool_grid=2` 每图最多保留四个空间特征，`pool_grid=None` 保留全部视觉 token。可加 `lora_rank` 训练 RWKV LoRA，或配合 `freeze_projector=True` 保留已对齐的投影器。启用 LoRA 时可以混入纯文本行。

训练大量原生图位时，可以传入 `feature_cache_file="scratch/vision-features.arrow"`。入口按块写入一个新的 Arrow 文件，再以内存映射读取。`scratch` 目录须已存在。文件会在训练期间使用，训练结束后可删除。

`feature_cache_dtype="float16"` 可用半精度写入已经以半精度保存的塔特征，压缩视觉载荷。默认存储格式为 `float32`。`clear_image_cache_after_arrow_batch=True` 在每 32 行写入 Arrow 后释放内存里的整图、区域及完整网格缓存。跨写块重复出现的图像会再次编码，使用该选项前可先统计重复率。两个选项都用于显式指定 `feature_cache_file` 的训练。

从带 LoRA 的适配器只续训投影器时，传入 `init_adapter` 和 `freeze_lora=True`。每条训练数据都需要图像。导出权重包含更新后的投影器和逐值保留的 LoRA。

将 `counterpart_weight` 设为正数即可加入成对证据损失。两条记录使用相同的 `counterpart_id` 和问题、相同的图片数量及不同的有序图片证据。训练在两个答案首次出现不同 token 的共同位置比较分差，允许映射、列表等生成回复以同一段文字开始。使用单设备并设置 `dataloader_shuffle=False`，保证每对始终放在同一个微批，未配对行保留 `counterpart_id=None`。

`counterpart_mode="per_image_token"` 在首个分歧 token 上分别计算每张图的正确答案对另一答案的分差。每项用 `softplus(1 − 分差)` 惩罚，单张图答错时仍得到独立监督。结构化判定可把判词放在证据前，使正反判词成为首个分歧。这个模式复用原前向和生成交叉熵。

视觉回放可设置 `reference_margin_weight` 加入平滑 L1 损失，保留旧检查点的答案分差。若回放行的答案是 `" A"`，旧检查点在同一问题和图片上对 `" A"` 减去 `" B"` 的分数为 `0.75`，则在该行写入 `reference_margin={"alternative": " B", "value": 0.75}`。两个答案都必须是不同的单 token，目标分差可以为负。它复用当前前向，可与成对损失同时使用。其余行省略 `reference_margin`。

同一个 `counterpart_id` 也可在同一微批中包含四行。先将问题 1 分别搭配图像输入 A、B，再将问题 2 按原顺序搭配相同的 A、B。第一与第四行答案相同，第二与第三行答案相同，两组答案不同。损失复用同一前向结果，在换图和换问题的两个方向都比较答案分差。

设置 `counterpart_mode="completion"` 可比较整个答案和结束标记的平均 token 对数概率。训练器在同一题面下交换图像证据并复用缓存特征。原行继续计算交叉熵，两个答案与两份图像证据之间加入排序损失。每条配对记录会多一条前向评分输入。适配器元数据和训练状态会记录所用模式。

样本可以用正整数 `vision_pool_grid` 覆盖本行所有图片的池化边长。省略该字段时沿用全局 `pool_grid`。成对监督的各行需要相同的视觉预算。适配器会记录逐样本池化计划，续训时核对计划。部署默认值仍由全局 `pool_grid` 决定。

图片字典可包含 `region`，例如 `[0.25, 0.5, 0.5, 0.75]`。四个数依次是相对原始像素的左、上、右、下归一化坐标。视觉塔编码整图，保留与指定范围有重叠的合并 token，再按 `pool_grid` 池化。同一张图的不同区域可以组成配对证据。

`projector_lr_scale` 和 `lora_lr_scale` 分别乘在投影器与 LoRA 参数组的 SFT 学习率上，默认值分别为 1.0 和 0.2。训练配方保存两个倍率，恢复优化器状态时校验一致。

在 `accelerator="mps"` 的视觉 SFT 中可传入 `mps_chunked_wkv=True`，启用实验性的分块训练算子。适配器记录实际训练配置，可在其它设备上按原格式加载。

推理调用方已提供固定答案前缀时，可将它写入数据行的 `answer_prefix`。训练器把该字段放在助手提示之后作为上下文，监督从 `answer` 开始。同一配对的两行使用相同前缀。

导出目录同时保存 `adapter.pt` 和 `adapter.json`。开启 `save_optimizer_state=True` 后，可用 `resume_from_checkpoint` 指向阶段目录或其中的 `trainer_state.ckpt`，在原数据和配方上续训优化器。仅需沿用权重时使用 `init_adapter`。训练设备可选 `cpu`、`mps` 或 `gpu`。视觉配方使用标准上下文训练。

### 视觉读图器：从零训练，或从现成模型接着训练

`rwkvtune.vision.reader` 为冻结的 RWKV-7 训练一个“先读问题再看图”的读图器：RWKV 和 Qwen3.5 视觉塔的参数都不动，不带图时输出与原模型逐位相同。安装 `pip install -e '.[vision]'`。

数据是 Parquet，每行至少三列：`image`（图片文件的字节）、`question`、`answer`。可选列：`images`（一条消息里的多张图，字节列表）、`turns`（同一张图的后续问答，`[[问, 答], ...]` 的 JSON）、`think`（答案之前的思考）、`kind`（选择题写 `mc`，训练时会打乱选项）、`system`（系统消息；教函数调用的行把函数清单写在这里）、`history`（带图那条消息之前的对话，`[[问, 答], ...]` 的 JSON，只有文字）。答案超过 `--max-answer-chars`（2,000 字符）的部分会截掉，这样的行不会教模型“到此为止”。

```bash
# 从一个完整的模型目录接着训练：基座、视觉塔、读图器权重和输入格式都从目录里取，命令行写了的选项优先
python -m rwkvtune.vision.reader.train --init ./reader-model --data 'my_data/*.parquet' --out runs/mine \
    --steps 2000 --batch 16 --lr 2e-5 --ema 0.99 --grad-ckpt

# 从零训练
python -m rwkvtune.vision.reader.train --rwkv rwkv7-g1m-1.5b.pth --qwen Qwen3.5-0.8B/ --data 'data/*.parquet@2,more/*.parquet' \
    --out runs/r1 --steps 40000 --lora-rank 128 --prefix 16 --boundary --ema 0.999 --grad-ckpt

# 导出成完整目录，rwkvserve 直接加载；--rwkv 和 --qwen 也可以指向另一个完整目录里的 text_model/model.pth 和 vision_tower/
python -m rwkvtune.vision.reader.export --ckpt runs/mine/last.pt --rwkv ./reader-model/text_model/model.pth \
    --qwen ./reader-model/vision_tower --out ./my-model
```

`glob@N` 是抽样倍数；`--resume` 从 `<out>/last.pt` 接着训；多卡用 `torchrun` 启动同一条命令。在 Python 里读图作答：

```python
from PIL import Image
from rwkvtune.vision.reader.export import load_model

model = load_model('./reader-model')
sample = {'image': Image.open('photo.jpg').convert('RGB'), 'question': '图里有几个人？'}
print(model.generate([sample], max_new=64)[0])                 # think=True：先思考，返回最后的答案
```

### GRPO 训练

```python
from rwkvtune.training import GRPOConfig, GRPOTrainer
from rwkvtune.peft import LoraConfig
from datasets import Dataset

def reward_func(prompts, completions, **kwargs):
    return [1.0 if "correct" in c else 0.0 for c in completions]

dataset = Dataset.from_list([{"prompt": "What is 2+2?", "input_ids": [...]}])

config = GRPOConfig(
    micro_bsz=1, num_generations=8,
    max_prompt_length=2048, max_completion_length=512,
    steps_per_generation=8, temperature=1.0, top_p=0.95,
    lr_init=1e-6, lr_final=1e-7, accumulate_grad_batches=8,
    loss_type="dapo", beta=0.04, save_rollout_steps=16,
)

lora_config = LoraConfig(r=64, lora_alpha=128)
trainer = GRPOTrainer(
    model="/path/to/model", reward_funcs=reward_func,
    args=config, train_dataset=dataset, peft_config=lora_config,
)
trainer.train()
```

### 继续预训练

```python
from rwkvtune.training import PretrainConfig, PretrainTrainer
from datasets import Dataset

dataset = Dataset.from_list([{"input_ids": [...], "labels": [...]}])
config = PretrainConfig(ctx_len=4096, micro_bsz=8, epoch_count=1, lr_init=3e-4)
trainer = PretrainTrainer(model="/path/to/model", args=config, train_dataset=dataset)
trainer.train()
```

训练器训练的就是传入的模型，从它现有的权重开始。要从随机初始值预训练，传入 `AutoModel.from_config(config)` 建出的模型。

## CLI 工具

### rwkvtune-create-hub -- 创建标准模型目录

将 .pth 权重转为 HuggingFace 风格目录。

加载时会核对权重：模型需要、文件里却没有的张量会报错并列出名字。确实要从初始值开始的部分由调用方写明：`AutoModel.from_pretrained(path, allow_missing=("head.",))`。

```bash
rwkvtune-create-hub \
    --output-dir models/rwkv7-0.1b \
    --model-file /path/to/rwkv7-0.1b.pth \
    --config-name rwkv7-0.1b
```

| 参数 | 说明 |
|------|------|
| `--output-dir` | 输出目录(必需) |
| `--model-file` | 权重文件路径(必需) |
| `--config-name` | 配置名称(必需) |
| `--ctx-len` | 覆盖上下文长度 |
| `--chat-template` | 聊天模板(.jinja) |
| `--link-weights` | 符号链接(省空间) |
| `--save-format` | pth / safetensors |
| `--overwrite` | 覆盖已有目录 |

可用配置:

| config-name | 层数 | 维度 | 参数量 |
|-------------|------|------|--------|
| rwkv7-0.1b | 12 | 768 | 0.1B |
| rwkv7-0.4b | 24 | 1024 | 0.4B |
| rwkv7-1.5b | 24 | 2048 | 1.5B |
| rwkv7-2.9b | 32 | 2560 | 2.9B |
| rwkv7-7.2b | 32 | 4096 | 7.2B |
| rwkv7-13.3b | - | - | 13.3B |

### rwkvtune-merge-lora -- 合并 LoRA 权重

将 LoRA 适配器合并到基础模型。

适配器里有 LoRA 矩阵，也有跟着一起训练的张量（`modules_to_save`，默认是各个 LayerNorm）。2026-12-23 之前写出的适配器只有 LoRA 矩阵，读取时会提示：它加上基础模型，和训练好的模型并不完全一样。适配器里有基础模型没有的张量、或形状对不上时会报错并列出名字。

```bash
rwkvtune-merge-lora \
    --base-model models/rwkv7-g1d-0.1b \
    --lora-model output_sft/rwkv7-epoch3 \
    --output models/rwkv7-merged
```

| 参数 | 说明 |
|------|------|
| `--base-model`, `-b` | 基础模型目录(必需) |
| `--lora-model`, `-l` | LoRA 目录(必需) |
| `--output`, `-o` | 输出目录(必需) |
| `--device` | cuda / cpu(默认 cpu) |
| `--precision` | fp32/fp16/bf16(默认 bf16) |
| `--save-format` | pth / safetensors |

合并后自动: 合并权重、更新 config.json、复制分词器、生成 merge_info.json。

## 示例脚本

| 脚本 | 说明 |
|------|------|
| `run_sft_single_gpu.sh` | 单卡 SFT |
| `run_grpo_single_gpu.sh` | 单卡 GRPO |
| `run_sft_grpo_single_gpu.sh` | SFT+GRPO 流水线 |
| `run_test_generation.sh` | 生成测试 |
| `train_sft_single_gpu.py` | SFT Python |
| `train_grpo_single_gpu.py` | GRPO Python |
| `test_generation.py` | 生成测试 Python |

```bash
cd examples/
MODEL_PATH=/path/to/model ./run_sft_single_gpu.sh
./run_grpo_single_gpu.sh
./run_test_generation.sh
```

环境变量覆盖配置:

```bash
MODEL_PATH=models/rwkv7-0.4b CTX_LEN=4096 MICRO_BSZ=4 ./run_sft_single_gpu.sh
```

## 多 GPU 训练

```python
config = SFTConfig(devices=4, strategy="deepspeed_stage_2", precision="bf16")
```

## 配置参数

### SFTConfig / PretrainConfig

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `ctx_len` | int | 2048 | 上下文长度 |
| `micro_bsz` | int | 4 | 每 GPU 批次大小 |
| `epoch_count` | int | 10 | 训练轮数 |
| `epoch_steps` | int | None | 每轮步数限制 |
| `epoch_save` | int | 1 | epoch 保存间隔 |
| `save_every_n_batches` | int | 0 | batch 保存间隔 |
| `save_total_limit` | int | 2 | 最大 checkpoint 数 |
| `background_save` | bool | False | 由后台线程写 checkpoint（预训练同样可用）：训练只等拷到内存这一步，内存要放得下一份 checkpoint。新的写完整之后才删旧的。DeepSpeed 自己写盘，不受影响 |
| `robust_loss` | str | None | `huber:0.05` 或 `gce:0.5`：给模型认为几乎不可能的目标 token 的损失封顶（标注有错或有歧义时用），预训练同样可用，读图器训练用 `--robust-loss`。None = 交叉熵 |
| `lr_init` | float | 3e-4 | 初始学习率 |
| `lr_final` | float | 1e-5 | 最终学习率 |
| `warmup_steps` | int | 50 | 预热步数 |
| `weight_decay` | float | 0.0/0.01 | 权重衰减 |
| `accumulate_grad_batches` | int | 1 | 梯度累积 |
| `grad_cp` | int | 1 | 梯度检查点 |
| `grad_cp_layers` | int | -1 | `grad_cp=1` 时只重算前 N 层，其余层保留激活（-1 = 全部重算）；显存允许的前提下越小越快，结果完全相同 |
| `grad_clip` | float | 1.0 | 梯度裁剪 |
| `devices` | int | 1 | GPU 数量 |
| `precision` | str | bf16 | 训练精度 |
| `strategy` | str | auto | 训练策略 |
| `train_type` | str | normal | normal / infctx |
| `resume_from_checkpoint` | str | None | 续训路径。存档读不了或与模型对不上会报错；目录里还没有存档时从头开始训练 |
| `dataloader_shuffle` | bool | True | 每个 epoch 打乱数据。设为 False 时按数据原有的顺序读取，多进程训练（DDP、DeepSpeed）也一样：每个进程隔行各取一份 |
| `report_to` | str | "" | 日志工具 |

**融合内核（CUDA 和 ROCm，bf16，用环境变量打开）：** 输出相同，更快；覆盖不到的情况自动走原来的代码。

| 变量 | 作用 |
|------|------|
| `RWKVTUNE_FUSED_MIX=1` | time mix 的六路 token shift 合成一个内核。六个混合向量的梯度对位置求和按固定顺序（先每 16 行一段各自求和，再按段的顺序相加），和逐算子代码的顺序不同，但每次运行逐位相同；`RWKVTUNE_FUSED_BLOCK` 和 `RWKVTUNE_PACKED` 用的是这个内核的反传，也一样 |
| `RWKVTUNE_FUSED_CMIX=1` | channel mix 的 token shift 合成一个内核，relu 平方并进 value 投影的反传节点；value 参与训练或挂了适配器时，每层少留一份 `dim_ffn` 通道的激活 |
| `RWKVTUNE_FUSED_RELU2=1` | channel mix 的 relu 平方合成一个内核（已包含在 `RWKVTUNE_FUSED_CMIX` 里） |
| `RWKVTUNE_FUSED_TMIX=1` | time mix 各线性层之间的运算合成一个自动求导节点，输出和全部梯度逐位相同。激活显存少约三成：可以换成更小的 `grad_cp_layers` 或更大的批。`RWKVTUNE_FUSED_TMIX_KEEP=1` 用回一部分显存换速度 |
| `RWKVTUNE_FUSED_BLOCK=1` | 整个 block 合成一个自动求导节点，由 C++ 发核，结果逐位相同（只有六个混合向量的梯度对位置求和的顺序不同，和 `RWKVTUNE_FUSED_MIX` 一样）。发核的 CPU 时间减半，快卡不再等 Python；激活显存约为逐算子代码的四分之一。权重冻结或训练、线性层上挂 LoRA 都支持。上面几个开关也一起打开：它覆盖不到的地方由它们接手，`RWKVTUNE_FUSED_TMIX_KEEP=1` 在这里同样用显存换速度 |
| `RWKVTUNE_PACKED=1` | 一批样本长短不一时不算补齐的部分（`models/rwkv7/packed.py`）：SFT、预训练和视觉读图器都只计算、只保留真实存在的位置；图像位置的适配器即使没有补齐也会变快，因为它的位置排在一起。这里唯一不是逐位相同的开关：矩阵乘的形状变了，舍入就不同（以 fp32 梯度为准，误差一样大）。对 logits 的 L2 项此时只算真实位置。整批都是满长时照原样计算。它使用上面的整块节点，不管那个开关有没有打开 |

### GRPOConfig

**核心:**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `num_generations` | int | 8 | 每 prompt 生成数 |
| `num_iterations` | int | 1 | 每批次迭代数 |
| `steps_per_generation` | int | 1 | 每 rollout 步数 |
| `micro_bsz` | int | 1 | 每批次 prompt 数 |

**生成:**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `max_prompt_length` | int | 512 | 最大 prompt 长度 |
| `max_completion_length` | int | 256 | 最大 completion 长度 |
| `temperature` | float | 1.0 | 采样温度 |
| `top_p` | float | 1.0 | 核采样 |
| `top_k` | int | 0 | Top-K |
| `repetition_penalty` | float | 1.0 | 重复惩罚 |

**损失与优化:**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `loss_type` | str | dapo | dapo/dr_grpo/bnpo/grpo |
| `epsilon` | float | 0.2 | PPO clip 下界 |
| `epsilon_high` | float | None | PPO clip 上界 |
| `scale_rewards` | str | group | group/batch/none |
| `advantage_clip` | float | None | 优势裁剪 |
| `low_reward_threshold` | float | None | 低质量组阈值 |
| `low_reward_scale` | float | 0.01 | 低质量缩放 |
| `beta` | float | 0.0 | KL 惩罚 |
| `reward_weights` | List | None | 多奖励权重 |

**Checkpoint 与日志:**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `save_every_n_batches` | int | 0 | batch 保存间隔 |
| `save_total_limit` | int | 2 | checkpoint 上限 |
| `save_rollout_steps` | int | 0 | rollout 保存间隔 |
| `save_rollout_path` | str | None | rollout 目录 |
| `report_to` | str | None | swanlab/wandb |

**生成优化:**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `prefill_chunk_size` | int | 2048 | Prefill 分块 |
| `max_prefill_batch_size` | int | -1 | Prefill 批次限制 |
| `max_decode_batch_size` | int | -1 | Decode 批次限制 |
| `logprob_batch_size` | int | None | Logprob 分块 |

### LoraConfig

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `r` | int | 64 | LoRA 秩 |
| `lora_alpha` | int | 128 | LoRA alpha |
| `lora_dropout` | float | 0.0 | dropout |
| `target_modules` | list | auto | 目标模块 |

## 高级功能

### 无限上下文训练

```python
config = SFTConfig(train_type="infctx", ctx_len=32768, chunk_ctx=512, truncated_bptt=True, grad_cp=1)
```

### GRPO Completion 后处理钩子

在 rollout 后、reward 前插入自定义后处理:

```python
import torch

def my_postprocessor(prompts, completions, completion_ids, masks, tokenizer, **extra_fields):
    new_completions = [process(text) for text in completions]
    B_G, C = completion_ids.shape
    new_ids = torch.zeros(B_G, C, dtype=completion_ids.dtype, device=completion_ids.device)
    new_masks = torch.zeros(B_G, C, dtype=masks.dtype, device=completion_ids.device)
    for i, text in enumerate(new_completions):
        ids = tokenizer.encode(text)
        n = min(len(ids), C)
        new_ids[i, :n] = torch.tensor(ids[:n], dtype=completion_ids.dtype)
        new_masks[i, :n] = True
    return {"completions": new_completions, "completion_ids": new_ids, "masks": new_masks}

trainer = GRPOTrainer(..., completion_postprocess_fn=my_postprocessor)
```

约定:
- 输入: prompts, completions, completion_ids [B*G,C], masks [B*G,C], tokenizer, 额外字段
- 输出: dict 含 completions, completion_ids, masks
- 修改文本后须重新编码; 张量保持 [B*G, C] 形状

### 多奖励函数

```python
trainer = GRPOTrainer(
    reward_funcs=[format_reward, quality_reward],
    args=GRPOConfig(reward_weights=[0.5, 1.0]),
    ...
)
```

### Rollout 数据保存

```python
config = GRPOConfig(save_rollout_steps=16, save_rollout_path="output_grpo/rollouts")
```

## 典型工作流

```bash
# SFT -> 合并 LoRA -> GRPO -> 合并 -> 测试
cd examples/ && ./run_sft_single_gpu.sh
rwkvtune-merge-lora -b models/base -l output_sft/epoch3 -o models/sft-merged
MODEL_PATH=models/sft-merged ./run_grpo_single_gpu.sh
rwkvtune-merge-lora -b models/sft-merged -l output_grpo/batch512 -o models/final
./run_test_generation.sh
```

## 模型支持

- RWKV-7 (0.1B, 0.4B, 1.5B, 2.9B, 7.2B, 13.3B)

## 环境要求

- Python >= 3.8, PyTorch >= 2.0.0, Lightning >= 2.0.0
- transformers >= 4.30.0, datasets >= 2.12.0
- CUDA (推荐)

## License

Apache License 2.0

## Acknowledgments

- [RWKV](https://github.com/BlinkDL/RWKV-LM) - [RWKV-PEFT](https://github.com/JL-er/RWKV-PEFT) - [trl](https://github.com/huggingface/trl)
