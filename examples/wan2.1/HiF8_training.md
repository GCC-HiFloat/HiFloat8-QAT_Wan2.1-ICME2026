# ICME 2026 大模型低精度量化挑战赛 — 实验复现教程

## 一、三类实验说明

本教程覆盖三种精度训练实验，均基于 **Wan2.1 14B T2V（文本生成视频）** 模型，使用 **MindSpeed-MM** 框架在 **Ascend NPU** 上训练。

| 实验 | 精度方案 | 关键环境变量 | 训练脚本 |
|------|---------|------------|---------|
| 实验一 | BF16 基线 | 无需额外设置 | `pretrain.sh` |
| 实验二 | HiF8 Current Scaling | `HIF8_CURR=1` | `examples/wan2.1/14b/t2vpretrain_curr_scaling.sh` |
| 实验三 | HiF8 Delay Scaling | `HIF8_DELAY=1` | `examples/wan2.1/14b/t2vpretrain_delay_scaling.sh` |

三个脚本的核心差异仅在第 13 行环境变量不同，其余训练超参数、并行策略完全一致。

---

## 二、前置准备（三类实验共用）

以下所有步骤只需做一次，完成后三个实验均可直接启动。

### 2.1 克隆代码仓库

```bash
# MindSpeed-MM 主仓库
git clone https://gitcode.com/Ascend/MindSpeed-MM.git
cd MindSpeed-MM

# 克隆 Megatron-LM 并切换到指定版本
git clone https://github.com/NVIDIA/Megatron-LM.git
cd Megatron-LM
git checkout core_v0.12.1
cp -r megatron ../MindSpeed-MM/
cd ..
```

### 2.2 安装 Python 依赖

```bash
conda create -n wan2.1 python=3.10
conda activate wan2.1

# 安装 PyTorch 和 torch_npu（需与 CANN 版本匹配）
pip install torch-2.7.1-cp310-cp310-manylinux_2_28_aarch64.whl
pip install torch_npu-2.7.1*-cp310-cp310-manylinux_2_28_aarch64.whl

# 安装 MindSpeed（加速库）
git clone https://gitcode.com/Ascend/MindSpeed.git
cd MindSpeed
git checkout 93c45456c7044bacddebc5072316c01006c938f9
pip install -r requirements.txt
pip install -e .
cd ..

# 安装 MindSpeed-MM
pip install -e .
pip install diffusers==0.33.1

# 安装 Decord（视频解码）
# X86: pip install decord==0.6.0
# ARM: 参考 https://github.com/dmlc/decord 从源码编译
```

### 2.3 加载 CANN 环境

```bash
source /usr/local/Ascend/cann/set_env.sh
```

> **注意**：以下路径需根据实际机器环境修改。

---

## 三、数据准备

### 3.1 数据集目录结构

```
<dataset>/
├── data.json          # 视频-文本对元数据
└── videos/
    ├── video0001.mp4
    ├── video0002.mp4
    └── ...
```

### 3.2 data.json 格式

```json
[
  {
    "path": "videos/video0001.mp4",
    "cap": "A person is walking on the street.",
    "num_frames": 81,
    "fps": 24,
    "resolution": {"height": 480, "width": 832}
  }
]
```

### 3.3 特征提取（必须做完才能训练）

特征提取把视频预处理成训练可直接加载的格式，只需跑一次。

**Step 1**：修改 `examples/wan2.1/feature_extract/data.json`
- `num_frames`：最大帧数，超过则随机选取
- `max_height` / `max_width`：超过则 center crop
- `from_pretrained`：tokenizer 权重路径

**Step 2**：修改 `examples/wan2.1/feature_extract/feature_extraction.sh`
- `NPUS_PER_NODE`：NPU 卡数（一般为 8）
- `MM_MODEL`：模型配置文件（如 `model_t2v.json`）

**Step 3**：修改 `examples/wan2.1/feature_extract/model_t2v.json`
- `from_pretrained`：VAE 和 text_encoder 的权重路径

**Step 4**：修改 `mindspeed_mm/tools/tools.json`
- `save_path`：特征提取结果保存路径

**Step 5**：启动特征提取

```bash
bash examples/wan2.1/feature_extract/feature_extraction.sh
```

提取完成后，将 `feature_data.json` 中的 `data_path` 和 `data_folder` 指向特征保存路径。

---

## 四、模型权重准备

### 4.1 下载 HuggingFace 权重

```bash
huggingface-cli download Wan-AI/Wan2.1-T2V-14B-Diffusers \
  --local-dir ./weights/Wan2.1-T2V-14B-Diffusers
```

### 4.2 转换为 Megatron 格式

将 HuggingFace 格式的 transformer 权重转换为 MindSpeed-MM 可读格式：

```bash
mm-convert WanConverter hf_to_mm \
  --cfg.source_path ./weights/Wan2.1-T2V-14B-Diffusers/transformer/ \
  --cfg.target_path ./weights/Wan2.1-T2V-14B-Diffusers-Convert \
  --cfg.target_parallel_config.pp_layers []
```

> 若开启 PP（流水线并行），需按各 stage 层数填写 `pp_layers`。

转换后的路径即三个训练脚本中的 `LOAD_PATH`。

---

## 五、三类实验分别启动

所有脚本位于：`examples/wan2.1/14b/t2v/`

### 5.1 实验一：BF16 基线精度训练

**脚本**：`pretrain.sh`

**关键行（第 13 行）**：
```bash
export HIF8_CURR=0   # 不启用 HiF8，纯 BF16 训练
```

**需要修改的路径变量**（脚本第 38–46 行）：

| 变量 | 含义 | 示例值 |
|------|------|--------|
| `MM_DATA` | 特征数据 json 路径 | `.../feature_data.json` |
| `MM_MODEL` | 模型结构 json 路径 | `.../pretrain_model.json` |
| `MM_TOOL` | 工具配置路径 | `.../tools.json` |
| `LOAD_PATH` | 转换后的权重路径 | `.../Wan2.1-T2V-14B-Diffusers-Convert` |
| `SAVE_PATH` | 训练输出保存路径 | `.../output_raw_v2` |
| `layerzero_config` | LayerZero 配置文件路径 | `.../zero_config.yaml` |

**启动命令**：

```bash
cd MindSpeed-MM
bash examples/wan2.1/14b/t2v/pretrain.sh
```

**日志输出**：`logs/train_YYYYMMDD_HHMMSS.log`

**检查是否跑通**：
```bash
# 查看日志中是否有迭代输出
tail -f logs/train_*.log

# 成功标志：出现类似以下日志
# iteration      1/   5000 | loss: ... | elapsed time per iteration (ms): ...
```

---

### 5.2 实验二：Current Scaling HiF8 训练

**脚本**：`pretrain_curr_scaling.sh`

**关键行（第 13 行）**：
```bash
export HIF8_CURR=1   # 启用 Current Scaling HiF8
```

**额外的环境变量**（HiF8 实验必须设置）：

在脚本第 21–22 行，确保以下内容已启用：

```bash
source /usr/local/Ascend/nnal/atb/set_env.sh

export LD_LIBRARY_PATH=/path/to/MindSpeed-MM/hif8/hif8_npu/quant/base/cusrc:/path/to/ffmpeg-4.4/libs:$LD_LIBRARY_PATH
```

> **路径说明**：`hif8/hif8_npu/quant/base/cusrc` 是 HiF8 量化库所在目录，需确认该目录存在于你的 MindSpeed-MM 仓库中。

**需要修改的路径变量**（同实验一，但 `SAVE_PATH` 不同）：

| 变量 | 说明 | 示例值 |
|------|------|--------|
| `SAVE_PATH` | 输出路径（与基线分开） | `.../output_curr_scaling_v2` |
| 其余变量 | 同实验一 | 同实验一 |

**启动命令**：

```bash
cd MindSpeed-MM
bash examples/wan2.1/14b/t2v/pretrain_curr_scaling.sh
```

**检查是否跑通**：
```bash
# 确认 HiF8 库已加载（日志中不应有 library not found 错误）
tail -f logs/train_*.log
```

---

### 5.3 实验三：Delay Scaling HiF8 训练

**脚本**：`pretrain_delay_scaling.sh`

**关键行（第 13 行）**：
```bash
export HIF8_DELAY=1   # 启用 Delay Scaling HiF8
```

**额外的环境变量**（同实验二）：

```bash
source /usr/local/Ascend/nnal/atb/set_env.sh

export LD_LIBRARY_PATH=/path/to/MindSpeed-MM/hif8/hif8_npu/quant/base/cusrc:/path/to/ffmpeg-4.4/libs:$LD_LIBRARY_PATH
```

**需要修改的路径变量**（同实验一，但 `SAVE_PATH` 不同）：

| 变量 | 说明 | 示例值 |
|------|------|--------|
| `SAVE_PATH` | 输出路径（与前两个实验分开） | `.../output_delay_scaling` |
| 其余变量 | 同实验一 | 同实验一 |

**启动命令**：

```bash
cd MindSpeed-MM
bash examples/wan2.1/14b/t2v/pretrain_delay_scaling.sh
```

**检查是否跑通**：
```bash
tail -f logs/train_*.log
```

---

## 六、三类实验的核心差异总结

| | 实验一（BF16） | 实验二（Current Scaling） | 实验三（Delay Scaling） |
|--|----------------|--------------------------|------------------------|
| **脚本** | `pretrain.sh` | `pretrain_curr_scaling.sh` | `pretrain_delay_scaling.sh` |
| **第13行** | `HIF8_CURR=0` | `HIF8_CURR=1` | `HIF8_DELAY=1` |
| **HiF8 库** | 不需要 | 需要（`LD_LIBRARY_PATH`） | 需要（`LD_LIBRARY_PATH`） |
| **ATB 环境** | 不需要 | 需要（`source set_env.sh`） | 需要（`source set_env.sh`） |
| **输出路径** | `output_raw_v2` | `output_curr_scaling_v2` | `output_delay_scaling` |

---

## 七、训练超参数说明（三类实验完全一致）

| 参数 | 值 | 说明 |
|------|-----|------|
| `--train-iters` | 5000 | 总训练迭代次数 |
| `--global-batch-size` | 8 | GBS = MBS × GRAD_ACC_STEP × DP |
| `--micro-batch-size` | 1 | 每张卡每步处理的样本数 |
| `--lr` | 1e-5 | 学习率（constant 策略） |
| `--bf16` | 启用 | BF16 混合精度（HiF8 实验在此基础上做低精度量化） |
| `--recompute-granularity full` | 启用 | 全粒度重计算，节省显存 |
| `--recompute-num-layers` | 40 | 重计算 40 层 |
| `--layerzero` | 启用 | 降低静态显存占用 |
| `--use-distributed-optimizer` | 启用 | 分布式优化器，节省显存 |
| `--save-interval` | 200 | 每 200 次迭代保存一次检查点 |
| `--eval-interval` | 100 | 每 100 次迭代评估一次 |

---

## 八、如何确认实验跑通

### 8.1 日志关键信息

训练启动后，日志中会出现以下关键信息：

```
iteration      1/   5000 | loss: 0.xxxx | elapsed time per iteration (ms): xxx.xx | ...
iteration      2/   5000 | loss: 0.xxxx | elapsed time per iteration (ms): xxx.xx | ...
```

### 8.2 检查点文件

每个实验的 `SAVE_PATH` 目录下会出现类似：

```
output_raw_v2/
├── iter_000200/
│   ├── mp_rank_00_model_states.pt
│   └── ...
├── iter_000400/
└── ...
```

### 8.3 三类实验的迭代时间对比

从日志中提取平均迭代时间，可对比三种方案的训练速度：

```bash
# 提取并求平均（取第 101~200 次迭代，排除前 100 次预热）
grep "elapsed time per iteration" logs/train_*.log | \
  awk -F ':' '{print $5}' | awk -F '|' '{print $1}' | \
  head -n 200 | tail -n 100 | \
  awk '{sum+=$1} END {if (NR!=0) printf "Average: %.1f ms/iter\n", sum/NR}'
```

---

## 九、常见问题

### 问题 1：HiF8 实验启动时报 `cannot open shared object file`

**原因**：`LD_LIBRARY_PATH` 未正确设置，或 HiF8 库路径不存在。

**解决**：
```bash
# 确认 HiF8 库路径存在
ls /path/to/MindSpeed-MM/hif8/hif8_npu/quant/base/cusrc

# 在脚本中正确设置 LD_LIBRARY_PATH（第 22 行）
export LD_LIBRARY_PATH=/path/to/MindSpeed-MM/hif8/hif8_npu/quant/base/cusrc:$LD_LIBRARY_PATH
```

### 问题 2：NPU 显存不足（OOM）

**解决**（按优先级）：
1. 减小 `--micro-batch-size`（如从 1 降到更小，或增加梯度累积步数）
2. 增加 `--recompute-num-layers`
3. 启用 `--recompute-skip-core-attention`（选择性重计算）
4. 使用更多卡的 CP（Context Parallel）

### 问题 3：特征提取失败

**检查**：
```bash
python -c "import decord; print(decord.__version__)"
```
若报错，重新安装 Decord。同时检查 `data.json` 中的视频路径是否正确。

### 问题 4：权重转换后训练报错 `shape mismatch`

**原因**：转换时 `pp_layers` 参数与训练脚本中的 PP/VP 配置不匹配。

**解决**：若不使用 PP，确保 `pp_layers=[]`；若使用 PP，需与 `pretrain_model.json` 中的 `pipeline_num_layers` 一致。

---

## 十、复现检查清单

- [ ] MindSpeed-MM 和 Megatron-LM 已克隆并版本正确
- [ ] Python 环境已安装（torch, torch_npu, mindspeed, mindspeed-mm, diffusers, decord）
- [ ] CANN 环境已 `source`（`/usr/local/Ascend/cann/set_env.sh`）
- [ ] 数据集已准备，特征提取已完成
- [ ] 模型权重已下载并转换为 Megatron 格式
- [ ] 三个脚本中的路径变量（`MM_DATA`, `LOAD_PATH`, `SAVE_PATH` 等）已修改为实际路径
- [ ] **实验一**：`pretrain.sh` 已跑通，日志有迭代输出
- [ ] **实验二**：`pretrain_curr_scaling.sh` 中 `LD_LIBRARY_PATH` 和 `source set_env.sh` 已设置，已跑通
- [ ] **实验三**：`pretrain_delay_scaling.sh` 中 `LD_LIBRARY_PATH` 和 `source set_env.sh` 已设置，已跑通
- [ ] 三类实验的检查点文件均已生成

---
