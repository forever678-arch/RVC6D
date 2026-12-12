# RVC6D

[![RVC6D v1.2.1 DOI: 10.5281/zenodo.25126393](https://zenodo.org/badge/DOI/10.5281/zenodo.25126393.svg)](https://doi.org/10.5281/zenodo.25126393)

[English](README.md) | **简体中文**

RVC6D 是面向已知物体的轻量级 RGB-D 6D 位姿估计方法。默认发布版本 **RVC6D-SM** 在每个数据集上使用一个共享位姿模型，并接收外部 2D 检测框。该版本采用加性深度更新、4 个旋转假设、3 个深度候选和 14 个 CAD 锚点。共享对应接口为位姿初始化提供几何信息，并支持两步内置几何校正。基础模型无需外部位姿细化器。

## 发布的推理文件

| 数据集 | EMA 权重 | 对象条件缓存 |
| --- | --- | --- |
| LM-O | [权重](checkpoints/rvc6d_lmo.pt) | [对象缓存](checkpoints/rvc6d_lmo_object_cache.pt) |
| T-LESS | [权重](checkpoints/rvc6d_tless.pt) | [对象缓存](checkpoints/rvc6d_tless_object_cache.pt) |

权重文件包含推理所需的模型状态字典和训练轮次。缓存为每个物体保存一个对象 token 和 14 个归一化 CAD 锚点。评测脚本会核对数据集、物体顺序、张量形状以及权重的 SHA-256。缓存推理读取 BOP 模型直径，无需在启动时加载 CAD 网格或进行点采样。

## 安装

测速环境为配有 NVIDIA GPU 的 Linux，使用 Python 3.10 或更高版本，以及支持 OpenMP 的 C++17 编译器。依赖文件采用 CUDA 12.8 版 PyTorch。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash tools/build_preprocess.sh
```

原生扩展在本地编译。默认 CUDA 预处理依赖 Linux CUDA 版 PyTorch 提供的 Triton。使用参考预处理路径时可传入 **--preprocess reference**，此路径无需编译原生扩展。可用 **--device cpu --preprocess reference --max_images 8** 在 CPU 上检查流程。

## 数据准备

从 BOP 官方仓库下载数据，将解压内容分别放入 `data/lmo/` 和 `data/tless/`。下表的目录名与后续评测、训练命令一致。

| 内容 | LM-O | T-LESS |
| --- | --- | --- |
| 基础包（含 BOP19 目标元数据） | `lmo_base.zip` | `tless_base.zip` |
| CAD 网格与模型元数据 | `lmo_models.zip` | `tless_models.zip` |
| BOP19 RGB-D 测试图像 | `lmo_test_bop19.zip` → `test/` | `tless_test_primesense_bop19.zip` → `test_primesense/` |
| PBR 合成训练图像 | `lm_train_pbr.zip` → `train_pbr/` | `tless_train_pbr.zip` → `train_pbr/` |
| 真实训练图像 | `lmo_train.zip` → `train/` | `tless_train_primesense.zip` → `train_primesense/` |

官方下载：[LM-O](https://huggingface.co/datasets/bop-benchmark/lmo/tree/main)、[LM（LM-O 的 PBR 数据来源）](https://huggingface.co/datasets/bop-benchmark/lm/tree/main) 和 [T-LESS](https://huggingface.co/datasets/bop-benchmark/tless/tree/main)。

```text
data/
├── lmo/
│   ├── test/
│   ├── train_pbr/
│   ├── train/
│   ├── models_eval/
│   ├── test_targets_bop19.json
│   └── classes.txt
├── tless/
│   ├── test_primesense/
│   ├── train_pbr/
│   ├── train_primesense/
│   ├── models_eval/
│   ├── test_targets_bop19.json
│   └── classes.txt
└── detections/
    ├── lmo.json
    └── tless.json
```

- **评测。** 每个测试场景保留 `rgb/`、`depth/` 和 `scene_camera.json`。将 `test_targets_bop19.json` 放在数据集根目录，将 `models_info.json` 放在 `models_eval/` 或 `model_eval/` 中。从 [BOP23 默认检测文件](https://huggingface.co/datasets/bop-benchmark/bop_extra/tree/main/default_detections/classic_bop23_model_based_seen/gdrnppdet-pbrreal) 下载相应数据集的 **GDRNPPDet-PBRReal** JSON，分别保存为 `data/detections/lmo.json` 和 `data/detections/tless.json`。共享版默认读取已发布的对象缓存，逐物体版发布包中已包含对应的 CAD 采样点表。
- **训练。** 解压两个训练切分，保留训练和验证场景中的 `scene_gt.json`、`scene_gt_info.json` 和 `scene_camera.json`。将 `obj_XXXXXX.ply` 与 `models_info.json` 放在同一目录。在各数据集根目录创建 `classes.txt`，每行一个按升序排列的 BOP 物体 ID。LM-O 使用 **1、5、6、8、9、10、11、12**，T-LESS 使用 **1–30**。使用 `--no-object-cache` 推理时也需要网格和该列表。
- **FoundationPose。** LM-O 的原始 BOP 网格放在 `models/`，T-LESS 的放在 `models_cad/`，也可通过 `--models-dir` 指定。细化网络的权重准备见 [FoundationPose 扩展版](#foundationpose-扩展版)。

## BOP19 评测与计时

```bash
# LM-O
python tools/evaluate_bop_detections.py \
  --dataset lmo --dataset_root data/lmo \
  --checkpoint checkpoints/rvc6d_lmo.pt \
  --detections data/detections/lmo.json \
  --output_csv evaluation/rvc6d-sm_lmo-test.csv

# T-LESS
python tools/evaluate_bop_detections.py \
  --dataset tless --dataset_root data/tless \
  --checkpoint checkpoints/rvc6d_tless.pt \
  --detections data/detections/tless.json \
  --output_csv evaluation/rvc6d-sm_tless-test.csv
```

使用官方 [BOP Toolkit](https://github.com/thodan/bop_toolkit) 对导出的 CSV 评分，并传入原始 BOP 目标文件。脚本只保留评测目标对应的场景、图像和物体类别的检测候选，并按检测置信度排序。默认每组最多保留目标文件指定的实例数。漏检保持为缺失预测。BOP CSV 中的平移以毫米为单位，时间以秒为单位。

两条命令均借鉴并采用 [HiPose 公开评测代码](https://github.com/lyltc1/HiPose/blob/main/hipose/test.py#L307-L343) 的位姿阶段计时口径。在给定外部检测框的条件下，计入输入预处理、数据传输、网络推理和位姿求解。我们按整图统计，RGB-D 图像解码在计时区间之外。默认路径上传原始 uint16 深度图，将同一张图中的检测目标组成一个批次，并按批次大小捕获 CUDA Graph。捕获失败时，对应批次大小使用 PyTorch 即时执行。计时从 RGB-D 图像解码完成后开始，到最终位姿在主机端恢复后结束，包含裁剪和深度预处理、数据传输、模型推理和位姿解码。图像解码、模型与缓存初始化、CUDA Graph 捕获、预热和 CSV 写入均在计时区间之外。

JSON 报告记录各图的阶段耗时和汇总统计。**loaded_rgbd_to_pose_s** 表示给定检测框的位姿耗时。**image_time_s** 在此基础上加入检测文件中已有的时间记录。脚本直接读取检测结果，CSV 默认记录加上检测时间的耗时。传入 **--csv-time-mode pose_only** 可在 CSV 中记录完整位姿流程的耗时。**--max_images 8** 可用于快速检查。使用自备权重且没有匹配缓存时，可传入 **--no-object-cache**，并提供 CAD 网格和按 BOP 物体顺序排列的 **classes.txt**。此模式在启动时采样 CAD 点。

## 逐物体模型（RVC6D-MM）

下载 [LM-O 逐物体权重包](https://github.com/forever678-arch/RVC6D/releases/download/v1.2.1/rvc6d_lmo_mm.tar.gz)（8 份权重）或 [T-LESS 逐物体权重包](https://github.com/forever678-arch/RVC6D/releases/download/v1.2.1/rvc6d_tless_mm.tar.gz)（30 份权重），并解压到 **checkpoints/**。每份 **XX.pt** 按两位 BOP 物体 ID 命名。压缩包还包含逐物体评测使用的 CAD 采样点表和权重校验值。

```bash
tar -xzf rvc6d_lmo_mm.tar.gz -C checkpoints
python tools/evaluate_bop_detections.py \
  --dataset lmo --dataset_root data/lmo \
  --specialist-dir checkpoints/rvc6d_lmo_mm \
  --detections data/detections/lmo.json \
  --output_csv evaluation/rvc6d-mm_lmo-test.csv
```

在 T-LESS 上评测时，换用 **tless**、**data/tless**、T-LESS 权重包及对应的检测文件和输出文件名。脚本按物体 ID 分发检测结果至已加载的逐物体权重，导出时恢复检测顺序，逐图计时起止点与 RVC6D-SM 相同。加入 **--object_id 6** 可只评测 LM-O 的 Cat。对单物体输出评分时，BOP 目标 JSON 也需要按该物体过滤。

## 训练

[训练配置](configs/training.json) 包含 LM-O 和 T-LESS 的共享版与逐物体版设置。启动脚本按数据集应用对应配置，指定物体 ID 时再应用逐物体微调设置。[LM-O 训练归档](configs/lmo_training_archive.json) 保存原始启动参数和日志配置，服务器专用路径以占位符表示。

| 配置 | LM-O 共享训练 | LM-O 逐物体微调 |
| --- | ---: | ---: |
| 训练轮数 | 40 | 10 |
| Batch size | 192 | 192 |
| 随机种子 | 2026 | 2026 |
| 最大学习率 | 0.0003674234614174767 | 0.0001224744871391589 |
| 学习率预热 | 1,000 个优化步 | 按物体设置，116–126 步 |
| BMC 预热 | 500 步 | 100 步 |
| 真实样本采样概率 | 5% | 5% |

准备 BOP LM-O 的 **train_pbr/**、**train/** 和测试集、CAD 网格及按物体 ID 升序排列的 **classes.txt**。在支持 CUDA 和 BF16 的 Linux 环境下，从仓库根目录执行。加 **--dry-run** 可打印完整命令和环境配置。原服务器使用 48 个数据加载进程，可用 **--workers** 按机器资源调整。

```bash
python tools/train_release.py \
  --dataset-root data/lmo --output-dir experiments/lmo-sm

# Cat 的 BOP 物体 ID 为 6。
python tools/train_release.py \
  --dataset-root data/lmo --output-dir experiments/lmo-obj06 \
  --object-id 6 \
  --warm-start experiments/lmo-sm/checkpoints/checkpoint_selected.pt
```

将 **--object-id** 改为 **1、5、6、8、9、10、11、12** 中对应的 ID，可训练其他逐物体模型。逐物体训练从共享模型的最后一个检查点初始化，并重新初始化优化器和 EMA 状态。

公开训练脚本默认用**最后一次保存的检查点**导出推理权重。共享版导出 **checkpoint_selected.pt**，逐物体版导出 **XX.pt**，同时保留用于续训的检查点。启用 EMA 时导出对应检查点的 EMA 权重。验证指标记录在 `metrics.jsonl` 和 TensorBoard 中，BOP 预测由独立评测脚本导出。已发布的榜单权重沿用原实验的检查点选择。

T-LESS 使用同一个启动脚本。指定 **--dataset tless**，准备 **train_pbr/** 和 **train_primesense/**，物体 ID 为 **1–30**。批量大小、随机种子、学习率、训练轮数、PBR/真实数据采样比例和最后检查点选权规则均与 LM-O 相同。逐物体微调的学习率预热按半轮训练折算并取整，具体步数由该物体的数据加载批次数决定。

```bash
python tools/train_release.py \
  --dataset tless --dataset-root data/tless --output-dir experiments/tless-sm

python tools/train_release.py \
  --dataset tless --dataset-root data/tless --output-dir experiments/tless-obj01 \
  --object-id 1 \
  --warm-start experiments/tless-sm/checkpoints/checkpoint_selected.pt
```

## FoundationPose 扩展版

**RVC6D-SM + FoundationPose** 和 **RVC6D-MM + FoundationPose** 分别以共享版和逐物体版的预测作为初始位姿，再执行五步 FoundationPose RefineNet 细化。细化阶段保留原检测结果和置信度，更新旋转与平移。所有物体共用一份 RefineNet，RVC6D 权重可直接复用。

按照 [FoundationPose 官方说明](https://github.com/NVlabs/FoundationPose#data-prepare) 安装环境并下载 RefineNet 权重。把 **config.yml** 和 **model_best.pth** 放入 **FoundationPose/weights/2023-10-28-18-33-37/**。提供原始 BOP 物体坐标系下的 CAD 网格。脚本默认在 LM-O 中读取 **models/**，在 T-LESS 中读取 **models_cad/**。可用 **--models-dir** 指定网格目录。细化命令在 FoundationPose 环境中运行。

```bash
# 先用 evaluate_bop_detections.py 导出对应的预测 CSV 和 JSON。
# 共享版使用默认权重，逐物体版使用 --specialist-dir。
for mode in sm mm; do
  base="evaluation/rvc6d-${mode}_lmo-test"
  python tools/refine_bop_foundationpose.py \
    --dataset lmo --dataset-root data/lmo \
    --foundationpose-root /path/to/FoundationPose \
    --input-csv "$base.csv" --input-report "${base}_report.json" \
    --output-csv "evaluation/rvc6d-${mode}-foundationpose_lmo-test.csv"
done
```

在 T-LESS 上，将数据集、目录和文件名替换为对应的 T-LESS 设置。脚本输出 BOP CSV 和 JSON 计时报告。完整位姿耗时由基础位姿耗时加上单独实测的 RefineNet 阶段构成，含检测耗时只加一次检测文件中的时间记录。RGB-D 文件解码、网格与模型初始化及预热均在计时区间之外。

| 版本 | LM-O BOP19 AR（%） | T-LESS BOP19 AR（%） |
| --- | ---: | ---: |
| RVC6D-SM + FoundationPose | 76.57 | 86.64 |
| RVC6D-MM + FoundationPose | 77.43 | 87.29 |

以上为 RTX 5090 上使用 BOP23 默认检测框的参考实验结果。

## 参考结果

[下载 RTX 5090 基准 JSON 报告](RESULTS.md)，包含共享版、逐物体版和 FoundationPose 扩展版。

按 PyTorch profiler 的统计口径，修订后的 RVC6D-SM 约有 **2.45 M 参数**，每个 **128 × 128** 物体裁剪的计算量约为 **4.05 GFLOPs**。下表来自 RTX 5090 上使用 BOP23 默认检测框的同机对比实验。公开评测脚本沿用这一计时与评测口径。

| 数据集 | BOP19 AR（%） | 位姿耗时（ms/图） | 加上检测记录（ms/图） |
| --- | ---: | ---: | ---: |
| LM-O | 69.87 | 6.29 | 87.86 |
| T-LESS | 74.94 | 6.15 | 88.67 |

LM-O 按 1,445 个官方目标评分。T-LESS 按 6,423 个官方目标评分，参考实验用默认检测框导出了 6,422 条位姿预测。耗时会随硬件、驱动和软件版本变化。

## 仓库结构

- **models/** 存放位姿网络和训练目标。
- **checkpoints/** 存放修订后的 EMA 权重和配套对象缓存。
- **tools/evaluate_bop_detections.py** 是统一的评测与计时入口。
- **tools/build_preprocess.sh** 用于编译可选的原生预处理扩展。
- **train.py** 是训练入口。运行 **python train.py --help** 可查看参数。

许可与引用信息见 [LICENSE](LICENSE) 和 [CITATION.cff](CITATION.cff)。
