# RVC6D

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

## BOP19 评测与计时

下载各数据集对齐的 RGB-D 测试集、模型元数据和官方 **test_targets_bop19.json**。数据集根目录下，LM-O 使用 **test/**，T-LESS 使用 **test_primesense/**。将 **models_info.json** 放在 **models_eval/** 或 **model_eval/** 中。从 [BOP23 默认检测文件](https://huggingface.co/datasets/bop-benchmark/bop_extra/tree/main/default_detections/classic_bop23_model_based_seen/gdrnppdet-pbrreal) 下载与各数据集对应的 **GDRNPPDet-PBRReal** JSON。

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

下载 [LM-O 逐物体权重包](https://github.com/forever678-arch/RVC6D/releases/download/v1.2.0/rvc6d_lmo_mm.tar.gz)（8 份权重）或 [T-LESS 逐物体权重包](https://github.com/forever678-arch/RVC6D/releases/download/v1.2.0/rvc6d_tless_mm.tar.gz)（30 份权重），并解压到 **checkpoints/**。每份 **XX.pt** 按两位 BOP 物体 ID 命名。压缩包还包含逐物体评测使用的 CAD 采样点表和权重校验值。

```bash
tar -xzf rvc6d_lmo_mm.tar.gz -C checkpoints
python tools/evaluate_bop_detections.py \
  --dataset lmo --dataset_root data/lmo \
  --specialist-dir checkpoints/rvc6d_lmo_mm \
  --detections data/detections/lmo.json \
  --output_csv evaluation/rvc6d-mm_lmo-test.csv
```

在 T-LESS 上评测时，换用 **tless**、**data/tless**、T-LESS 权重包及对应的检测文件和输出文件名。脚本按物体 ID 分发检测结果至已加载的逐物体权重，导出时恢复检测顺序，逐图计时起止点与 RVC6D-SM 相同。加入 **--object_id 5** 可只评测 LM-O 的 Cat。对单物体输出评分时，BOP 目标 JSON 也需要按该物体过滤。

逐物体训练从共享模型初始化，按 BOP 物体 ID 筛选训练和验证样本。下面以 LM-O 的 Cat 为例微调 10 轮。

```bash
LMO_ROOT=data/lmo python train.py \
  --dataset lmo --object_id 5 --experiment lmo-cat \
  --warm_start checkpoints/rvc6d_lmo.pt \
  --train_splits train_pbr train --real_sampling_ratio 0.05 \
  --nepoch 10 --learning_rate 1.2247e-4 \
  --outf_override experiments/lmo-cat
```

训练 T-LESS 时，设置 **TLESS_ROOT=data/tless**，使用 **--dataset tless**，物体 ID 取 1 至 30，初始权重改为 **checkpoints/rvc6d_tless.pt**，训练数据改为 **--train_splits train_pbr train_primesense**。训练需要 BOP CAD 网格和对应的 **classes.txt**。验证最优检查点会额外导出为 **XX.pt**，与训练检查点保存在同一目录。可把新训练的权重放入独立目录并通过 **--specialist-dir** 指定。评测可使用发布包中的 **cad_points.npy**，也可提供数据集模型文件和 **classes.txt**，由脚本在启动时采样。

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
