# RVC6D

[English](README.md) | **简体中文**

RVC6D 是面向已知物体的轻量级 RGB-D 6D 位姿估计方法。默认发布版本 **RVC6D-SM** 在每个数据集上使用一个共享位姿模型，并接收外部 2D 检测框。该版本采用加性深度更新、4 个旋转假设、3 个深度候选和 14 个 CAD 锚点。共享对应接口为位姿初始化提供几何信息，并支持两步内置几何校正。基础模型无需外部位姿细化器。

## 发布的推理文件

| 数据集 | EMA 权重 | 对象条件缓存 | 训练轮次 |
| --- | --- | --- | ---: |
| LM-O | [权重](checkpoints/rvc6d_lmo_additive_ema.pt) | [对象缓存](checkpoints/rvc6d_lmo_object_cache.pt) | 37 |
| T-LESS | [权重](checkpoints/rvc6d_tless_additive_ema.pt) | [对象缓存](checkpoints/rvc6d_tless_object_cache.pt) | 33 |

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
  --checkpoint checkpoints/rvc6d_lmo_additive_ema.pt \
  --detections data/detections/lmo.json \
  --output_csv evaluation/rvc6d-sm_lmo-test.csv

# T-LESS
python tools/evaluate_bop_detections.py \
  --dataset tless --dataset_root data/tless \
  --checkpoint checkpoints/rvc6d_tless_additive_ema.pt \
  --detections data/detections/tless.json \
  --output_csv evaluation/rvc6d-sm_tless-test.csv
```

使用官方 [BOP Toolkit](https://github.com/thodan/bop_toolkit) 对导出的 CSV 评分，并传入原始 BOP 目标文件。脚本只保留评测目标对应的场景、图像和物体类别的检测候选，并按检测置信度排序。默认每组最多保留目标文件指定的实例数。漏检保持为缺失预测。BOP CSV 中的平移以毫米为单位，时间以秒为单位。

两条命令使用相同的逐图计时口径。默认路径上传原始 uint16 深度图，将同一张图中的检测目标组成一个批次，并按批次大小捕获 CUDA Graph。捕获失败时，对应批次大小使用 PyTorch 即时执行。计时从 RGB-D 图像解码完成后开始，到最终位姿在主机端恢复后结束，包含裁剪和深度预处理、数据传输、模型推理和位姿解码。图像解码、模型与缓存初始化、CUDA Graph 捕获、预热和 CSV 写入均在计时区间之外。

JSON 报告记录各图的阶段耗时和汇总统计。**loaded_rgbd_to_pose_s** 表示给定检测框的位姿耗时。**image_time_s** 在此基础上加入检测文件中已有的时间记录。脚本直接读取检测结果，CSV 默认记录加上检测时间的耗时。传入 **--csv-time-mode pose_only** 可在 CSV 中记录完整位姿流程的耗时。**--max_images 8** 可用于快速检查。使用自备权重且没有匹配缓存时，可传入 **--no-object-cache**，并提供 CAD 网格和按 BOP 物体顺序排列的 **classes.txt**。此模式在启动时采样 CAD 点。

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
