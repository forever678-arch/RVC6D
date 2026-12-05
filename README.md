# RVC6D

**English** | [简体中文](README.zh-CN.md)

RVC6D is a lightweight RGB-D estimator for the 6D poses of known objects. The default release, **RVC6D-SM**, uses one shared pose model per dataset and accepts external 2D detections. This release uses the additive depth update, four rotation hypotheses, three depth modes, and 14 CAD anchors. A shared correspondence interface supplies context for pose initialization and supports two internal geometry correction steps. Base inference has no external refiner.

## Released inference files

| Dataset | EMA checkpoint | Object conditioning |
| --- | --- | --- |
| LM-O | [Weights](checkpoints/rvc6d_lmo.pt) | [Object cache](checkpoints/rvc6d_lmo_object_cache.pt) |
| T-LESS | [Weights](checkpoints/rvc6d_tless.pt) | [Object cache](checkpoints/rvc6d_tless_object_cache.pt) |

The weights contain only the inference state dictionary and epoch metadata. Each cache stores one object token and 14 normalized CAD anchors per object. The evaluator verifies the dataset, object order, tensor shapes, and checkpoint SHA-256 before use. Cached inference reads the BOP model diameters and skips CAD mesh loading and point sampling.

## Installation

The benchmark targets Linux with an NVIDIA GPU, Python 3.10 or newer, and a C++17 compiler with OpenMP support. The documented PyTorch wheels use CUDA 12.8.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash tools/build_preprocess.sh
```

The native extension builds locally. The default CUDA preprocessing path uses Triton, supplied by the Linux CUDA PyTorch package. To use the reference preprocessing path without building the extension, pass **--preprocess reference**. To check the pipeline on a CPU, pass **--device cpu --preprocess reference --max_images 8**.

## BOP19 evaluation and timing

Download the aligned RGB-D test split, model metadata, and the official **test_targets_bop19.json** for each dataset. Under the dataset root, LM-O expects **test/** and T-LESS expects **test_primesense/**. Put **models_info.json** under **models_eval/** or **model_eval/**. Download the **GDRNPPDet-PBRReal** JSON matching each dataset from the [BOP23 default detections](https://huggingface.co/datasets/bop-benchmark/bop_extra/tree/main/default_detections/classic_bop23_model_based_seen/gdrnppdet-pbrreal).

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

Use the original BOP target files when scoring the CSVs with the official [BOP Toolkit](https://github.com/thodan/bop_toolkit). The detector proposals are restricted to the evaluated scene/image/object keys and ranked by detection confidence. The default budget preserves up to the requested instance count per key. A detector miss remains missing. BOP translations are written in millimetres and the time column is in seconds.

Both commands follow the pose-stage timing scope of the [HiPose evaluation code](https://github.com/lyltc1/HiPose/blob/main/hipose/test.py#L307-L343), which includes input preparation, data transfers, network inference, and pose recovery given external detections. We apply that scope per image, with RGB-D decoding outside the measured interval. The default path uploads native uint16 depth and batches the detected objects from one image. CUDA Graphs are captured by batch size, with eager execution for shapes that fail capture. Timing begins after RGB-D decoding and ends after final pose restoration on the host. It includes crop and depth preprocessing, transfers, model inference, and pose decoding. Image decoding, model and cache initialization, graph capture, warm-up, and CSV writing are outside the measured interval.

The JSON report stores per-image stages and summary statistics. **loaded_rgbd_to_pose_s** is the latency given detections. **image_time_s** adds the detection time recorded in the input file whenever provided. The protocol does not run the detector. The CSV uses this detection-inclusive time by default. Pass **--csv-time-mode pose_only** to export the full pose-pipeline time. **--max_images 8** enables a smoke run. Use **--no-object-cache** for independent checkpoints and provide CAD meshes and **classes.txt** in BOP object order. This mode samples CAD points at startup.

## Per-object models (RVC6D-MM)

Download the [LM-O specialist bundle](https://github.com/forever678-arch/RVC6D/releases/download/v1.2.0/rvc6d_lmo_mm.tar.gz) (8 weights) or the [T-LESS specialist bundle](https://github.com/forever678-arch/RVC6D/releases/download/v1.2.0/rvc6d_tless_mm.tar.gz) (30 weights) and extract the bundle to **checkpoints/**. Each **XX.pt** is indexed by its two-digit BOP object ID. The archives include the CAD sample table used by the specialist evaluator and checksums for the weight files.

```bash
tar -xzf rvc6d_lmo_mm.tar.gz -C checkpoints
python tools/evaluate_bop_detections.py \
  --dataset lmo --dataset_root data/lmo \
  --specialist-dir checkpoints/rvc6d_lmo_mm \
  --detections data/detections/lmo.json \
  --output_csv evaluation/rvc6d-mm_lmo-test.csv
```

For T-LESS, use **tless**, **data/tless**, the T-LESS bundle, and the corresponding detections and output filename. The evaluator dispatches each detection to its object's resident model, preserves detection order in the export, and uses the same per-image timing boundaries as RVC6D-SM. Add **--object_id 5** to evaluate only LM-O Cat. When scoring a single-object export, filter the BOP target JSON to that object as well.

To train a specialist, initialize it from the shared model and filter training and validation by BOP object ID. This example fine-tunes LM-O Cat for 10 epochs.

```bash
LMO_ROOT=data/lmo python train.py \
  --dataset lmo --object_id 5 --experiment lmo-cat \
  --warm_start checkpoints/rvc6d_lmo.pt \
  --train_splits train_pbr train --real_sampling_ratio 0.05 \
  --nepoch 10 --learning_rate 1.2247e-4 \
  --outf_override experiments/lmo-cat
```

For T-LESS, set **TLESS_ROOT=data/tless**, use **--dataset tless**, pass an object ID from 1 to 30, initialize with **checkpoints/rvc6d_tless.pt**, and use **--train_splits train_pbr train_primesense**. Training requires the BOP CAD meshes and the corresponding **classes.txt**. The best validation checkpoint is exported as **XX.pt** alongside the training checkpoint. Place newly trained specialists in a separate directory and point **--specialist-dir** at it. You can use the matching released **cad_points.npy** or provide the dataset meshes and **classes.txt** for runtime CAD sampling.

## FoundationPose extensions

**RVC6D-SM + FoundationPose** and **RVC6D-MM + FoundationPose** use the respective base estimates as initialization and apply five iterations of FoundationPose RefineNet. The refinement stage preserves the original detections and confidence scores and updates rotation and translation. It uses a single shared refiner for all objects. No additional RVC6D training is needed.

Set up the [official FoundationPose environment](https://github.com/NVlabs/FoundationPose#data-prepare) and download its RefineNet bundle. Place **config.yml** and **model_best.pth** under **FoundationPose/weights/2023-10-28-18-33-37/**. Provide the BOP CAD meshes in their original object coordinate frames. The script uses **models/** on LM-O and **models_cad/** on T-LESS by default. Use **--models-dir** to select a different mesh directory. Run the refinement commands in the FoundationPose environment.

```bash
# Generate each input CSV and its matching JSON with evaluate_bop_detections.py.
# The shared command uses the default weights. The per-object command uses --specialist-dir.
for mode in sm mm; do
  base="evaluation/rvc6d-${mode}_lmo-test"
  python tools/refine_bop_foundationpose.py \
    --dataset lmo --dataset-root data/lmo \
    --foundationpose-root /path/to/FoundationPose \
    --input-csv "$base.csv" --input-report "${base}_report.json" \
    --output-csv "evaluation/rvc6d-${mode}-foundationpose_lmo-test.csv"
done
```

For T-LESS, use **tless**, **data/tless**, and the corresponding T-LESS filenames. The output is a BOP CSV and a JSON timing report. The report adds the separately measured RefineNet stage to the base pose latency. The detection-inclusive time adds the detection record once. RGB-D file decoding, mesh and model initialization, and warm-up are outside the timing interval.

| Variant | LM-O BOP19 AR (%) | T-LESS BOP19 AR (%) |
| --- | ---: | ---: |
| RVC6D-SM + FoundationPose | 76.57 | 86.64 |
| RVC6D-MM + FoundationPose | 77.43 | 87.29 |

These values are from the reference RTX 5090 runs with BOP23 default detections.

## Reference results

The revised RVC6D-SM model has approximately **2.45 M parameters** and **4.05 GFLOPs per 128 × 128 object crop** under the PyTorch profiler convention. These reference figures are from the RTX 5090 comparison runs using BOP23 default detections. The included evaluator can reproduce the protocol on a new installation.

| Dataset | BOP19 AR (%) | Pose latency (ms/image) | With detection record (ms/image) |
| --- | ---: | ---: | ---: |
| LM-O | 69.87 | 6.29 | 87.86 |
| T-LESS | 74.94 | 6.15 | 88.67 |

LM-O scoring covers 1,445 official targets. T-LESS scoring covers 6,423 official targets, with 6,422 poses exported from the default detections in the reference run. The timings depend on hardware, driver, and software versions.

## Repository layout

- **models/** contains the pose network and its training objective.
- **checkpoints/** contains the revised EMA weights and their matching object caches.
- **tools/evaluate_bop_detections.py** is the common evaluation and timing entry point.
- **tools/build_preprocess.sh** builds the optional native preprocessing extension.
- **train.py** provides the training entry point. Use **python train.py --help** to inspect its options.

See [LICENSE](LICENSE) for licensing and [CITATION.cff](CITATION.cff) for citation metadata.
