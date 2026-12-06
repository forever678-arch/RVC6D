# RTX 5090 reference benchmarks

These reports pair the local BOP19 scores and measurements used for the released configurations. All runs used the official target lists and BOP23 GDRNPPDet-PBRReal detections. The T-LESS scores cover the full target list, with 6,422 poses exported for 6,423 targets.

| Dataset | Configuration | BOP19 AR (%) | Pose (ms/image) | With detection record (ms/image) | Report |
|---|---|---:|---:|---:|---|
| LM-O | RVC6D-SM | 69.87 | 6.29 | 87.86 | [JSON](benchmarks/rtx5090/rvc6d-sm-lmo.json) |
| LM-O | RVC6D-MM | 71.15 | 24.93 | 106.50 | [JSON](benchmarks/rtx5090/rvc6d-mm-lmo.json) |
| LM-O | RVC6D-SM + FoundationPose | 76.57 | 304.57 | 386.14 | [JSON](benchmarks/rtx5090/rvc6d-sm-foundationpose-lmo.json) |
| LM-O | RVC6D-MM + FoundationPose | 77.43 | 311.08 | 392.65 | [JSON](benchmarks/rtx5090/rvc6d-mm-foundationpose-lmo.json) |
| T-LESS | RVC6D-SM | 74.94 | 6.15 | 88.67 | [JSON](benchmarks/rtx5090/rvc6d-sm-tless.json) |
| T-LESS | RVC6D-MM | 76.46 | 17.94 | 100.45 | [JSON](benchmarks/rtx5090/rvc6d-mm-tless.json) |
| T-LESS | RVC6D-SM + FoundationPose | 86.64 | 272.29 | 354.80 | [JSON](benchmarks/rtx5090/rvc6d-sm-foundationpose-tless.json) |
| T-LESS | RVC6D-MM + FoundationPose | 87.29 | 289.92 | 372.44 | [JSON](benchmarks/rtx5090/rvc6d-mm-foundationpose-tless.json) |

The pose interval begins with decoded RGB-D data and supplied detections. It ends when final poses are restored and includes preprocessing, data transfers, inference, decoding, and refinement where used. The detection-inclusive interval adds the time stored in the supplied detection file. Image loading, decoding, model initialization, and warm-up are outside the measured interval.

The standalone RVC6D-MM timing reports retain both measured repeats. The table and JSON means use the first repeat, which is the base timing used by the extension. The RVC6D-MM accuracy and refinement reports use the final predictions with corrected BOP translation units.

The complexity fields report the separately profiled network cost. Base counts cover one shared pose network or one object-specific pose network. GFLOPs are per target crop and cover the operators supported by the PyTorch FLOPs profiler. The FoundationPose reports include the shared RefineNet parameter count once and add five profiled refiner forward passes to the per-target base computation.

See the [evaluation commands](README.md#bop19-evaluation-and-timing) and [FoundationPose setup](README.md#foundationpose-extensions) for reproduction.
