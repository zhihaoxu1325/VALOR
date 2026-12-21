# VALOR

## Pilot results without fine-tuning · 未微调

**No post-compression fine-tuning or batch normalization recalibration.** This independent reimplementation uses small evaluation subsets and a single seed (855). These pilot measurements are separate from the paper's reported results.

Each row averages seven settings of η (4, 8, 16, 32, 64, 128, 256) with equal weight. Loss is original minus compressed score in percentage points or AP points. Reductions are relative to the original at each η.

| Model | Method | Original | Compressed (未微调) | Loss (pts) | FLOPs ↓ % | Instructions ↓ % | RVV only ↓ % |
|:--|:--|--:|--:|--:|--:|--:|--:|
| ResNet-50 | SVD | 80.80 | 21.90 | 58.90 | 20.42 | 8.20 | 11.55 |
| ResNet-50 | ALDS-1g | 80.80 | 27.60 | 53.20 | 20.00 | 11.65 | 14.33 |
| ResNet-50 | BSR-beam | 80.80 | 31.40 | 49.40 | 20.05 | 14.22 | 16.62 |
| ResNet-50 | LCNN-C | 80.80 | 13.30 | 67.50 | 20.01 | 12.12 | 14.51 |
| ResNet-50 | VALOR | 80.80 | 39.70 | 41.10 | 20.01 | 15.14 | 17.48 |
| MobileNetV2 | SVD | 71.20 | 0.20 | 71.00 | 21.08 | 2.38 | 5.53 |
| MobileNetV2 | ALDS-1g | 71.20 | 0.60 | 70.60 | 20.00 | 6.93 | 9.37 |
| MobileNetV2 | BSR-beam | 71.20 | 0.60 | 70.60 | 20.00 | 6.63 | 8.50 |
| MobileNetV2 | LCNN-C | 71.20 | 0.20 | 71.00 | 20.16 | 4.38 | 5.52 |
| MobileNetV2 | VALOR | 71.20 | 0.20 | 71.00 | 20.04 | 9.41 | 11.88 |
| ArcFace | SVD | 99.80 | 87.50 | 12.30 | 20.17 | 14.27 | 17.15 |
| ArcFace | ALDS-1g | 99.80 | 88.20 | 11.60 | 20.00 | 15.67 | 17.58 |
| ArcFace | BSR-beam | 99.80 | 98.70 | 1.10 | 20.08 | 15.96 | 17.75 |
| ArcFace | LCNN-C | 99.80 | 68.00 | 31.80 | 20.00 | 16.25 | 17.73 |
| ArcFace | VALOR | 99.80 | 97.53 | 2.27 | 20.01 | 16.23 | 17.97 |
| YOLOv4 | SVD | 43.26 | 5.90 | 37.36 | 20.30 | 10.03 | 13.84 |
| YOLOv4 | ALDS-1g | 43.26 | 11.37 | 31.90 | 20.00 | 15.73 | 17.61 |
| YOLOv4 | BSR-beam | 43.26 | 39.47 | 3.79 | 20.02 | 16.05 | 17.89 |
| YOLOv4 | LCNN-C | 43.26 | 36.64 | 6.62 | 20.00 | 15.84 | 17.63 |
| YOLOv4 | VALOR | 43.26 | 39.02 | 4.24 | 20.00 | 16.98 | 18.47 |

- **ResNet-50 and MobileNetV2** use ImageNet-1K Top-1 (%) on the same 1,000 images. MobileNetV2 accuracy collapsed across methods. At η = 256, VALOR produced identical logits for all 1,000 images.
- **ArcFace** uses verification accuracy (%) on 1,000 balanced LFW pairs with a separately calibrated threshold. **YOLOv4** uses COCO AP@[.50:.95] on 500 validation images at 320 × 320.
- **Cost scope** covers convolution and linear layers. FLOPs count two operations per MAC. Instruction estimates weight Spike FP32 dot-product counts by output size. RVV includes vector configuration instructions. These measurements exclude full-graph execution and board latency.
- **Method scope** includes single-group ALDS-1g, a budgeted BSR beam search, compression-only LCNN-C and a reconstructed VALOR search with a simplified BOHB procedure.

[All 140 measurements](extra/all_models.csv) · [Means](extra/mean.csv) · [中文实验记录](extra/REPORT.md) · [Code and logs](README.md#experiment-files) · [Download archive and SHA-256](https://github.com/zhihaoxu1325/VALOR/releases/tag/no-finetune-v1)

## Experiment files

| Model | Implementation | Run logs | Rank files and measurements |
|---|---|---|---|
| ResNet-50 | [src](./src) | [logs](./logs) | [results](./results) |
| MobileNetV2 | [src](extra/mobile/src) | [logs](extra/mobile/logs) | [results](extra/mobile/results) |
| ArcFace | [src](extra/face/src) | [logs](extra/face/logs) | [results](extra/face/results) |
| YOLOv4 | [src](extra/yolo/src) | [logs](extra/yolo/logs) | [results](extra/yolo/results) |

Run `python verify.py` in this directory to check the CSV calculations and rank hashes with the standard library. The [protocol](extra/PROTOCOL.md) describes calibration, selection, search budgets, signal scope and diagnostic checks. Each model has a data/manifest.csv split record. Shared rank assignments can reuse an evaluation.

### Rebuild the tables from saved outputs

Extract the release ZIP to a fresh directory. It adds prediction files, labels or image IDs, Fisher summaries, layer counts, Spike records and compressed traces. Use Python 3.12 with NumPy installed (see [recorded environment](extra/packages.txt)). Run from the extracted root in a disposable copy, as reports and some logs are rewritten.

```bash
export CACHE_ROOT="$PWD/../valor-scratch"
bash run.sh verify
bash extra/verify.sh
python verify.py
```

The checks reuse stored Spike counts and YOLOv4 metrics. Independently recomputing COCO AP requires the matching annotations and pycocotools. Use evaluate in extra/yolo/src/base.py with the saved detections and test image IDs after the first 64 entries.

### Fresh runs

Supply your own authorized inputs. The archive excludes images, weights, exported models, compiled binaries and virtual environments. Use a separate clean copy containing source, configs, scripts and Markdown only. Create empty data, models, logs and results directories under each model root. Set CACHE_ROOT to a fresh absolute scratch path and source env.sh from Bash. Put downloads under $CACHE_ROOT/downloads and weights in the corresponding models folders. Check [additional input hashes](extra/sources.sha256) relative to extra/ for model files and CACHE_ROOT for downloads.

Use the recorded Python packages and place spike and zig on PATH. The original macOS arm64 Spike build used --without-boost and the kernels run with --disable-dtb. The ResNet-50 entry point is `bash run.sh resume`. In extra/mobile run `bash run.sh`. In each of extra/face and extra/yolo run `python src/prepare.py`, `python src/spectrum.py` and `bash ../run_task.sh` in that order. Finish with `bash extra/verify.sh` from the root. Preserve the published snapshot for comparison.

### Input sources

- resnet50.pth — https://download.pytorch.org/models/resnet50-11ad3fa6.pth
- val.parquet — https://huggingface.co/datasets/benjamin-paine/imagenet-1k/resolve/main/data/validation-00000-of-00014.parquet
- spike.tar.gz — https://codeload.github.com/riscv-software-src/riscv-isa-sim/tar.gz/refs/heads/master
- softfloat.tar.gz — https://github.com/ucb-bar/berkeley-softfloat-3

- MobileNetV2 权重 https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth 。验证图片和 ResNet-50 使用同一分片，索引在 mobile/data/manifest.csv。
- ArcFace 权重 https://huggingface.co/immich-app/buffalo_l/resolve/main/recognition/model.onnx 。LFW 直接使用 https://huggingface.co/datasets/LSIbabnikz/lfw_bin 的三个 tar 分片。仅将配对图像用于本地学术评测，不发布数据。face/data/pairs.txt 未参与划分。源 ONNX 输出元数据声明 batch=1，本机用 8 张测试收到尺寸提示，实际输出 8×512，与重建网络最大绝对差 0.00001264。
- YOLOv4 权重 https://github.com/AlexeyAB/darknet/releases/download/yolov4/yolov4.weights 和 https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4.cfg 。COCO 使用 https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip 和 https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip 。

~~~text
11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca  resnet50.pth
d6c34e2ca504b2aa6bb45bfbd7bfb1ca6abc4b3a17e31dce9bdac10ff8e13f1e  val.parquet
2317954507709e48964774ad73bebdf6bc6da99d9f25f20e9369da9644f7ddc3  spike.tar.gz
fe5b8f89b44a706c16d1b780dbc8ea119f6e341c3b8d3b3e0952e0e98ba5a829  softfloat.tar.gz
~~~
