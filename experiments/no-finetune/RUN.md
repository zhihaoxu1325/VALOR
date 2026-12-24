# Running the pilot

| Model | Implementation | Run logs | Rank files and measurements |
|---|---|---|---|
| ResNet-50 | [src](./src) | [logs](./logs) | [results](./results) |
| MobileNetV2 | [src](extra/mobile/src) | [logs](extra/mobile/logs) | [results](extra/mobile/results) |
| ArcFace | [src](extra/face/src) | [logs](extra/face/logs) | [results](extra/face/results) |
| YOLOv4 | [src](extra/yolo/src) | [logs](extra/yolo/logs) | [results](extra/yolo/results) |

Run `python verify.py` in this directory to check the CSV calculations and rank hashes with the standard library. The [protocol](extra/PROTOCOL.md) describes calibration, selection, search budgets, signal scope and diagnostic checks. Each model has a data/manifest.csv split record. Shared rank assignments can reuse an evaluation.

### Rebuild the tables from saved outputs

Extract the [release ZIP](https://github.com/zhihaoxu1325/VALOR/releases/tag/no-finetune-v1) to a fresh directory. It adds prediction files, labels or image IDs, Fisher summaries, layer counts, Spike records and compressed traces. Use Python 3.12 with NumPy installed (see [recorded environment](extra/packages.txt)). Run from the extracted root in a disposable copy, as reports and some logs are rewritten.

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
