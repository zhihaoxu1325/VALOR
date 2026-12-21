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

[All 140 measurements](experiments/no-finetune/extra/all_models.csv) · [Means](experiments/no-finetune/extra/mean.csv) · [中文实验记录](experiments/no-finetune/extra/REPORT.md) · [Code and logs](experiments/no-finetune/README.md#experiment-files) · [Download archive and SHA-256](https://github.com/zhihaoxu1325/VALOR/releases/tag/no-finetune-v1)

# Scripts

This folder contains runnable helper scripts for the VALOR pipeline.

## run_optimization.py

Runs the optimization pipeline for an ONNX model.

```bash
python scripts/run_optimization.py
```

Update the paths and model input shape inside the script before running.
