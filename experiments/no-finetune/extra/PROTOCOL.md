## 本轮口径

* 用相同的卷积和全连接 MAC 至少降低 20% 的门槛。FLOPs 按 2×MAC 统计，未包含归一化、残差、非线性、解码、NMS。ALDS-1g 为单组谱误差分配，BSR-beam 是带预算桶的联合搜索，LCNN-C 仅压缩步，VALOR 使用经验 Fisher 耦合、简化的 BOHB 搜索和独立选模集。属于重建版的单种子小样本测试，不能当作原论文复现。没有上板或测延迟。
* 两个分类模型使用相同的 1000 张测试图片，另有 256 张校准、128 张选模，按各自 torchvision V2 预处理。MobileNetV2 的 17 个深度卷积不分解但计入成本。MobileNetV2 多个方案发生输出坍缩，尤其 η=256 的 VALOR 末两层卷积均为秩 1，1000 张图得到完全相同的 logits。诊断文件 mobile/results/diagnostic.csv 仅使用选模集。
* ArcFace 使用 buffalo_l 的 112×112 iResNet-50 识别模型，LFW 对齐图随机取 500 正对、500 负对。另各用 32 对做校准及选模，图片哈希互斥。验证按余弦相似度，阈值在校准集寻优取中位数；Fisher 与选模用固定中心 0.3 的二分类损失。未用标准十折，不能与完整 LFW 成绩直接比较。
* YOLOv4 使用 Darknet 原权重，COCO val2017 中 500 张测试图，另各 32 张校准和选模。直接缩放至 320×320，输出三尺度。置信度阈值 0.001，按类 NMS IoU 0.5，每图最多 100 个检测，pycocotools 计算 AP。梯度与候选损失只使用目标置信度和匹配锚框的类别损失，未加入框回归。ArcFace 和 YOLOv4 各档 192 个提案，4/12/32 级 Fisher；两个分类模型为 384 个、16/64/256。相同秩方案可复用已评估模型，记录于日志。
* Spike 用 SEW=32，VLEN/LMUL 从 128/1 到 1024/8，最后两档超出原论文 VLEN。实测非零数据上各个 K 的点积循环退休指令和向量子集（含 vsetvli），按每层输出数加权。只覆盖该实现的乘加路径，不代表 TVM 整网执行，不能推算延迟。
* 每个模型下 results/per_eta.csv 是分档表，results/counts、spike、rvv、*.ranks.json、*.pred.csv、*.coco.json 可追溯对应输入、预测与计数。原 ResNet-50 的结果在上一级。各模型 logs/check.log 记录全秩对照，logs/gram_check.log 是出现矩阵乘法浮点告警后以双精度独立重算三个样本的检查。依赖见 packages.txt，原始文件摘要在 sources.sha256。未修改论文或个人主页。
