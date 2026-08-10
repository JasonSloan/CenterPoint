# PointPillars ONNX 导出

当前导出范围为：

```text
PointPillarsScatter 输出的 BEV 伪图像
    → RPN
    → CenterHead
    → 各 task 的原始预测 Tensor
```

体素化、PillarFeatureNet、Scatter、框解码和旋转 NMS 暂不包含在 ONNX 中。
这样可以避开动态体素数量、索引写入和自定义 NMS 算子，获得稳定的标准 ONNX
图。部署端需要在 ONNX 前完成点云预处理和 Scatter，在 ONNX 后完成 sigmoid、
Top-K、框解码与 NMS。

## 导出命令

```bash
python tools/export_onnx.py \
  configs/nusc/pp/nusc_centerpoint_pp_02voxel_two_pfn_10sweep.py \
  work_dirs/你的实验/latest.pth \
  work_dirs/你的实验/centerpoint_bev.onnx \
  --opset 17 \
  --verify
```

如果需要动态 batch：

```bash
python tools/export_onnx.py CONFIG CHECKPOINT OUTPUT --dynamic-batch --verify
```

## 输入

默认 nuScenes PointPillars 配置的输入为：

```text
名称：bev_features
形状：[B, 64, 512, 512]
类型：float32
```

这是 `PointPillarsScatter` 生成的稠密 BEV 伪图像，不是原始点云或 voxel
Tensor。

## 输出

输出名称格式为：

```text
task_0_hm
task_0_reg
task_0_height
task_0_dim
task_0_vel
task_0_rot
task_1_hm
...
```

其中 `hm` 是未经 sigmoid 的 logits。各输出含义为：

- `hm`：类别中心热力图 logits；
- `reg`：中心在热力图网格内的小数偏移；
- `height`：3D 框中心高度；
- `dim`：框尺寸的对数编码；
- `vel`：平面速度；
- `rot`：`sin(yaw)` 和 `cos(yaw)`。

脚本会把输入形状、输出名称和各 task 类别写入 ONNX metadata。`--verify`
会使用 ONNX Runtime 对比所有 ONNX 输出与 PyTorch 输出。
