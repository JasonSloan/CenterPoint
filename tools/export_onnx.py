"""将 CenterPoint-PointPillars 的 BEV 网络导出为 ONNX。"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from det3d.models import build_detector
from det3d.torchie import Config
from det3d.torchie.trainer import load_checkpoint


HEAD_ORDER = ("hm", "reg", "height", "dim", "vel", "rot")


class PointPillarsBEVWrapper(nn.Module):
    """封装 RPN 和 CenterHead，使其具有稳定的 ONNX 输入输出接口。"""

    def __init__(self, model):
        super().__init__()
        self.neck = model.neck
        self.bbox_head = model.bbox_head

        output_names = []
        for task_id, task in enumerate(self.bbox_head.tasks):
            for head_name in HEAD_ORDER:
                if hasattr(task, head_name):
                    output_names.append(f"task_{task_id}_{head_name}")
        self.output_names = output_names

    def forward(self, bev_features):
        features = self.neck(bev_features)
        predictions, _ = self.bbox_head(features)
        outputs = []
        for task_prediction in predictions:
            for head_name in HEAD_ORDER:
                if head_name in task_prediction:
                    outputs.append(task_prediction[head_name])
        return tuple(outputs)


def parse_args():
    parser = argparse.ArgumentParser(
        description="导出 CenterPoint-PointPillars 的 RPN 与 CenterHead 为 ONNX"
    )
    parser.add_argument("config", help="PointPillars 配置文件")
    parser.add_argument("checkpoint", help="训练得到的 .pth 权重")
    parser.add_argument("output", help="输出的 .onnx 文件")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset 版本")
    parser.add_argument("--batch-size", type=int, default=1, help="导出示例 batch 大小")
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], default="cpu", help="执行导出的设备"
    )
    parser.add_argument(
        "--dynamic-batch", action="store_true", help="将 batch 维声明为动态维度"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="使用 ONNX Runtime 对比 ONNX 与 PyTorch 输出",
    )
    return parser.parse_args()


def get_bev_input_shape(cfg, batch_size):
    model_cfg = cfg.model
    if model_cfg.type != "PointPillars":
        raise ValueError(
            f"当前脚本只支持 PointPillars，配置中的模型类型为 {model_cfg.type}"
        )

    point_cloud_range = np.asarray(cfg.voxel_generator.range, dtype=np.float64)
    voxel_size = np.asarray(cfg.voxel_generator.voxel_size, dtype=np.float64)
    grid_size = np.rint(
        (point_cloud_range[3:6] - point_cloud_range[:3]) / voxel_size
    ).astype(np.int64)

    channels = int(model_cfg.neck.num_input_features)
    width, height = int(grid_size[0]), int(grid_size[1])
    return batch_size, channels, height, width


def add_metadata(output_path, cfg, input_shape, output_names):
    import onnx

    onnx_model = onnx.load(str(output_path))
    metadata = {
        "export_scope": "PointPillarsScatter output -> RPN -> CenterHead raw outputs",
        "input_name": "bev_features",
        "input_shape": json.dumps(list(input_shape)),
        "output_names": json.dumps(output_names),
        "class_names_by_task": json.dumps(
            [list(task.class_names) for task in cfg.tasks], ensure_ascii=False
        ),
        "heatmap_note": "hm is raw logits; apply sigmoid during post-processing",
    }
    for key, value in metadata.items():
        item = onnx_model.metadata_props.add()
        item.key = key
        item.value = value
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, str(output_path))


def verify_with_onnxruntime(wrapper, dummy_input, output_path, output_names):
    import onnxruntime as ort

    with torch.no_grad():
        torch_outputs = [output.cpu().numpy() for output in wrapper(dummy_input)]

    session = ort.InferenceSession(
        str(output_path), providers=["CPUExecutionProvider"]
    )
    onnx_outputs = session.run(
        output_names, {"bev_features": dummy_input.cpu().numpy()}
    )

    for name, torch_output, onnx_output in zip(
        output_names, torch_outputs, onnx_outputs
    ):
        np.testing.assert_allclose(
            onnx_output, torch_output, rtol=1e-3, atol=1e-4
        )
        max_error = float(np.max(np.abs(onnx_output - torch_output)))
        print(f"验证通过: {name}, 最大绝对误差={max_error:.6g}")


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 --device cuda，但当前环境没有可用 CUDA 设备")
    device = torch.device(args.device)

    model = build_detector(cfg.model, train_cfg=None, test_cfg=cfg.test_cfg)
    load_checkpoint(model, args.checkpoint, map_location="cpu", strict=False)
    model.eval().to(device)

    wrapper = PointPillarsBEVWrapper(model).eval().to(device)
    input_shape = get_bev_input_shape(cfg, args.batch_size)
    dummy_input = torch.randn(input_shape, dtype=torch.float32, device=device)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dynamic_axes = None
    if args.dynamic_batch:
        dynamic_axes = {"bev_features": {0: "batch"}}
        dynamic_axes.update({name: {0: "batch"} for name in wrapper.output_names})

    with torch.no_grad():
        sample_outputs = wrapper(dummy_input)
    if len(sample_outputs) != len(wrapper.output_names):
        raise RuntimeError("输出 Tensor 数量与输出名称数量不一致")

    print(f"输入: bev_features {input_shape}")
    for name, output in zip(wrapper.output_names, sample_outputs):
        print(f"输出: {name} {tuple(output.shape)}")

    torch.onnx.export(
        wrapper,
        dummy_input,
        str(output_path),
        input_names=["bev_features"],
        output_names=wrapper.output_names,
        dynamic_axes=dynamic_axes,
        opset_version=args.opset,
        do_constant_folding=True,
        export_params=True,
        dynamo=False,
    )
    add_metadata(output_path, cfg, input_shape, wrapper.output_names)
    print(f"ONNX 已保存到: {output_path}")

    if args.verify:
        verify_with_onnxruntime(
            wrapper, dummy_input, output_path, wrapper.output_names
        )


if __name__ == "__main__":
    main()
