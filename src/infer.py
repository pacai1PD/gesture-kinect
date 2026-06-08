"""实时推理（Windows：Kinect / 摄像头 + MediaPipe + 分类）"""

from __future__ import annotations

import argparse
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from src.capture import FrameSource
from src.landmarks import HandLandmarkExtractor
from src.model import build_model
from src.utils import get_device, load_config, project_root, resolve_path


def draw_chinese_text(image, text, position, font_size=24, color=(0, 255, 0)):
    """使用 PIL 在图像上绘制中文文本（避免 OpenCV 中文显示问号问题）"""
    image_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image_pil)
    try:
        font = ImageFont.truetype("simhei.ttf", font_size)
    except:
        try:
            font = ImageFont.truetype("msyh.ttc", font_size)
        except:
            font = ImageFont.load_default()
    draw.text(position, text, font=font, fill=color)
    return cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model_type = ckpt.get("model_type", "mlp")
    cfg = ckpt.get("config", {})
    model_cfg = cfg.get("model", {})
    model = build_model(
        model_type=model_type,
        hidden_dims=model_cfg.get("hidden_dims", [128, 64]),
        dropout=model_cfg.get("dropout", 0.3),
        num_classes=model_cfg.get("num_classes", 10),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


def run_infer(
    checkpoint: str | None = None,
    source: str | int | None = None,
    webcam_index: int = 0,
    confidence_threshold: float = 0.5,
    cfg: dict | None = None,
) -> None:
    cfg = cfg or load_config()
    infer_cfg = cfg.get("infer", {})
    mp_cfg = cfg.get("mediapipe", {})
    cap_cfg = cfg.get("capture", {})

    root = project_root()
    ckpt_path = resolve_path(checkpoint or infer_cfg.get("checkpoint", "models/best.pt"))
    if not ckpt_path.exists():
        print(f"错误: 未找到模型 {ckpt_path}\n请先运行 train.py 训练模型。", file=sys.stderr)
        sys.exit(1)

    device = get_device()
    print(f"加载模型: {ckpt_path} | 设备: {device}")
    model, _ = load_checkpoint(ckpt_path, device)

    fs = FrameSource(
        source=source,
        webcam_index=webcam_index or cap_cfg.get("webcam_index", 0),
    )
    mode = fs.open()
    print(f"视频源: {mode}")

    threshold = confidence_threshold or infer_cfg.get("confidence_threshold", 0.5)

    with HandLandmarkExtractor(
        static_image_mode=False,
        max_num_hands=mp_cfg.get("max_num_hands", 1),
        min_detection_confidence=mp_cfg.get("min_detection_confidence", 0.7),
        min_tracking_confidence=mp_cfg.get("min_tracking_confidence", 0.5),
    ) as extractor:
        print("按 q 或 ESC 退出")
        try:
            while True:
                ok, frame = fs.read()
                if not ok or frame is None:
                    time.sleep(0.01)
                    continue

                vec, annotated = extractor.extract_and_draw(frame)
                label_text = "无手"
                conf_text = ""

                if vec is not None:
                    x = torch.from_numpy(vec).float().unsqueeze(0).to(device)
                    with torch.no_grad():
                        logits = model(x)
                        probs = F.softmax(logits, dim=1)[0]
                        conf, pred = probs.max(dim=0)
                        conf_val = conf.item()
                        pred_val = pred.item()
                    if conf_val >= threshold:
                        label_text = f"数字: {pred_val}"
                        conf_text = f"置信度: {conf_val:.2%}"
                    else:
                        label_text = f"不确定 (预测 {pred_val})"
                        conf_text = f"置信度: {conf_val:.2%}"

                annotated = draw_chinese_text(annotated, label_text, (10, 40), font_size=32, color=(0, 255, 0))
                if conf_text:
                    annotated = draw_chinese_text(annotated, conf_text, (10, 80), font_size=24, color=(0, 255, 255))

                cv2.imshow("Gesture Digit Inference", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
        finally:
            fs.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="实时手势数字推理")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--source", type=str, default=None, help="webcam索引 | 视频路径 | kinect")
    parser.add_argument("--webcam", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cap_cfg = cfg.get("capture", {})

    src = None
    if args.source:
        if args.source.lower() == "kinect":
            src = None
        elif args.source.isdigit():
            src = int(args.source)
        else:
            src = args.source

    run_infer(
        checkpoint=args.checkpoint,
        source=src,
        webcam_index=args.webcam if args.webcam is not None else cap_cfg.get("webcam_index", 0),
        confidence_threshold=args.threshold or cfg.get("infer", {}).get("confidence_threshold", 0.5),
        cfg=cfg,
    )
