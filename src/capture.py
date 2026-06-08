"""数据采集（Windows：Kinect 优先，否则摄像头/视频）"""

from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from src.utils import ensure_dir, load_config, project_root


def _try_kinect() -> tuple[object | None, str | None, str | None]:
    """尝试初始化 PyK4A 彩色流。返回 (handle, mode, error_message)。"""
    try:
        import pyk4a
        from pyk4a import Config, PyK4A, ColorResolution

        k4a = PyK4A(
            Config(
                color_resolution=ColorResolution.RES_720P,
                depth_mode=pyk4a.DepthMode.OFF,
                synchronized_images_only=False,
            )
        )
        k4a.start()
        return k4a, "kinect", None
    except Exception as e:
        msg = str(e).strip() or repr(e)
        print(f"[capture] PyK4A 不可用: {msg}", file=sys.stderr)
        return None, None, msg


def _open_webcam(index: int = 0):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return None, None
    return cap, "webcam"


def _open_video(path: str):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None, None
    return cap, f"video:{path}"


class FrameSource:
    """统一帧源。source=None：先 Kinect 再 webcam；kinect_only=True 时不回退摄像头。"""

    def __init__(
        self,
        source: str | int | None = None,
        webcam_index: int = 0,
        kinect_only: bool = False,
    ):
        self._handle = None
        self._mode = None
        self._source_arg = source
        self._webcam_index = webcam_index
        self._kinect_only = kinect_only
        self._kinect_error: str | None = None

    def open(self) -> str:
        if self._source_arg is not None:
            if isinstance(self._source_arg, int) or (
                isinstance(self._source_arg, str) and self._source_arg.isdigit()
            ):
                idx = int(self._source_arg)
                self._handle, self._mode = _open_webcam(idx)
            elif isinstance(self._source_arg, str):
                if Path(self._source_arg).exists():
                    self._handle, self._mode = _open_video(self._source_arg)
                else:
                    self._handle, self._mode, self._kinect_error = _try_kinect()
        else:
            self._handle, self._mode, self._kinect_error = _try_kinect()

        if self._handle is None and self._kinect_only:
            hint = (
                "Kinect 无法打开。请关闭 Azure Kinect Viewer 等占用设备的程序，"
                "拔掉 USB 与电源等待 10 秒后重插（USB 3.0 + 官方电源），"
                "用 Kinect Viewer 确认能出图后再运行本命令。"
            )
            detail = f" ({self._kinect_error})" if self._kinect_error else ""
            raise RuntimeError(hint + detail)

        if self._handle is None:
            self._handle, self._mode = _open_webcam(self._webcam_index)

        if self._handle is None:
            raise RuntimeError("无法打开任何视频源（Kinect / 摄像头 / 视频文件）")
        return self._mode

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._mode == "kinect":
            capture = self._handle.get_capture()
            if capture.color is None:
                return False, None
            # PyK4A BGRA -> BGR
            frame = capture.color[:, :, :3]
            return True, frame
        return self._handle.read()

    def release(self) -> None:
        if self._handle is None:
            return
        if self._mode == "kinect":
            self._handle.stop()
        else:
            self._handle.release()


def save_frame(frame: np.ndarray, label: int, raw_dir: Path) -> Path:
    dest = ensure_dir(raw_dir / str(label))
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = dest / f"{label}_{ts}.jpg"
    cv2.imwrite(str(path), frame)
    return path


def run_capture(
    raw_dir: Path | None = None,
    source: str | int | None = None,
    webcam_index: int = 0,
    kinect_only: bool = False,
) -> None:
    """
    交互式采集。
    按键 0-9：保存当前帧到 data/raw/{label}/
    按键 q / ESC：退出
    """
    root = project_root()
    raw_dir = raw_dir or root / "data" / "raw"
    ensure_dir(raw_dir)

    fs = FrameSource(
        source=source, webcam_index=webcam_index, kinect_only=kinect_only
    )
    mode = fs.open()
    print(f"[capture] 使用源: {mode}")
    print("按键 0-9 保存当前帧 | q/ESC 退出")

    try:
        while True:
            ok, frame = fs.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue

            display = frame.copy()
            cv2.putText(
                display,
                f"Source: {mode} | 0-9:save q:quit",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Gesture Capture", display)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break
            if ord("0") <= key <= ord("9"):
                label = key - ord("0")
                path = save_frame(frame, label, raw_dir)
                print(f"已保存 label={label} -> {path}")

    finally:
        fs.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse

    cfg = load_config()
    cap_cfg = cfg.get("capture", {})

    parser = argparse.ArgumentParser(description="采集手势图像 (Kinect/Webcam/Video)")
    parser.add_argument("--raw", type=str, default=None, help="原始图像目录")
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="kinect(自动) | 摄像头索引 | 视频文件路径",
    )
    parser.add_argument("--webcam", type=int, default=cap_cfg.get("webcam_index", 0))
    args = parser.parse_args()

    root = project_root()
    raw = Path(args.raw) if args.raw else root / "data" / "raw"

    src: str | int | None = None
    kinect_only = False
    if args.source:
        if args.source.lower() == "kinect":
            src = None  # auto try kinect first
            kinect_only = True
        elif args.source.isdigit():
            src = int(args.source)
        else:
            src = args.source

    run_capture(
        raw_dir=raw, source=src, webcam_index=args.webcam, kinect_only=kinect_only
    )
