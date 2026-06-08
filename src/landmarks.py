"""MediaPipe 手部关键点提取与可视化"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from src.utils import ensure_dir, project_root


class HandLandmarkExtractor:
    """从图像提取归一化 21x3 手部关键点。"""

    def __init__(
        self,
        static_image_mode: bool = True,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.5,
    ):
        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._mp_draw = mp.solutions.drawing_utils
        self._mp_styles = mp.solutions.drawing_styles

    def close(self) -> None:
        self._hands.close()

    def __enter__(self) -> "HandLandmarkExtractor":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    @staticmethod
    def normalize_landmarks(landmarks, image_shape: tuple[int, int, int]) -> np.ndarray:
        """将 MediaPipe landmarks 转为相对手腕的归一化 21x3 向量。"""
        h, w = image_shape[:2]
        pts = np.array([[lm.x * w, lm.y * h, lm.z * w] for lm in landmarks.landmark], dtype=np.float32)
        wrist = pts[0].copy()
        pts -= wrist
        span = np.linalg.norm(pts, axis=1).max()
        if span > 1e-6:
            pts /= span
        return pts.flatten()  # 63-dim

    def extract(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        """返回 63 维向量，未检测到手则返回 None。"""
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = self._hands.process(rgb)
        if not result.multi_hand_landmarks:
            return None
        return self.normalize_landmarks(result.multi_hand_landmarks[0], image_bgr.shape)

    def draw(self, image_bgr: np.ndarray, landmarks) -> np.ndarray:
        annotated = image_bgr.copy()
        self._mp_draw.draw_landmarks(
            annotated,
            landmarks,
            self._mp_hands.HAND_CONNECTIONS,
            self._mp_styles.get_default_hand_landmarks_style(),
            self._mp_styles.get_default_hand_connections_style(),
        )
        return annotated

    def extract_and_draw(self, image_bgr: np.ndarray) -> tuple[Optional[np.ndarray], np.ndarray]:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = self._hands.process(rgb)
        annotated = image_bgr.copy()
        vec = None
        if result.multi_hand_landmarks:
            lm = result.multi_hand_landmarks[0]
            annotated = self.draw(image_bgr, lm)
            vec = self.normalize_landmarks(lm, image_bgr.shape)
        return vec, annotated


def process_image_file(
    image_path: Path,
    output_dir: Path,
    extractor: HandLandmarkExtractor,
) -> bool:
    img = cv2.imread(str(image_path))
    if img is None:
        return False
    vec = extractor.extract(img)
    if vec is None:
        return False
    out = output_dir / f"{image_path.stem}.npy"
    np.save(out, vec)
    return True


def batch_extract_from_raw(
    raw_dir: Path | None = None,
    landmarks_dir: Path | None = None,
    cfg: dict | None = None,
) -> tuple[int, int]:
    """从 data/raw/{0-9}/*.jpg 批量提取 landmarks 到 data/landmarks/{0-9}/。"""
    root = project_root()
    raw_dir = raw_dir or root / "data" / "raw"
    landmarks_dir = landmarks_dir or root / "data" / "landmarks"

    mp_cfg = (cfg or {}).get("mediapipe", {})
    ok, fail = 0, 0

    with HandLandmarkExtractor(
        static_image_mode=mp_cfg.get("static_image_mode", True),
        max_num_hands=mp_cfg.get("max_num_hands", 1),
        min_detection_confidence=mp_cfg.get("min_detection_confidence", 0.7),
        min_tracking_confidence=mp_cfg.get("min_tracking_confidence", 0.5),
    ) as ext:
        for label in range(10):
            src = raw_dir / str(label)
            dst = ensure_dir(landmarks_dir / str(label))
            if not src.exists():
                continue
            for img_path in sorted(src.glob("*")):
                if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                    continue
                out = dst / f"{img_path.stem}.npy"
                if out.exists():
                    ok += 1
                    continue
                if process_image_file(img_path, dst, ext):
                    ok += 1
                else:
                    fail += 1
    return ok, fail


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="从原始图像批量提取手部 landmarks")
    parser.add_argument("--raw", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    root = project_root()
    raw = Path(args.raw) if args.raw else root / "data" / "raw"
    out = Path(args.out) if args.out else root / "data" / "landmarks"
    ok, fail = batch_extract_from_raw(raw, out)
    print(f"完成: 成功 {ok}, 失败/无手 {fail}")
