"""Apply privacy-preserving anonymization over detected bounding boxes."""

from typing import Sequence, Tuple
import cv2
import numpy as np


BBoxXYXY = Tuple[int, int, int, int]


def pad_bbox(
    bbox: BBoxXYXY, width: int, height: int, padding_ratio: float = 0.10
) -> BBoxXYXY:
    """Expand a bounding box by padding_ratio while clamping to image bounds."""
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    px = int(bw * padding_ratio)
    py = int(bh * padding_ratio)
    return (
        max(0, x1 - px),
        max(0, y1 - py),
        min(width, x2 + px),
        min(height, y2 + py),
    )


def anonymize_frame(
    frame: np.ndarray,
    boxes: Sequence[BBoxXYXY],
    method: str = "gaussian",
    padding_ratio: float = 0.10,
    kernel_size: int = 51,
    sigma: float = 30.0,
    blocks: int = 12,
) -> np.ndarray:
    """Anonymize all detected regions in a BGR frame."""
    out = frame.copy()
    h, w = out.shape[:2]
    k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1

    for box in boxes:
        x1, y1, x2, y2 = pad_bbox(box, w, h, padding_ratio)
        if x2 <= x1 or y2 <= y1:
            continue
        roi = out[y1:y2, x1:x2]

        if method == "gaussian":
            out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), sigma)
        elif method == "oval_blur":
            blurred = cv2.GaussianBlur(roi, (k, k), sigma)
            rw, rh = x2 - x1, y2 - y1
            mask = np.zeros((rh, rw), dtype=np.float32)
            cv2.ellipse(mask, (rw // 2, rh // 2), (max(1, rw // 2), max(1, rh // 2)), 0, 0, 360, 1.0, -1)
            mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(1.0, min(rw, rh) * 0.08))
            mask_3d = mask[:, :, None]
            out[y1:y2, x1:x2] = (blurred * mask_3d + roi * (1.0 - mask_3d)).astype(np.uint8)
        elif method in ("pixelate", "mosaic"):
            rw, rh = x2 - x1, y2 - y1
            small_w = max(1, min(rw, blocks))
            small_h = max(1, min(rh, blocks))
            temp = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
            out[y1:y2, x1:x2] = cv2.resize(temp, (rw, rh), interpolation=cv2.INTER_NEAREST)
        elif method == "solid":
            out[y1:y2, x1:x2] = 0
        else:
            raise ValueError(f"Unsupported anonymization method: {method}")

    return out

