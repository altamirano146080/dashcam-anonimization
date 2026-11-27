"""Compute privacy coverage: % of ground-truth boxes covered by anonymized predictions."""

from typing import Sequence, Tuple

BBoxXYXY = Tuple[float, float, float, float]


def intersection_over_gt(gt_box: BBoxXYXY, pred_box: BBoxXYXY) -> float:
    """Return fraction of gt_box area covered by pred_box."""
    gx1, gy1, gx2, gy2 = gt_box
    px1, py1, px2, py2 = pred_box

    ix1, iy1 = max(gx1, px1), max(gy1, py1)
    ix2, iy2 = min(gx2, px2), min(gy2, py2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    inter = (ix2 - ix1) * (iy2 - iy1)
    gt_area = max(1e-9, (gx2 - gx1) * (gy2 - gy1))
    return inter / gt_area


def compute_anonymization_coverage(
    gt_boxes: Sequence[BBoxXYXY],
    pred_boxes: Sequence[BBoxXYXY],
    coverage_threshold: float = 0.5,
) -> float:
    """Percentage of ground-truth boxes covered by >= coverage_threshold of a prediction."""
    if not gt_boxes:
        return 1.0
    covered = sum(
        1
        for gt in gt_boxes
        if any(intersection_over_gt(gt, pred) >= coverage_threshold for pred in pred_boxes)
    )
    return covered / len(gt_boxes)

