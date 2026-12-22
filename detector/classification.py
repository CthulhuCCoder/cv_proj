"""Motion-gated YOLO detections for the centroid tracker."""

from pathlib import Path

import cv2
import numpy as np

from .contours import DetectedObject


class YoloObjectClassifier:
    """Detect whole people and cars, including when the foreground is fragmented.

    Ultralytics is an optional dependency. The default ``yolo11n.pt`` weights
    are downloaded by Ultralytics on first use when they are not already local.
    """

    def __init__(self, weights: Path | str = "yolo11n.pt", confidence: float = 0.25) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Object classification requires the optional package. Install it with "
                "python -m pip install -e .[classification]"
            ) from exc
        self.model = YOLO(str(weights))
        self.confidence = confidence

    def detect(self, frame: np.ndarray, mask: np.ndarray, min_area: float,
               max_area: float | None) -> list[DetectedObject]:
        if not cv2.countNonZero(mask):
            return []
        result = self.model.predict(frame, classes=[0, 2], conf=self.confidence, iou=0.45, verbose=False)[0]
        if result.boxes is None:
            return []
        return moving_boxes(result.boxes.data.cpu().numpy(), mask, min_area, max_area)


def moving_boxes(boxes: np.ndarray, mask: np.ndarray, min_area: float,
                 max_area: float | None) -> list[DetectedObject]:
    """Use the union of foreground pixels inside each detection, not one ID per contour."""
    height, width = mask.shape
    objects = []
    for x1, y1, x2, y2, _, class_id in boxes:
        x, y = max(0, round(x1)), max(0, round(y1))
        right, bottom = min(width, round(x2)), min(height, round(y2))
        w, h = right - x, bottom - y
        area = w * h
        if w <= 0 or h <= 0 or area < min_area or (max_area is not None and area > max_area):
            continue
        # Ignore motion confined to the box edges, e.g. a passing shadow under a parked car.
        dx, dy = w // 10, h // 10
        inner = mask[y + dy:bottom - dy, x + dx:right - dx]
        if cv2.countNonZero(inner) < 0.05 * inner.size:
            continue
        contour = np.array([[[x, y]], [[right-1, y]], [[right-1, bottom-1]], [[x, bottom-1]]], np.int32)
        label = "person" if class_id == 0 else "car"
        objects.append(DetectedObject(contour, (x, y, w, h), area, (x + w // 2, y + h // 2), label))
    return objects
