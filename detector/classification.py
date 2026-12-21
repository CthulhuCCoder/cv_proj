"""Optional YOLO classification for foreground components."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from .contours import DetectedObject


class YoloObjectClassifier:
    """Assign COCO ``person`` and ``car`` labels to motion components.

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

    def annotate(self, frame: np.ndarray, objects: list[DetectedObject]) -> list[DetectedObject]:
        """Return components labeled by the best-overlapping YOLO box."""
        if not objects:
            return objects
        result = self.model.predict(frame, classes=[0, 2], conf=self.confidence, verbose=False)[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return objects

        xyxy = boxes.xyxy.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy().astype(int)
        labels = ["person" if class_id == 0 else "car" for class_id in class_ids]
        annotated = []
        for obj in objects:
            x, y, width, height = obj.bbox
            best_overlap = 0.0
            best_label = "unknown"
            for box, label in zip(xyxy, labels):
                left = max(x, int(box[0]))
                top = max(y, int(box[1]))
                right = min(x + width, int(box[2]))
                bottom = min(y + height, int(box[3]))
                intersection = max(0, right - left) * max(0, bottom - top)
                overlap = intersection / max(1, width * height)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_label = label
            annotated.append(replace(obj, class_label=best_label if best_overlap >= 0.1 else "unknown"))
        return annotated
