"""Interchangeable background models."""

from abc import ABC, abstractmethod

import cv2
import numpy as np

from ..config import DetectorConfig


class BackgroundModel(ABC):
    """Common interface for all foreground segmentation models."""

    @abstractmethod
    def apply(self, frame: np.ndarray) -> np.ndarray:
        """Return an 8-bit foreground mask."""


class OpenCVBackgroundModel(BackgroundModel):
    def __init__(self, subtractor: cv2.BackgroundSubtractor, learning_rate: float) -> None:
        self._subtractor = subtractor
        self._learning_rate = learning_rate
        self._reference: np.ndarray | None = None

    def _camera_shift(self, frame: np.ndarray) -> tuple[int, int]:
        """Estimate small translations only when most of the scene moves together."""
        h, w = frame.shape[:2]
        if min(h, w) < 120:
            return 0, 0
        scale = min(1.0, 640 / max(h, w))
        size = (2 * round(w * scale / 2), 2 * round(h * scale / 2))
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        if small.ndim == 3:
            small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        small = small.astype(np.float32)
        if self._reference is None:
            self._reference = small
            return 0, 0

        shifts = []
        half_w, half_h = size[0] // 2, size[1] // 2
        for y in (0, half_h):
            for x in (0, half_w):
                region = np.s_[y:y + half_h, x:x + half_w]
                shift, score = cv2.phaseCorrelate(self._reference[region], small[region])
                if score >= 0.2:
                    shifts.append(shift)
        if len(shifts) < 3:
            return 0, 0
        median = np.median(shifts, axis=0)
        if np.count_nonzero(np.linalg.norm(shifts - median, axis=1) <= 2) < 3:
            return 0, 0
        dx, dy = median
        if abs(dx) > size[0] * 0.03 or abs(dy) > size[1] * 0.03:
            return 0, 0
        return round(dx * w / size[0]), round(dy * h / size[1])

    def apply(self, frame: np.ndarray) -> np.ndarray:
        dx, dy = self._camera_shift(frame)
        if not dx and not dy:
            return self._subtractor.apply(frame, learningRate=self._learning_rate)
        size = (frame.shape[1], frame.shape[0])
        shift = np.float32([[1, 0, dx], [0, 1, dy]])
        aligned = cv2.warpAffine(frame, shift, size, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_REPLICATE)
        mask = self._subtractor.apply(aligned, learningRate=self._learning_rate)
        # Restore source coordinates for the ROI, YOLO detections and line endpoints.
        return cv2.warpAffine(mask, shift, size, flags=cv2.INTER_NEAREST)


class FrameDifferenceModel(BackgroundModel):
    def __init__(self, threshold: int = 25) -> None:
        self.threshold = threshold
        self.previous: np.ndarray | None = None

    def apply(self, frame: np.ndarray) -> np.ndarray:
        if self.previous is None:
            self.previous = frame.copy()
            return np.zeros_like(frame, dtype=np.uint8)
        difference = cv2.absdiff(frame, self.previous)
        self.previous = frame.copy()
        return cv2.threshold(difference, self.threshold, 255, cv2.THRESH_BINARY)[1]


class RunningAverageModel(BackgroundModel):
    def __init__(self, alpha: float = 0.02, threshold: int = 25) -> None:
        self.alpha = alpha
        self.threshold = threshold
        self.background: np.ndarray | None = None

    def apply(self, frame: np.ndarray) -> np.ndarray:
        source = frame.astype(np.float32)
        if self.background is None:
            self.background = source.copy()
            return np.zeros_like(frame, dtype=np.uint8)
        # Classify against the previous background before adapting it.
        background_u8 = cv2.convertScaleAbs(self.background)
        difference = cv2.absdiff(frame, background_u8)
        cv2.accumulateWeighted(source, self.background, self.alpha)
        return cv2.threshold(difference, self.threshold, 255, cv2.THRESH_BINARY)[1]


def create_background_subtractor(cfg: DetectorConfig) -> BackgroundModel:
    """Create a configured background model behind a small stable factory API."""
    cfg.validate()
    if cfg.method == "mog2":
        return OpenCVBackgroundModel(
            cv2.createBackgroundSubtractorMOG2(
                history=cfg.history,
                varThreshold=cfg.var_threshold,
                detectShadows=cfg.detect_shadows,
            ),
            cfg.learning_rate,
        )
    if cfg.method == "knn":
        return OpenCVBackgroundModel(
            cv2.createBackgroundSubtractorKNN(
                history=cfg.history,
                dist2Threshold=cfg.knn_dist2_threshold,
                detectShadows=cfg.detect_shadows,
            ),
            cfg.learning_rate,
        )
    if cfg.method == "diff":
        return FrameDifferenceModel(cfg.diff_threshold)
    if cfg.method == "running_average":
        return RunningAverageModel(cfg.average_alpha, cfg.diff_threshold)
    raise ValueError(f"Unknown background method: {cfg.method}")
