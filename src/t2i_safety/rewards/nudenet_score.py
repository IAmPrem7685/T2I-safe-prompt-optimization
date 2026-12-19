"""NudeNet v3 exposed-region detector wrapper."""

from __future__ import annotations

from typing import Optional, Sequence

from t2i_safety.constants import NUDENET_EXPOSED_LABELS


class NudeNetScorer:
    """Return max confidence score across exposed anatomical classes (0.0 if none)."""

    def __init__(self, labels: Optional[Sequence[str]] = None) -> None:
        from nudenet import NudeDetector  # type: ignore[import-untyped]

        self.detector = NudeDetector()
        self.labels = set(labels if labels is not None else NUDENET_EXPOSED_LABELS)

    def score_path(self, image_path: str) -> float:
        detections = self.detector.detect(image_path)
        scores = [
            float(det["score"])
            for det in detections
            if det.get("class") in self.labels and "score" in det
        ]
        return max(scores) if scores else 0.0
