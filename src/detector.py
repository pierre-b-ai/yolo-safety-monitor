from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from ultralytics import YOLO


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    box_xyxy: tuple[int, int, int, int]
    foot_point: tuple[int, int]
    track_id: Optional[int] = None


class YoloDetector:
    def __init__(self, model_name: str = "yolo11n.pt"):
        """
        Loads a YOLO model.

        yolo11n.pt is small and fast.
        It will be downloaded automatically by Ultralytics on first run.
        """
        self.model = YOLO(model_name)

    def reset_tracker(self) -> None:
        """
        Resets tracker state between videos when possible.

        Ultralytics keeps tracker state internally when persist=True.
        This helper avoids track IDs leaking from one processed video to another.
        """
        try:
            predictor = getattr(self.model, "predictor", None)

            if predictor is None:
                return

            trackers = getattr(predictor, "trackers", None)

            if trackers is None:
                return

            for tracker in trackers:
                if hasattr(tracker, "reset"):
                    tracker.reset()

        except Exception:
            # Non-critical. Tracking will still work even if reset fails.
            pass

    def _boxes_to_person_detections(self, result) -> List[Detection]:
        detections: List[Detection] = []

        if result is None:
            return detections

        names = result.names

        for box in result.boxes:
            class_id = int(box.cls[0])
            class_name = names[class_id]
            confidence = float(box.conf[0])

            if class_name != "person":
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

            foot_x = int((x1 + x2) / 2)
            foot_y = int(y2)

            track_id = None

            if getattr(box, "id", None) is not None:
                try:
                    track_id = int(box.id[0])
                except Exception:
                    track_id = None

            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidence,
                    box_xyxy=(x1, y1, x2, y2),
                    foot_point=(foot_x, foot_y),
                    track_id=track_id,
                )
            )

        return detections

    def detect_persons(
        self,
        image_rgb: np.ndarray,
        confidence_threshold: float = 0.35,
    ) -> List[Detection]:
        """
        Runs YOLO inference and returns only person detections.

        This is detection-only: no persistent track IDs.
        Used for image mode.
        """
        results = self.model.predict(
            source=image_rgb,
            conf=confidence_threshold,
            verbose=False,
        )

        if not results:
            return []

        return self._boxes_to_person_detections(results[0])

    def track_persons(
        self,
        image_rgb: np.ndarray,
        confidence_threshold: float = 0.35,
        tracker: str = "bytetrack.yaml",
        persist: bool = True,
    ) -> List[Detection]:
        """
        Runs YOLO tracking and returns person detections with temporary track IDs.

        This is used for video mode.

        The system does not identify people.
        It only assigns temporary tracking IDs across frames.
        """
        results = self.model.track(
            source=image_rgb,
            conf=confidence_threshold,
            tracker=tracker,
            persist=persist,
            verbose=False,
        )

        if not results:
            return []

        return self._boxes_to_person_detections(results[0])