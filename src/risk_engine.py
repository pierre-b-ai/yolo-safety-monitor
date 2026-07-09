from dataclasses import dataclass
from typing import List

from src.detector import Detection
from src.zones import (
    Polygon,
    Point,
    get_bottom_box_points,
    point_in_polygon,
)


@dataclass
class RiskResult:
    detection: Detection
    inside_zone: bool
    warning_zone_overlap: bool
    risk_level: str
    message: str
    checked_points: List[Point]
    bottom_points_inside_count: int


def evaluate_risks(
    detections: List[Detection],
    risk_zone: Polygon,
) -> List[RiskResult]:
    """
    Applies geometric risk rules on YOLO person detections.

    Strict ground-contact rule:
    - HIGH if the bottom-center point is inside the risk zone.
    - HIGH if at least 2 of the 3 bottom points are inside the risk zone.
    - WARNING if only 1 bottom point is inside the risk zone.
    - OK otherwise.

    The rule is intentionally based on the lower points of the bounding box,
    used as a proxy for ground contact.

    The full bounding box is not used for risk classification, because it can
    create false positives when only the upper body visually overlaps the zone.
    """
    results: List[RiskResult] = []

    for detection in detections:
        bottom_points = get_bottom_box_points(detection.box_xyxy)

        bottom_left = bottom_points[0]
        bottom_center = bottom_points[1]
        bottom_right = bottom_points[2]

        bottom_points_inside = [
            point_in_polygon(bottom_left, risk_zone),
            point_in_polygon(bottom_center, risk_zone),
            point_in_polygon(bottom_right, risk_zone),
        ]

        inside_count = sum(bottom_points_inside)
        center_inside = bottom_points_inside[1]

        if center_inside or inside_count >= 2:
            risk_level = "HIGH"
            message = "Ground contact is clearly inside the risk zone"
            inside_zone = True
            warning_zone_overlap = False

        elif inside_count == 1:
            risk_level = "WARNING"
            message = "Partial ground contact with the risk zone"
            inside_zone = False
            warning_zone_overlap = True

        else:
            risk_level = "OK"
            message = "Person outside risk zone"
            inside_zone = False
            warning_zone_overlap = False

        results.append(
            RiskResult(
                detection=detection,
                inside_zone=inside_zone,
                warning_zone_overlap=warning_zone_overlap,
                risk_level=risk_level,
                message=message,
                checked_points=bottom_points,
                bottom_points_inside_count=inside_count,
            )
        )

    return results


def get_display_person_id(result: RiskResult, fallback_id: int) -> int:
    """
    Uses tracker ID when available, otherwise falls back to frame-local index.
    """
    if result.detection.track_id is not None:
        return result.detection.track_id

    return fallback_id


def risk_results_to_table(results: List[RiskResult]) -> list[dict]:
    """
    Converts risk results to a table-friendly format.
    """
    rows = []

    for idx, result in enumerate(results, start=1):
        detection = result.detection
        person_id = get_display_person_id(result, idx)

        rows.append(
            {
                "person_id": person_id,
                "track_id": detection.track_id,
                "risk_level": result.risk_level,
                "bottom_points_inside": result.bottom_points_inside_count,
                "inside_risk_zone": result.inside_zone,
                "zone_overlap_warning": result.warning_zone_overlap,
                "yolo_person_confidence": round(detection.confidence, 3),
                "checked_bottom_points": result.checked_points,
                "foot_point": detection.foot_point,
                "box_xyxy": detection.box_xyxy,
                "message": result.message,
            }
        )

    return rows