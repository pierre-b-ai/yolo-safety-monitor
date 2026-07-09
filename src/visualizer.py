from typing import List

import cv2
import numpy as np

from src.risk_engine import RiskResult, get_display_person_id
from src.zones import Polygon


def _get_color(result: RiskResult) -> tuple[int, int, int]:
    """
    RGB colors because the app works with RGB images.
    """
    if result.risk_level == "HIGH":
        return (255, 0, 0)

    if result.risk_level == "WARNING":
        return (255, 165, 0)

    return (0, 180, 0)


def _get_compact_label(result: RiskResult, display_id: int) -> str:
    """
    Visual labels are intentionally kept generic.

    Tracking IDs can become large or unstable in crowded scenes,
    so they are not displayed on the annotated image/video.
    The CSV can still contain the temporary tracking IDs.
    """
    if result.risk_level == "HIGH":
        return "RISK"

    if result.risk_level == "WARNING":
        return "WARN"

    return "OK"


def _visual_params(image_width: int) -> dict:
    if image_width >= 1600:
        return {
            "box_thickness": 3,
            "zone_thickness": 3,
            "font_scale": 0.75,
            "font_thickness": 2,
            "point_radius": 6,
            "padding_x": 8,
            "padding_y": 6,
        }

    if image_width >= 1000:
        return {
            "box_thickness": 2,
            "zone_thickness": 3,
            "font_scale": 0.60,
            "font_thickness": 2,
            "point_radius": 5,
            "padding_x": 7,
            "padding_y": 5,
        }

    return {
        "box_thickness": 2,
        "zone_thickness": 2,
        "font_scale": 0.50,
        "font_thickness": 1,
        "point_radius": 4,
        "padding_x": 6,
        "padding_y": 4,
    }


def draw_risk_zone(
    image_rgb: np.ndarray,
    polygon: Polygon,
    alpha: float = 0.22,
) -> np.ndarray:
    output = image_rgb.copy()

    if not polygon or len(polygon) < 3:
        return output

    params = _visual_params(output.shape[1])

    overlay = output.copy()
    pts = np.array(polygon, dtype=np.int32)

    cv2.fillPoly(overlay, [pts], color=(255, 0, 0))
    output = cv2.addWeighted(overlay, alpha, output, 1 - alpha, 0)

    cv2.polylines(
        output,
        [pts],
        isClosed=True,
        color=(255, 0, 0),
        thickness=params["zone_thickness"],
    )

    return output


def _draw_label(
    image_rgb: np.ndarray,
    text: str,
    x1: int,
    y1: int,
    color: tuple[int, int, int],
    font_scale: float,
    font_thickness: int,
    padding_x: int,
    padding_y: int,
) -> np.ndarray:
    output = image_rgb
    image_height, image_width = output.shape[:2]

    font = cv2.FONT_HERSHEY_SIMPLEX

    (text_w, text_h), baseline = cv2.getTextSize(
        text,
        font,
        font_scale,
        font_thickness,
    )

    label_width = text_w + 2 * padding_x
    label_height = text_h + 2 * padding_y

    label_x1 = max(0, min(x1, image_width - label_width - 1))
    label_y2 = max(y1 - 4, label_height + 2)
    label_y1 = label_y2 - label_height
    label_x2 = label_x1 + label_width

    cv2.rectangle(
        output,
        (label_x1, label_y1),
        (label_x2, label_y2),
        color,
        thickness=-1,
    )

    cv2.putText(
        output,
        text,
        (label_x1 + padding_x, label_y2 - padding_y),
        font,
        font_scale,
        (255, 255, 255),
        font_thickness,
        cv2.LINE_AA,
    )

    return output


def draw_risk_results(
    image_rgb: np.ndarray,
    results: List[RiskResult],
    show_ok_labels: bool = False,
    compact_labels: bool = True,
) -> np.ndarray:
    """
    Draws bounding boxes, bottom points and compact risk labels.

    - HIGH / WARNING labels are displayed.
    - OK labels are hidden by default to reduce clutter.
    - OK boxes remain visible.
    - If tracking is enabled, labels use stable track IDs.
    """
    output = image_rgb.copy()
    params = _visual_params(output.shape[1])

    for fallback_idx, result in enumerate(results, start=1):
        detection = result.detection
        display_id = get_display_person_id(result, fallback_idx)

        x1, y1, x2, y2 = detection.box_xyxy

        color = _get_color(result)
        label = _get_compact_label(result, display_id)

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            color,
            thickness=params["box_thickness"],
        )

        for point in result.checked_points:
            cv2.circle(
                output,
                point,
                radius=params["point_radius"],
                color=color,
                thickness=-1,
            )

        should_draw_label = result.risk_level in {"HIGH", "WARNING"} or show_ok_labels

        if should_draw_label:
            output = _draw_label(
                image_rgb=output,
                text=label,
                x1=x1,
                y1=y1,
                color=color,
                font_scale=params["font_scale"],
                font_thickness=params["font_thickness"],
                padding_x=params["padding_x"],
                padding_y=params["padding_y"],
            )

    return output