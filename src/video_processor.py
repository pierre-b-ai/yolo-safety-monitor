from pathlib import Path
from typing import Callable, Optional
import subprocess

import cv2
import pandas as pd
import imageio_ffmpeg

from src.detector import YoloDetector
from src.event_aggregator import aggregate_person_risk_events
from src.io_utils import ensure_output_dir, timestamp
from src.risk_engine import evaluate_risks, risk_results_to_table
from src.visualizer import draw_risk_results, draw_risk_zone
from src.zones import Polygon


def extract_first_frame_rgb(video_path: Path, max_width: int = 1000):
    """
    Extracts the first frame from a video and resizes it for display.
    """
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("Could not open video file.")

    ret, frame_bgr = cap.read()
    cap.release()

    if not ret:
        raise ValueError("Could not read first frame from video.")

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    height, width = frame_rgb.shape[:2]

    if width <= max_width:
        return frame_rgb

    ratio = max_width / width
    new_height = int(height * ratio)

    return cv2.resize(frame_rgb, (max_width, new_height))


def convert_to_browser_compatible_mp4(input_path: Path, output_path: Path) -> Path:
    """
    Converts an OpenCV-generated video to browser-compatible MP4.
    """
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    command = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(input_path),
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]

    subprocess.run(
        command,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    return output_path


def process_video_frame_by_frame(
    video_path: Path,
    detector: YoloDetector,
    risk_zone: Polygon,
    confidence_threshold: float,
    frame_skip: int = 2,
    max_width: int = 1000,
    progress_callback: Optional[Callable[[float], None]] = None,
) -> tuple[Path, Path, dict]:
    """
    Processes a video frame by frame.

    V1 behavior:
    - Uses YOLO tracking to assign temporary stable IDs.
    - Writes annotated video.
    - Writes frame-level CSV.
    - Writes aggregated event-level CSV.
    - Returns the event-level CSV as the main alert CSV.
    """
    ensure_output_dir()

    detector.reset_tracker()

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("Could not open video file.")

    original_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if original_fps <= 0:
        original_fps = 25.0

    ret, first_frame_bgr = cap.read()

    if not ret:
        cap.release()
        raise ValueError("Could not read video frames.")

    first_frame_rgb = cv2.cvtColor(first_frame_bgr, cv2.COLOR_BGR2RGB)
    original_height, original_width = first_frame_rgb.shape[:2]

    if original_width > max_width:
        ratio = max_width / original_width
        output_width = max_width
        output_height = int(original_height * ratio)
    else:
        output_width = original_width
        output_height = original_height

    run_id = timestamp()

    temp_video_path = ensure_output_dir() / f"temp_annotated_video_{run_id}.mp4"
    output_video_path = ensure_output_dir() / f"annotated_video_{run_id}.mp4"
    frame_csv_path = ensure_output_dir() / f"video_frame_log_{run_id}.csv"
    event_csv_path = ensure_output_dir() / f"video_risk_events_{run_id}.csv"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(temp_video_path),
        fourcc,
        original_fps,
        (output_width, output_height),
    )

    if not writer.isOpened():
        cap.release()
        raise ValueError("Could not create output video writer.")

    frame_rows = []
    processed_frames = 0

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    frame_index = 0
    last_risk_results = []

    while True:
        ret, frame_bgr = cap.read()

        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        if frame_rgb.shape[1] != output_width:
            frame_rgb = cv2.resize(frame_rgb, (output_width, output_height))

        if frame_index % frame_skip == 0:
            detections = detector.track_persons(
                image_rgb=frame_rgb,
                confidence_threshold=confidence_threshold,
                tracker="botsort.yaml",
                persist=True,
            )

            risk_results = evaluate_risks(
                detections=detections,
                risk_zone=risk_zone,
            )

            last_risk_results = risk_results
            processed_frames += 1

            timestamp_seconds = frame_index / original_fps

            for row in risk_results_to_table(risk_results):
                row["frame_index"] = frame_index
                row["timestamp_seconds"] = round(timestamp_seconds, 2)
                frame_rows.append(row)

        annotated_rgb = draw_risk_zone(frame_rgb, risk_zone)
        annotated_rgb = draw_risk_results(
            annotated_rgb,
            last_risk_results,
            show_ok_labels=False,
            compact_labels=True,
        )

        annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
        writer.write(annotated_bgr)

        frame_index += 1

        if progress_callback is not None and total_frames > 0:
            progress_callback(min(frame_index / total_frames, 1.0))

    cap.release()
    writer.release()

    if frame_rows:
        frame_df = pd.DataFrame(frame_rows)
        frame_df.to_csv(frame_csv_path, index=False, encoding="utf-8-sig")
    else:
        frame_df = pd.DataFrame()
        frame_df.to_csv(frame_csv_path, index=False, encoding="utf-8-sig")

    event_rows = aggregate_person_risk_events(
        frame_rows=frame_rows,
        max_gap_seconds=max(1.0, frame_skip / original_fps * 3),
    )

    if event_rows:
        event_df = pd.DataFrame(event_rows)
        event_df.to_csv(event_csv_path, index=False, encoding="utf-8-sig")
    else:
        event_df = pd.DataFrame(
            columns=[
                "event_id",
                "person_id",
                "max_risk_level",
                "start_time_s",
                "end_time_s",
                "duration_s",
                "start_frame",
                "end_frame",
                "frame_count",
                "high_frame_count",
                "warning_frame_count",
                "max_confidence",
                "messages",
            ]
        )
        event_df.to_csv(event_csv_path, index=False, encoding="utf-8-sig")

    try:
        convert_to_browser_compatible_mp4(
            input_path=temp_video_path,
            output_path=output_video_path,
        )

        temp_video_path.unlink(missing_ok=True)

    except Exception:
        output_video_path = temp_video_path

    def get_event_risk_level(event: dict) -> str:
        """
        Supports both old and new event schemas.
        """
        return (
            event.get("risk_level")
            or event.get("max_risk_level")
            or ""
        )


    high_event_count = sum(
        1 for event in event_rows
        if get_event_risk_level(event) == "HIGH"
    )

    warning_event_count = sum(
        1 for event in event_rows
        if get_event_risk_level(event) == "WARNING"
    )

    summary = {
        "total_frames": total_frames,
        "processed_frames": processed_frames,
        "fps": round(original_fps, 2),
        "high_alert_count": high_event_count,
        "warning_alert_count": warning_event_count,
        "event_count": len(event_rows),
        "frame_log_count": len(frame_rows),
        "output_video_path": str(output_video_path),
        "event_csv_path": str(event_csv_path),
        "frame_csv_path": str(frame_csv_path),
    }

    # Return event CSV as the main CSV used by the existing app download button.
    return output_video_path, event_csv_path, summary