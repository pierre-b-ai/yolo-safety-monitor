import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

from src.detector import YoloDetector
from src.io_utils import (
    read_file_bytes,
    save_annotated_image,
    save_risk_table_csv,
)
from src.risk_engine import evaluate_risks, risk_results_to_table
from src.video_processor import extract_first_frame_rgb, process_video_frame_by_frame
from src.visualizer import draw_risk_results, draw_risk_zone
from src.zones import extract_polygon_from_canvas


st.set_page_config(
    page_title="YOLO Safety Monitor",
    page_icon="⚠️",
    layout="wide",
)


@st.cache_resource
def load_detector(model_name: str) -> YoloDetector:
    return YoloDetector(model_name=model_name)


def resize_image_for_display(image: Image.Image, max_width: int = 1000) -> Image.Image:
    width, height = image.size

    if width <= max_width:
        return image

    ratio = max_width / width
    new_height = int(height * ratio)

    return image.resize((max_width, new_height))


def init_session_state():
    defaults = {
        "image_canvas_version": 0,
        "video_canvas_version": 0,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def sidebar_settings():
    with st.sidebar:
        st.header("Settings")

        model_name = st.selectbox(
            "YOLO model",
            options=["yolo11s.pt", "yolo11n.pt", "yolov8n.pt"],
            index=0,
            help=(
                "yolo11s.pt is recommended for demos: more accurate and more stable "
                "than nano models, but slower. yolo11n.pt is faster."
            ),
        )

        confidence_threshold = st.slider(
            "YOLO person confidence threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.30,
            step=0.05,
            help=(
                "Lower values detect more persons but may add false positives. "
                "0.25–0.35 is a good range for video demos."
            ),
        )

        st.markdown("---")

        st.write("Risk rule:")
        st.info(
            "Balanced mode: HIGH if the ground contact is clearly inside the zone. "
            "Partial contact or box overlap becomes WARNING."
        )

        st.markdown("---")

        frame_skip = st.slider(
            "Analyze every N frames",
            min_value=1,
            max_value=10,
            value=1,
            step=1,
            help=(
                "1 = analyze every frame. Higher values are faster but less precise "
                "and can make tracking IDs less stable."
            ),
        )

    return model_name, confidence_threshold, frame_skip


def draw_zone_on_image(image: Image.Image, canvas_key: str):
    st.info(
        "Risk zone drawing: left-click to add polygon points, "
        "right-click to close and finish the polygon."
    )

    canvas_result = st_canvas(
        fill_color="rgba(255, 0, 0, 0.25)",
        stroke_width=3,
        stroke_color="rgba(255, 0, 0, 1)",
        background_image=image,
        update_streamlit=True,
        height=image.height,
        width=image.width,
        drawing_mode="polygon",
        key=canvas_key,
    )

    return extract_polygon_from_canvas(canvas_result.json_data)


def image_mode(model_name: str, confidence_threshold: float):
    st.markdown("## Image mode")

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        key="image_uploader",
    )

    if uploaded_file is None:
        st.warning("Upload an image to start.")
        return

    image = Image.open(uploaded_file).convert("RGB")
    image = resize_image_for_display(image)
    image_np = np.array(image)

    st.markdown("### 1. Draw a risk zone")

    col_a, col_b = st.columns([1, 3])

    with col_a:
        if st.button("Clear zone and redraw", key="clear_image_zone"):
            st.session_state.image_canvas_version += 1
            st.rerun()

    with col_b:
        st.caption("Draw a polygonal risk zone. Clear and redraw if needed.")

    polygon = draw_zone_on_image(
        image=image,
        canvas_key=f"image_canvas_{st.session_state.image_canvas_version}",
    )

    if polygon is None:
        st.info("Draw a polygonal risk zone on the image before running detection.")
        return

    st.success(f"Risk zone detected with {len(polygon)} points.")

    st.markdown("### 2. Run YOLO detection")

    if not st.button("Run image detection", type="primary"):
        return

    detector = load_detector(model_name)

    start_time = time.time()

    detections = detector.detect_persons(
        image_rgb=image_np,
        confidence_threshold=confidence_threshold,
    )

    inference_time = time.time() - start_time

    risk_results = evaluate_risks(
        detections=detections,
        risk_zone=polygon,
    )

    annotated = draw_risk_zone(image_np, polygon)
    annotated = draw_risk_results(annotated, risk_results)

    table_rows = risk_results_to_table(risk_results)

    col1, col2, col3, col4 = st.columns(4)

    high_count = sum(1 for r in risk_results if r.risk_level == "HIGH")
    warning_count = sum(1 for r in risk_results if r.risk_level == "WARNING")

    with col1:
        st.metric("Persons detected", len(detections))

    with col2:
        st.metric("HIGH alerts", high_count)

    with col3:
        st.metric("WARNING alerts", warning_count)

    with col4:
        st.metric("YOLO inference time", f"{inference_time:.2f} s")

    st.markdown("### 3. Annotated result")
    st.image(
        annotated,
        caption="YOLO detections + user-defined risk zone",
        use_container_width=True,
    )

    st.markdown("### 4. Risk table")

    if table_rows:
        df = pd.DataFrame(table_rows)

        st.caption(
            "YOLO person confidence measures how confident the model is that the detected object is a person. "
            "Risk level is computed separately using the bottom points of the bounding box and the user-defined zone."
        )

        st.dataframe(df, use_container_width=True)
    else:
        st.warning("No person detected in the image.")

    st.markdown("### 5. Export results")

    image_path = save_annotated_image(annotated, prefix="annotated_image")
    csv_path = save_risk_table_csv(table_rows, prefix="image_risk_table")

    col_img, col_csv = st.columns(2)

    with col_img:
        st.success(f"Annotated image saved: `{image_path}`")
        st.download_button(
            label="Download annotated image",
            data=read_file_bytes(image_path),
            file_name=image_path.name,
            mime="image/png",
        )

    with col_csv:
        if csv_path is not None:
            st.success(f"Risk table saved: `{csv_path}`")
            st.download_button(
                label="Download risk CSV",
                data=read_file_bytes(csv_path),
                file_name=csv_path.name,
                mime="text/csv",
            )
        else:
            st.info("No CSV exported because no person was detected.")


def save_uploaded_video_to_temp(uploaded_file) -> Path:
    suffix = Path(uploaded_file.name).suffix

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    temp_file.write(uploaded_file.read())
    temp_file.flush()
    temp_file.close()

    return Path(temp_file.name)


def video_mode(model_name: str, confidence_threshold: float, frame_skip: int):
    st.markdown("## Video mode")

    uploaded_video = st.file_uploader(
        "Upload a video",
        type=["mp4", "mov", "avi"],
        key="video_uploader",
    )

    if uploaded_video is None:
        st.warning("Upload a video to start.")
        return

    video_path = save_uploaded_video_to_temp(uploaded_video)

    st.info(
        "The app extracts the first frame. Draw the risk zone on this frame. "
        "The same zone is then applied to the whole video. "
        "This mode assumes a fixed camera."
    )

    try:
        first_frame_rgb = extract_first_frame_rgb(video_path, max_width=1000)
    except ValueError as error:
        st.error(str(error))
        return

    first_frame_image = Image.fromarray(first_frame_rgb)

    st.markdown("### 1. Draw a risk zone on the first frame")

    col_a, col_b = st.columns([1, 3])

    with col_a:
        if st.button("Clear video zone and redraw", key="clear_video_zone"):
            st.session_state.video_canvas_version += 1
            st.rerun()

    with col_b:
        st.caption("The polygon will be used for every processed video frame.")

    polygon = draw_zone_on_image(
        image=first_frame_image,
        canvas_key=f"video_canvas_{st.session_state.video_canvas_version}",
    )

    if polygon is None:
        st.info("Draw a polygonal risk zone before processing the video.")
        return

    st.success(f"Video risk zone detected with {len(polygon)} points.")

    st.markdown("### 2. Process video")

    if not st.button("Run video analysis", type="primary"):
        return

    detector = load_detector(model_name)

    progress_bar = st.progress(0)
    status = st.empty()

    def update_progress(value: float):
        progress_bar.progress(value)
        status.write(f"Processing video... {int(value * 100)}%")

    start_time = time.time()

    try:
        output_video_path, output_csv_path, summary = process_video_frame_by_frame(
            video_path=video_path,
            detector=detector,
            risk_zone=polygon,
            confidence_threshold=confidence_threshold,
            frame_skip=frame_skip,
            max_width=1000,
            progress_callback=update_progress,
        )
    except ValueError as error:
        st.error(str(error))
        return

    elapsed = time.time() - start_time

    progress_bar.progress(1.0)
    status.success(f"Video processed in {elapsed:.1f} s")

    st.markdown("### 3. Video summary")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total frames", summary["total_frames"])

    with col2:
        st.metric("Processed frames", summary["processed_frames"])

    with col3:
        st.metric("HIGH alerts", summary["high_alert_count"])

    with col4:
        st.metric("WARNING alerts", summary["warning_alert_count"])

    st.caption(
        "Video alerts are aggregated over time. The CSV contains risk events, "
        "not one row per frame."
    )

    st.markdown("### 4. Annotated video")

    st.video(read_file_bytes(output_video_path))

    st.markdown("### 5. Export video results")

    col_vid, col_csv = st.columns(2)

    with col_vid:
        st.success(f"Annotated video saved: `{output_video_path}`")
        st.download_button(
            label="Download annotated video",
            data=read_file_bytes(output_video_path),
            file_name=output_video_path.name,
            mime="video/mp4",
        )

    with col_csv:
        st.success(f"Video alerts CSV saved: `{output_csv_path}`")
        st.download_button(
            label="Download video alerts CSV",
            data=read_file_bytes(output_csv_path),
            file_name=output_csv_path.name,
            mime="text/csv",
        )


def main():
    init_session_state()

    st.title("YOLO Safety Monitor")
    st.subheader("User-defined risk zone monitoring with YOLO")

    st.write(
        "Upload an image or a video, draw a polygonal risk zone, "
        "then use YOLO to detect whether persons enter or overlap with the zone."
    )

    st.warning(
        "Educational prototype only. This app is not a certified safety system "
        "and must not be used as a standalone life-saving or regulatory device."
    )

    model_name, confidence_threshold, frame_skip = sidebar_settings()

    mode = st.radio(
        "Select mode",
        options=["Image", "Video"],
        horizontal=True,
    )

    if mode == "Image":
        image_mode(
            model_name=model_name,
            confidence_threshold=confidence_threshold,
        )

    if mode == "Video":
        video_mode(
            model_name=model_name,
            confidence_threshold=confidence_threshold,
            frame_skip=frame_skip,
        )

    st.markdown("---")

    st.markdown("## Risk rule explanation")

    st.write(
    "- **HIGH**: the bottom part of the person's bounding box (ground contact area) is clearly inside the user-defined risk zone.\n"
    "- **WARNING**: partial contact of the bottom part of the bounding box with the zone, or overlap that suggests possible contact near the ground.\n"
    "- **OK**: no meaningful contact between the bottom part of the bounding box and the zone.\n\n"
    "The app does not identify people. It detects persons and applies geometric risk rules based mainly on the lower part of each person bounding box. "
    "In video mode, temporary tracking IDs may be assigned across frames, but they are not identity recognition."
)


if __name__ == "__main__":
    main()