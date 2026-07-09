# YOLO Safety Monitor

**YOLO Safety Monitor** is a Streamlit computer vision prototype that detects people with YOLO and evaluates their position relative to a user-defined risk zone.

The idea is simple: upload an image or a video, draw a polygonal zone, and let the app highlight whether detected persons are outside the zone, partially touching it, or clearly inside it.

This project was built as a portfolio demo to explore how object detection can be combined with simple geometric rules to create a practical safety-zone monitoring workflow.

---

## Demo

### Industrial risk zone

![Industrial demo](assets/screenshots/industrial_demo.png)

### Pool risk zone

![Pool demo](assets/screenshots/pool_demo.png)

### Demo video

![Video demo](assets/screenshots/video_demo.png)
[Watch demo video](assets/demo_videos/yolo_safety_monitor_demo.mp4)

---

## What the app does

The app supports both image and video inputs.

For images, it lets the user draw a polygonal risk zone directly on the uploaded image, runs YOLO person detection, and returns an annotated result.

For videos, the app extracts the first frame, lets the user draw the risk zone on that frame, then applies the same zone to the whole video. The video mode assumes a fixed camera.

The result is an annotated image or video showing:

- detected persons
- the user-defined risk zone
- compact risk labels: `RISK`, `WARN`, or no label for safe detections
- exported CSV results

---

## Example use cases

This is not tied to one specific domain. The same logic can be adapted to different fixed-camera scenarios:

- pool edge monitoring prototype
- industrial restricted area monitoring
- pedestrian safety-zone monitoring
- museum or protected-area monitoring
- machine or equipment proximity monitoring

The demo zones are illustrative. The goal is to show the computer vision workflow and the risk-zone logic, not to certify a real safety system.

---

## How it works

The basic pipeline is:

```text
image or video upload
→ user draws a polygonal risk zone
→ YOLO detects persons
→ the risk engine checks bottom points of each bounding box
→ detections are classified as OK / WARNING / HIGH
→ annotated output and CSV files are generated
```

For video mode:

```text
video upload
→ first frame extraction
→ user draws the risk zone
→ YOLO processes video frames
→ temporary tracking IDs can be used internally
→ risk events are aggregated over time
→ annotated video and event CSV are exported
```

---

## Risk rule

The risk rule is intentionally simple and explainable.

YOLO returns a bounding box around each detected person. The app does not try to detect the exact feet position. Instead, it uses the lower points of the bounding box as an approximate ground-contact area.

### HIGH

A person is classified as **HIGH** when:

```text
the bottom-center point of the bounding box is inside the risk zone
or at least two bottom points are inside the polygon
```

### WARNING

A person is classified as **WARNING** when:

```text
only one bottom point of the bounding box is inside the risk zone
```

This represents partial or uncertain ground contact with the zone.

### OK

A person is classified as **OK** when:

```text
no bottom point of the bounding box is inside the risk zone
```

The full bounding box is intentionally not used for risk classification, because upper-body overlap can create false positives in perspective views.

---

## Drawing a risk zone

Use the polygon drawing tool:

```text
left-click  → add polygon points
right-click → close and finish the polygon
```

If the polygon is wrong, click:

```text
Clear zone and redraw
```

---

## Video alerts

The app does not simply export one alert per processed frame.

Instead, video detections are aggregated into time-based risk events.

Example:

```text
event_id | person_id | risk_level | start_time_s | end_time_s | duration_s
1        | 4         | WARNING    | 2.10         | 3.40       | 1.30
2        | 4         | HIGH       | 3.40         | 6.80       | 3.40
3        | 7         | WARNING    | 8.20         | 9.10       | 0.90
```

This makes the CSV more readable and more useful than a raw frame-by-frame log.

---

## Person tracking

In video mode, the system can assign temporary tracking IDs to detected persons for event aggregation and CSV export.

These IDs are not identity recognition.

They are only temporary tracker IDs created during video processing. They may change when people overlap, leave the frame, are partially occluded, or are missed by the detector.

For readability, annotated outputs display compact labels such as:

```text
RISK
WARN
```

instead of raw tracker IDs like `P129`.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/pierre-b-ai/yolo-safety-monitor.git
cd yolo-safety-monitor
```

Create and activate a virtual environment.

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

Run the app:

```powershell
python -m streamlit run app.py
```

---

## Requirements

Example `requirements.txt`:

```txt
streamlit==1.40.0
streamlit-drawable-canvas==0.9.3
ultralytics
opencv-python
pillow
numpy
pandas
imageio-ffmpeg
```

For Streamlit Cloud or Linux deployment, `opencv-python-headless` may be preferable to `opencv-python`.

---

## Recommended settings

For better detection quality:

```text
YOLO model: yolo11s.pt
confidence threshold: 0.25–0.35
Analyze every N frames: 1
```

For faster processing:

```text
YOLO model: yolo11n.pt
confidence threshold: 0.35
Analyze every N frames: 2 or 3
```

`yolo11s.pt` is more accurate and usually more stable than `yolo11n.pt`, but it is slower.

---

## Project structure

```text
yolo-safety-monitor/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── detector.py
│   ├── risk_engine.py
│   ├── zones.py
│   ├── visualizer.py
│   ├── video_processor.py
│   ├── event_aggregator.py
│   └── io_utils.py
│
├── assets/
│   ├── screenshots/
│   │   ├── industrial_demo.png
│   │   └── pool_demo.png
│   │
│   └── demo_videos/
│       └── yolo_safety_monitor_demo.mp4
│
└── outputs/
    └── .gitkeep
```

---

## Outputs

The app can generate:

- annotated images
- annotated videos
- image risk table CSV files
- video risk event CSV files
- frame-level video logs

Generated files are saved in the `outputs/` folder.

---

## Limitations

This is an educational prototype.

Known limitations:

- Processing speed is not optimized.
- Video processing can be slow, especially with `yolo11s.pt`, tracking enabled, dense scenes, and frame-by-frame analysis.
- The application is not designed as a real-time production system.
- Video mode assumes a fixed camera.
- The risk zone is drawn on the first frame and reused for the rest of the video.
- Moving cameras are not currently supported.
- Tracking IDs are temporary and anonymous.
- Tracking IDs may switch or increase quickly in crowded scenes.
- For readability, raw tracking IDs are not displayed on annotated outputs.
- The system does not identify people.
- The system does not use face recognition.
- YOLO may miss persons when they are small, blurred, partially hidden, or overlapping with other people.
- The risk rule is based on bounding-box bottom points, not on precise foot detection or pose estimation.
- The polygon zone is a 2D image-space approximation, not a calibrated real-world safety boundary.
- The app is not a certified safety device.
- The app must not be used as a standalone life-saving, regulatory, or industrial safety system.

---

## Safety disclaimer

This project is for educational and demonstration purposes only.

It is not a certified safety system. It must not be used as a standalone device for pool safety, industrial safety, access control, surveillance, or regulatory compliance.

Any real-world safety application would require proper hardware, calibration, robustness testing, fail-safe design, regulatory validation, and human supervision.

---

## Possible improvements

Some possible next steps:

- support for multiple risk zones
- configurable risk rules
- better tracker configuration
- zone-level event aggregation
- webcam or RTSP input
- homography-based zone stabilization for moving cameras
- pose estimation for more accurate ground-contact detection
- performance optimization
- SQLite event history
- alerting through webhook, email, or messaging API
- evaluation metrics for false positives, false negatives, FPS, and latency

---

## Tech stack

- Python
- Streamlit
- Ultralytics YOLO
- OpenCV
- Pandas
- NumPy
- Pillow
- imageio-ffmpeg

---

## License

This project is provided for educational purposes.

You can add a license such as:

```text
MIT License
```

---

## Author

Computer vision portfolio prototype.