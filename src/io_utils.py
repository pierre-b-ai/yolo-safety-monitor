from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd


OUTPUT_DIR = Path("outputs")


def ensure_output_dir() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_annotated_image(image_rgb: np.ndarray, prefix: str = "annotated_image") -> Path:
    """
    Saves an RGB annotated image as PNG.
    """
    ensure_output_dir()

    output_path = OUTPUT_DIR / f"{prefix}_{timestamp()}.png"

    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path), image_bgr)

    return output_path


def save_risk_table_csv(rows: list[dict], prefix: str = "risk_table") -> Optional[Path]:
    """
    Saves risk table rows as CSV.
    """
    if not rows:
        return None

    ensure_output_dir()

    output_path = OUTPUT_DIR / f"{prefix}_{timestamp()}.csv"
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    return output_path


def read_file_bytes(path: Path) -> bytes:
    with open(path, "rb") as file:
        return file.read()