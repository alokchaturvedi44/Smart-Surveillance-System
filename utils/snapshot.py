"""
snapshot.py
───────────
Saves annotated frames to disk when an alert fires.
"""

import cv2
import os
from datetime import datetime


def save_snapshot(frame, alert_type: str, output_dir: str = "snapshots"):
    os.makedirs(output_dir, exist_ok=True)
    safe_type = alert_type.replace(" ", "_").replace("/", "-")
    ts        = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:20]
    filename  = f"{safe_type}_{ts}.jpg"
    filepath  = os.path.join(output_dir, filename)
    cv2.imwrite(filepath, frame)
    return filepath
