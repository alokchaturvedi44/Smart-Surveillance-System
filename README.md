# 🎥 Smart Surveillance System
**B.Tech CSE Final Year Project**

AI/ML-powered real-time threat detection using your laptop webcam.

---

## 📋 Features

| Detection | Method |
|-----------|--------|
| 👋 Slap / Physical Strike | MediaPipe Pose – rapid wrist velocity near face |
| 🖕 Middle Finger Gesture | MediaPipe Hands – finger landmark geometry |
| 🥊 Fighting / Aggression | MediaPipe Pose – multi-joint velocity threshold |
| ⚠️ Threatening Posture | MediaPipe Pose – raised fists near head |
| 👥 Crowd Gathering | OpenCV HOG – person count threshold |

---

## 🗂️ Folder Structure

```
smart_surveillance/
├── app.py                    # Main Streamlit application
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── .streamlit/
│   └── config.toml           # Dark theme configuration
├── utils/
│   ├── __init__.py
│   ├── detector.py           # Core AI/ML detection engine
│   ├── alert_manager.py      # Alert logging & management
│   └── snapshot.py           # Auto-snapshot on alert
├── logs/                     # Auto-created: alert JSON logs
└── snapshots/                # Auto-created: alert screenshots
```

---

## 🚀 Step-by-Step Setup & Run

### Step 1 — Prerequisites
- Python 3.9, 3.10, or 3.11 (3.12 may have mediapipe issues)
- A working webcam
- Windows / macOS / Linux

> **Check your Python version:**
> ```bash
> python --version
> ```

---

### Step 2 — Create Virtual Environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

---

### Step 3 — Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This installs: `streamlit`, `opencv-python`, `mediapipe`, `numpy`, `Pillow`

> ⏳ First install takes 2–5 minutes (mediapipe is large)

---

### Step 4 — Run the Application

```bash
streamlit run app.py
```

Your browser will automatically open to `http://localhost:8501`

---

### Step 5 — Using the App

1. The dashboard opens in your browser with a dark theme
2. Configure detection settings in the **left sidebar**
3. Press **▶️ Start** to activate the camera feed
4. The system begins monitoring in real-time
5. When a violation is detected:
   - A red banner appears on the video feed
   - An alert card appears in the right panel
   - A snapshot is auto-saved to `/snapshots/`
   - The alert is logged to `/logs/alerts.json`
6. Press **⏹️ Stop** to pause monitoring
7. Use **🗑️ Clear Log** to reset the alert counter

---

## ⚙️ Configuration Options (Sidebar)

| Setting | Description |
|---------|-------------|
| Detection Sensitivity | 0.3 (most sensitive) → 0.9 (least sensitive) |
| Min Persons for Alert | Generate alerts only when ≥ N people in frame |
| Alert checkboxes | Toggle individual detection types on/off |
| Auto-save Snapshots | Automatically save a JPG on each alert |
| Snapshot Directory | Folder path for saved images |

---

## 🔧 Troubleshooting

**Camera not opening:**
```bash
# Test if OpenCV can access camera
python -c "import cv2; cap = cv2.VideoCapture(0); print('OK' if cap.isOpened() else 'FAIL')"
```

**mediapipe install fails on Python 3.12:**
```bash
# Use Python 3.11 or try:
pip install mediapipe --pre
```

**Low FPS / lag:**
- Reduce browser window size
- Close other applications
- In `detector.py`, change `model_complexity=1` to `model_complexity=0`

**False positives (too many alerts):**
- Move the sensitivity slider toward 0.9
- Ensure good lighting
- Keep 1–2 meters from the camera

---

## 🧠 Tech Stack

| Component | Technology |
|-----------|-----------|
| UI Framework | Streamlit |
| Pose Estimation | MediaPipe Pose |
| Hand Tracking | MediaPipe Hands |
| Person Detection | OpenCV HOG + SVM |
| Computer Vision | OpenCV |
| Numerical Computing | NumPy |

---

## 📌 Project Info

- **Project Type:** B.Tech CSE Final Year Project
- **Domain:** AI/ML + Computer Vision + Security Systems
- **Real-time Processing:** ~20–30 FPS on modern hardware
