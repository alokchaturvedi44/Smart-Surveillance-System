import streamlit as st
import cv2
import numpy as np
import time
import threading
from datetime import datetime
from utils.detector import ViolenceDetector
from utils.alert_manager import AlertManager
from utils.snapshot import save_snapshot
import os

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Surveillance System",
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e, #16213e, #0f3460);
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        margin-bottom: 20px;
        border: 1px solid #e94560;
    }
    .main-header h1 { color: #e94560; font-size: 2rem; margin: 0; }
    .main-header p  { color: #a0aec0; margin: 5px 0 0; }

    .alert-box {
        background: #2d1b1b;
        border: 2px solid #e94560;
        border-radius: 10px;
        padding: 14px;
        margin: 8px 0;
        animation: pulse 1.5s infinite;
    }
    @keyframes pulse {
        0%   { border-color: #e94560; }
        50%  { border-color: #ff6b6b; }
        100% { border-color: #e94560; }
    }
    .alert-box .alert-title { color: #e94560; font-weight: bold; font-size: 1rem; }
    .alert-box .alert-time  { color: #a0aec0; font-size: 0.8rem; }
    .alert-box .alert-desc  { color: #e2e8f0; font-size: 0.9rem; margin-top: 4px; }

    .stat-card {
        background: #1a1a2e;
        border: 1px solid #2d3748;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
    }
    .stat-card .stat-value { font-size: 2rem; font-weight: bold; color: #e94560; }
    .stat-card .stat-label { color: #a0aec0; font-size: 0.85rem; }

    .status-active   { color: #48bb78; font-weight: bold; }
    .status-inactive { color: #a0aec0; font-weight: bold; }
    .status-alert    { color: #e94560; font-weight: bold; animation: pulse 1s infinite; }

    div[data-testid="stButton"] > button {
        border-radius: 8px;
        font-weight: bold;
        transition: all 0.2s;
    }
    .stAlert { border-radius: 10px; }
</style>
""", unsafe_allow_html=True)

# ─── Session State Init ──────────────────────────────────────────────────────
for key, val in {
    "surveillance_active": False,
    "alerts": [],
    "alert_count": 0,
    "persons_detected": 0,
    "violations_today": 0,
    "frame_placeholder": None,
    "stop_flag": False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ─── Header ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🎥 Smart Surveillance System</h1>
    <p>AI-Powered Real-Time Threat Detection &amp; Alert System</p>
</div>
""", unsafe_allow_html=True)

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    st.markdown("### 🎯 Detection Settings")
    sensitivity = st.slider("Detection Sensitivity", 0.3, 0.9, 0.55, 0.05,
                            help="Lower = more sensitive")
    min_persons = st.number_input("Min Persons for Alert", 1, 5, 2,
                                  help="Alert when ≥ this many persons detected")

    st.markdown("---")
    st.markdown("### 🚨 Alert Types")
    detect_slap        = st.checkbox("👋 Slap / Physical Strike",  value=True)
    detect_middle      = st.checkbox("🖕 Middle Finger Gesture",   value=True)
    detect_fight       = st.checkbox("🥊 Fighting / Aggression",   value=True)
    detect_threatening = st.checkbox("⚠️ Threatening Posture",     value=True)
    detect_crowd       = st.checkbox("👥 Crowd Gathering",         value=True)

    st.markdown("---")
    st.markdown("### 📸 Snapshot Settings")
    auto_snapshot  = st.checkbox("Auto-save snapshots on alert", value=True)
    snapshot_dir   = st.text_input("Snapshot directory", value="snapshots")

    st.markdown("---")
    st.markdown("### 📊 System Status")
    status_placeholder = st.empty()

    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.info("B.Tech CSE Final Year Project\nSmart Surveillance System\nUsing MediaPipe + OpenCV + Streamlit")

# ─── Detection Config dict ────────────────────────────────────────────────────
detection_config = {
    "sensitivity":    sensitivity,
    "min_persons":    min_persons,
    "detect_slap":    detect_slap,
    "detect_middle":  detect_middle,
    "detect_fight":   detect_fight,
    "detect_threatening": detect_threatening,
    "detect_crowd":   detect_crowd,
    "auto_snapshot":  auto_snapshot,
    "snapshot_dir":   snapshot_dir,
}

# ─── Main Layout ─────────────────────────────────────────────────────────────
col_feed, col_alerts = st.columns([2, 1])

with col_feed:
    st.markdown("### 📹 Live Camera Feed")
    feed_placeholder  = st.empty()
    status_bar        = st.empty()

with col_alerts:
    st.markdown("### 🚨 Alert Log")
    alerts_placeholder = st.empty()

# ─── Stats Row ────────────────────────────────────────────────────────────────
st.markdown("---")
sc1, sc2, sc3, sc4 = st.columns(4)
persons_ph   = sc1.empty()
alerts_ph    = sc2.empty()
violation_ph = sc3.empty()
uptime_ph    = sc4.empty()

# ─── Control Buttons ─────────────────────────────────────────────────────────
st.markdown("---")
btn1, btn2, btn3, _, btn4 = st.columns([1, 1, 1, 2, 1])

start_btn     = btn1.button("▶️ Start",    type="primary",    use_container_width=True)
stop_btn      = btn2.button("⏹️ Stop",     type="secondary",  use_container_width=True)
clear_btn     = btn3.button("🗑️ Clear Log", use_container_width=True)
snapshot_btn  = btn4.button("📸 Snapshot", use_container_width=True)

# ─── Button Handlers ─────────────────────────────────────────────────────────
if start_btn:
    st.session_state.surveillance_active = True
    st.session_state.stop_flag = False

if stop_btn:
    st.session_state.surveillance_active = False
    st.session_state.stop_flag = True

if clear_btn:
    st.session_state.alerts = []
    st.session_state.alert_count = 0
    st.session_state.violations_today = 0

# ─── Alert rendering helper ───────────────────────────────────────────────────
def render_alerts(alerts):
    if not alerts:
        alerts_placeholder.info("🟢 No alerts yet. System monitoring…")
        return
    html = ""
    for a in reversed(alerts[-15:]):
        html += f"""
        <div class="alert-box">
            <div class="alert-title">🚨 {a['type']}</div>
            <div class="alert-time">🕐 {a['time']}</div>
            <div class="alert-desc">{a['description']}</div>
        </div>"""
    alerts_placeholder.markdown(html, unsafe_allow_html=True)

def render_stats(persons, alert_cnt, violations, elapsed):
    persons_ph.markdown(f"""
    <div class="stat-card">
        <div class="stat-value">{persons}</div>
        <div class="stat-label">👥 Persons Detected</div>
    </div>""", unsafe_allow_html=True)

    alerts_ph.markdown(f"""
    <div class="stat-card">
        <div class="stat-value">{alert_cnt}</div>
        <div class="stat-label">🚨 Total Alerts</div>
    </div>""", unsafe_allow_html=True)

    violation_ph.markdown(f"""
    <div class="stat-card">
        <div class="stat-value">{violations}</div>
        <div class="stat-label">⚠️ Violations</div>
    </div>""", unsafe_allow_html=True)

    mins, secs = divmod(int(elapsed), 60)
    uptime_ph.markdown(f"""
    <div class="stat-card">
        <div class="stat-value">{mins:02d}:{secs:02d}</div>
        <div class="stat-label">⏱️ Uptime</div>
    </div>""", unsafe_allow_html=True)

# ─── Main Surveillance Loop ───────────────────────────────────────────────────
if st.session_state.surveillance_active:
    detector      = ViolenceDetector(detection_config)
    alert_manager = AlertManager()
    start_time    = time.time()
    cap           = cv2.VideoCapture(0)

    if not cap.isOpened():
        st.error("❌ Cannot access webcam. Check permissions and try again.")
        st.session_state.surveillance_active = False
    else:
        status_bar.success("🟢 Surveillance Active — monitoring for violations…")
        status_placeholder.markdown('<span class="status-active">● ACTIVE</span>', unsafe_allow_html=True)

        frame_count = 0
        manual_snapshot_taken = False

        while st.session_state.surveillance_active and not st.session_state.stop_flag:
            ret, frame = cap.read()
            if not ret:
                st.warning("⚠️ Frame capture failed. Retrying…")
                time.sleep(0.1)
                continue

            frame_count += 1

            # Run detection every frame
            processed_frame, detections = detector.process_frame(frame)

            # Update person count
            person_count = detections.get("person_count", 0)
            st.session_state.persons_detected = person_count

            # Process any new alerts
            new_alerts = detections.get("alerts", [])
            for alert in new_alerts:
                alert_entry = {
                    "type":        alert["type"],
                    "time":        datetime.now().strftime("%H:%M:%S"),
                    "description": alert["description"],
                    "confidence":  alert.get("confidence", 0),
                }
                st.session_state.alerts.append(alert_entry)
                st.session_state.alert_count += 1
                st.session_state.violations_today += 1

                if detection_config["auto_snapshot"]:
                    save_snapshot(frame, alert["type"], detection_config["snapshot_dir"])

            # Manual snapshot
            if snapshot_btn and not manual_snapshot_taken:
                save_snapshot(frame, "manual", detection_config["snapshot_dir"])
                st.toast("📸 Snapshot saved!", icon="✅")
                manual_snapshot_taken = True

            # Render feed (BGR → RGB)
            rgb_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
            feed_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

            # Update alerts panel
            render_alerts(st.session_state.alerts)

            # Update stats
            render_stats(
                st.session_state.persons_detected,
                st.session_state.alert_count,
                st.session_state.violations_today,
                time.time() - start_time,
            )

            time.sleep(0.03)   # ~30 fps cap

        cap.release()
        status_bar.warning("⏹️ Surveillance stopped.")
        status_placeholder.markdown('<span class="status-inactive">● INACTIVE</span>', unsafe_allow_html=True)
        feed_placeholder.markdown("""
        <div style='background:#1a1a2e;border-radius:12px;padding:80px;text-align:center;'>
            <div style='font-size:3rem;'>📷</div>
            <div style='color:#a0aec0;margin-top:10px;'>Camera feed stopped.<br>Press <b>▶️ Start</b> to resume.</div>
        </div>""", unsafe_allow_html=True)
else:
    # Idle state
    feed_placeholder.markdown("""
    <div style='background:#1a1a2e;border-radius:12px;padding:80px;text-align:center;'>
        <div style='font-size:3rem;'>📷</div>
        <div style='color:#a0aec0;margin-top:10px;'>Camera feed inactive.<br>Press <b>▶️ Start</b> to begin surveillance.</div>
    </div>""", unsafe_allow_html=True)
    status_placeholder.markdown('<span class="status-inactive">● INACTIVE</span>', unsafe_allow_html=True)
    render_alerts(st.session_state.alerts)
    render_stats(
        st.session_state.persons_detected,
        st.session_state.alert_count,
        st.session_state.violations_today,
        0,
    )
