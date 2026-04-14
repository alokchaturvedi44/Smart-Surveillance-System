"""
detector.py
───────────
Core AI/ML detection engine using:
  • MediaPipe Pose  – skeleton landmark tracking
  • MediaPipe Hands – hand / gesture detection
  • OpenCV HOG      – person (bounding-box) detection

Detects:
  1. Slap / physical strike  (rapid arm extension toward another person)
  2. Middle finger gesture   (hand landmark geometry)
  3. Fighting / aggression   (rapid limb velocity + proximity)
  4. Threatening posture     (raised fists near face)
  5. Crowd gathering         (≥ N persons in frame)
"""

import cv2
import numpy as np
import mediapipe as mp
import math
import time
from collections import deque


# ─── Landmark indices (MediaPipe Pose) ───────────────────────────────────────
L_WRIST, R_WRIST    = 15, 16
L_ELBOW, R_ELBOW    = 13, 14
L_SHOULDER, R_SHOULDER = 11, 12
NOSE                = 0
L_HIP, R_HIP        = 23, 24


class ViolenceDetector:
    def __init__(self, config: dict):
        self.cfg = config
        self.sensitivity = config.get("sensitivity", 0.55)
        self.min_persons = config.get("min_persons", 2)

        # ── MediaPipe setup ─────────────────────────────────────────────────
        self.mp_pose  = mp.solutions.pose
        self.mp_hands = mp.solutions.hands
        self.mp_draw  = mp.solutions.drawing_utils
        self.mp_style = mp.solutions.drawing_styles

        self.pose = self.mp_pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            model_complexity=1,
        )
        self.hands = self.mp_hands.Hands(
            max_num_hands=4,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        )

        # ── HOG person detector ──────────────────────────────────────────────
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

        # ── State tracking ───────────────────────────────────────────────────
        self.prev_landmarks  = None
        self.wrist_history   = deque(maxlen=10)   # (time, lw_pos, rw_pos)
        self.alert_cooldown  = {}                  # type → last_alert_time
        self.cooldown_sec    = 3.0                 # seconds between same alert

        # ── Frame dims (set on first frame) ──────────────────────────────────
        self.h = self.w = None

    # ────────────────────────────────────────────────────────────────────────
    # Public API
    # ────────────────────────────────────────────────────────────────────────
    def process_frame(self, frame: np.ndarray):
        self.h, self.w = frame.shape[:2]
        alerts = []
        annotated = frame.copy()

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False

        # 1. Person count via HOG
        person_count, person_boxes = self._detect_persons(frame)

        # 2. Pose landmarks
        pose_results  = self.pose.process(rgb)
        hands_results = self.hands.process(rgb)

        # 3. Draw overlays
        self._draw_person_boxes(annotated, person_boxes, person_count)
        if pose_results.pose_landmarks:
            self.mp_draw.draw_landmarks(
                annotated,
                pose_results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=self.mp_draw.DrawingSpec(color=(0, 255, 255), thickness=2, circle_radius=3),
                connection_drawing_spec=self.mp_draw.DrawingSpec(color=(0, 200, 200), thickness=2),
            )
        if hands_results.multi_hand_landmarks:
            for hlm in hands_results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    annotated, hlm, self.mp_hands.HAND_CONNECTIONS,
                    self.mp_style.get_default_hand_landmarks_style(),
                    self.mp_style.get_default_hand_connections_style(),
                )

        # 4. Run detectors
        now = time.time()

        if pose_results.pose_landmarks:
            lm = pose_results.pose_landmarks.landmark

            if self.cfg.get("detect_slap"):
                a = self._detect_slap(lm, now)
                if a: alerts.append(a)

            if self.cfg.get("detect_fight"):
                a = self._detect_fighting(lm, now)
                if a: alerts.append(a)

            if self.cfg.get("detect_threatening"):
                a = self._detect_threatening_posture(lm, now)
                if a: alerts.append(a)

        if hands_results.multi_hand_landmarks:
            if self.cfg.get("detect_middle"):
                a = self._detect_middle_finger(hands_results.multi_hand_landmarks, now)
                if a: alerts.append(a)

        if self.cfg.get("detect_crowd"):
            a = self._detect_crowd(person_count, now)
            if a: alerts.append(a)

        # 5. Save landmarks for next frame
        self.prev_landmarks = pose_results.pose_landmarks.landmark if pose_results.pose_landmarks else None

        # 6. Draw alert banner
        if alerts:
            self._draw_alert_banner(annotated, alerts[0]["type"])

        # 7. HUD overlay
        self._draw_hud(annotated, person_count, len(alerts) > 0)

        return annotated, {"person_count": person_count, "alerts": alerts}

    # ────────────────────────────────────────────────────────────────────────
    # Person detection
    # ────────────────────────────────────────────────────────────────────────
    def _detect_persons(self, frame):
        small = cv2.resize(frame, (frame.shape[1] // 2, frame.shape[0] // 2))
        boxes, _ = self.hog.detectMultiScale(
            small, winStride=(8, 8), padding=(4, 4), scale=1.05
        )
        real_boxes = []
        for (x, y, bw, bh) in boxes:
            real_boxes.append((x * 2, y * 2, bw * 2, bh * 2))
        # Deduplicate with NMS
        real_boxes = self._nms(real_boxes)
        return len(real_boxes), real_boxes

    def _nms(self, boxes, overlap=0.65):
        if len(boxes) == 0:
            return []
        boxes = np.array(boxes)
        x1, y1 = boxes[:, 0], boxes[:, 1]
        x2 = x1 + boxes[:, 2]
        y2 = y1 + boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = areas.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            iou   = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
            order = order[np.where(iou <= overlap)[0] + 1]
        return [tuple(boxes[i]) for i in keep]

    # ────────────────────────────────────────────────────────────────────────
    # Slap / Strike detection
    # ────────────────────────────────────────────────────────────────────────
    def _detect_slap(self, lm, now):
        if self._on_cooldown("SLAP", now):
            return None

        lw = self._pt(lm, L_WRIST)
        rw = self._pt(lm, R_WRIST)
        le = self._pt(lm, L_ELBOW)
        re = self._pt(lm, R_ELBOW)
        ls = self._pt(lm, L_SHOULDER)
        rs = self._pt(lm, R_SHOULDER)
        nose = self._pt(lm, NOSE)

        self.wrist_history.append((now, lw, rw))

        # Check rapid horizontal wrist movement toward face height
        if len(self.wrist_history) >= 4:
            t0, lw0, rw0 = self.wrist_history[-4]
            t1, lw1, rw1 = self.wrist_history[-1]
            dt = max(t1 - t0, 0.001)

            l_vel = abs(lw1[0] - lw0[0]) / dt
            r_vel = abs(rw1[0] - rw0[0]) / dt

            face_y = nose[1]
            l_near_face = abs(lw1[1] - face_y) < 0.25
            r_near_face = abs(rw1[1] - face_y) < 0.25

            threshold = 1.5 - self.sensitivity  # sensitivity adjusts threshold
            if (l_vel > threshold and l_near_face) or (r_vel > threshold and r_near_face):
                # Arm reasonably extended
                l_ext = self._dist(lw, ls) > self._dist(le, ls) * 0.8
                r_ext = self._dist(rw, rs) > self._dist(re, rs) * 0.8
                if l_ext or r_ext:
                    self._set_cooldown("SLAP", now)
                    return {
                        "type":        "SLAP DETECTED",
                        "description": "Rapid arm strike motion detected near face level",
                        "confidence":  min(max(l_vel, r_vel) / 3, 0.99),
                    }
        return None

    # ────────────────────────────────────────────────────────────────────────
    # Middle finger detection (hand landmarks geometry)
    # ────────────────────────────────────────────────────────────────────────
    def _detect_middle_finger(self, hand_landmarks_list, now):
        if self._on_cooldown("MIDDLE_FINGER", now):
            return None

        for hlm in hand_landmarks_list:
            lm = hlm.landmark
            # Finger tip & pip indices
            # 0=wrist,1-4=thumb,5-8=index,9-12=middle,13-16=ring,17-20=pinky
            tips = [4, 8, 12, 16, 20]
            pips = [3, 6, 10, 14, 18]   # second knuckle

            fingers_up = []
            for tip, pip in zip(tips[1:], pips[1:]):   # skip thumb
                fingers_up.append(lm[tip].y < lm[pip].y)

            # Middle finger up, others curled
            # fingers_up = [index, middle, ring, pinky]
            if (not fingers_up[0] and       # index down
                    fingers_up[1] and        # middle up
                    not fingers_up[2] and    # ring down
                    not fingers_up[3]):      # pinky down
                self._set_cooldown("MIDDLE_FINGER", now)
                return {
                    "type":        "OBSCENE GESTURE",
                    "description": "Middle finger gesture detected",
                    "confidence":  0.88,
                }
        return None

    # ────────────────────────────────────────────────────────────────────────
    # Fighting / Aggression
    # ────────────────────────────────────────────────────────────────────────
    def _detect_fighting(self, lm, now):
        if self._on_cooldown("FIGHT", now):
            return None

        if self.prev_landmarks is None:
            return None

        # Velocity of multiple joints
        joints = [L_WRIST, R_WRIST, L_ELBOW, R_ELBOW]
        velocities = []
        for j in joints:
            p0 = self._pt(self.prev_landmarks, j)
            p1 = self._pt(lm, j)
            v  = self._dist(p0, p1)  # normalized coords change per frame
            velocities.append(v)

        avg_vel = np.mean(velocities)
        threshold = 0.04 * (1.0 - self.sensitivity)

        # Arms should be raised (wrists above hips)
        lw_y  = lm[L_WRIST].y
        rw_y  = lm[R_WRIST].y
        lh_y  = lm[L_HIP].y
        rh_y  = lm[R_HIP].y
        arms_raised = (lw_y < lh_y) or (rw_y < rh_y)

        if avg_vel > threshold and arms_raised:
            self._set_cooldown("FIGHT", now)
            return {
                "type":        "FIGHTING / AGGRESSION",
                "description": f"Rapid aggressive body movement detected (intensity: {avg_vel:.3f})",
                "confidence":  min(avg_vel / 0.15, 0.97),
            }
        return None

    # ────────────────────────────────────────────────────────────────────────
    # Threatening posture (raised fists near face)
    # ────────────────────────────────────────────────────────────────────────
    def _detect_threatening_posture(self, lm, now):
        if self._on_cooldown("THREAT", now):
            return None

        lw   = self._pt(lm, L_WRIST)
        rw   = self._pt(lm, R_WRIST)
        nose = self._pt(lm, NOSE)
        ls   = self._pt(lm, L_SHOULDER)
        rs   = self._pt(lm, R_SHOULDER)

        # Both wrists raised above shoulders AND near face
        l_raised  = lw[1] < ls[1]
        r_raised  = rw[1] < rs[1]
        l_near    = self._dist(lw, nose) < 0.35
        r_near    = self._dist(rw, nose) < 0.35

        if (l_raised and l_near) or (r_raised and r_near):
            score = int((l_raised and l_near) + (r_raised and r_near))
            if score >= 1:
                self._set_cooldown("THREAT", now)
                return {
                    "type":        "THREATENING POSTURE",
                    "description": "Raised fists / threatening stance detected",
                    "confidence":  0.75 + score * 0.1,
                }
        return None

    # ────────────────────────────────────────────────────────────────────────
    # Crowd detection
    # ────────────────────────────────────────────────────────────────────────
    def _detect_crowd(self, person_count, now):
        if self._on_cooldown("CROWD", now):
            return None
        if person_count >= self.min_persons:
            self._set_cooldown("CROWD", now)
            return {
                "type":        "CROWD ALERT",
                "description": f"{person_count} persons detected in frame (threshold: {self.min_persons})",
                "confidence":  0.9,
            }
        return None

    # ────────────────────────────────────────────────────────────────────────
    # Drawing helpers
    # ────────────────────────────────────────────────────────────────────────
    def _draw_person_boxes(self, frame, boxes, count):
        for (x, y, bw, bh) in boxes:
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
            cv2.putText(frame, "Person", (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)

        cv2.putText(frame, f"Persons: {count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    def _draw_alert_banner(self, frame, alert_type):
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, self.h - 60), (self.w, self.h), (0, 0, 200), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
        cv2.putText(frame, f"🚨 ALERT: {alert_type}", (10, self.h - 20),
                    cv2.FONT_HERSHEY_DUPLEX, 0.75, (255, 255, 255), 2)

    def _draw_hud(self, frame, person_count, alert_active):
        ts    = time.strftime("%H:%M:%S")
        color = (0, 0, 255) if alert_active else (0, 255, 0)
        status = "ALERT" if alert_active else "MONITORING"
        cv2.putText(frame, f"[{status}]  {ts}", (self.w - 280, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        cv2.rectangle(frame, (0, 0), (self.w, 40), (0, 0, 0), 1)

    # ────────────────────────────────────────────────────────────────────────
    # Utilities
    # ────────────────────────────────────────────────────────────────────────
    def _pt(self, lm, idx):
        return (lm[idx].x, lm[idx].y)

    def _dist(self, p1, p2):
        return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

    def _on_cooldown(self, alert_type, now):
        last = self.alert_cooldown.get(alert_type, 0)
        return (now - last) < self.cooldown_sec

    def _set_cooldown(self, alert_type, now):
        self.alert_cooldown[alert_type] = now
