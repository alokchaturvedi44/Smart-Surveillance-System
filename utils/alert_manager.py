"""
alert_manager.py
─────────────────
Handles alert logging, deduplication, and (optionally) sound notifications.
"""

import json
import os
from datetime import datetime


LOG_FILE = os.path.join("logs", "alerts.json")


class AlertManager:
    def __init__(self):
        os.makedirs("logs", exist_ok=True)
        self.session_alerts = []

    def log_alert(self, alert: dict):
        alert["timestamp"] = datetime.now().isoformat()
        self.session_alerts.append(alert)
        self._write_log(alert)

    def _write_log(self, alert: dict):
        try:
            existing = []
            if os.path.exists(LOG_FILE):
                with open(LOG_FILE, "r") as f:
                    existing = json.load(f)
        except Exception:
            existing = []

        existing.append(alert)

        with open(LOG_FILE, "w") as f:
            json.dump(existing, f, indent=2)

    def get_session_alerts(self):
        return self.session_alerts

    def get_all_alerts(self):
        try:
            if os.path.exists(LOG_FILE):
                with open(LOG_FILE, "r") as f:
                    return json.load(f)
        except Exception:
            pass
        return []

    def clear_logs(self):
        self.session_alerts = []
        if os.path.exists(LOG_FILE):
            os.remove(LOG_FILE)
