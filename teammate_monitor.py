"""
teammate_monitor.py - Polls BullyDetector API for alerts.
Teammate runs this on their machine.

Change SERVER_IP to the detector PC's IP address.
No installation needed except Python (built-in libraries only).
"""
import urllib.request
import json
import time
from datetime import datetime

SERVER_IP   = "192.3.50.70"   # ← change to detector PC's IP
SERVER_PORT = 5000
POLL_SECS   = 3               # check every 3 seconds

url      = f"http://{SERVER_IP}:{SERVER_PORT}"
last_id  = 0


def check_alerts():
    global last_id
    try:
        with urllib.request.urlopen(
                f"{url}/alerts", timeout=5) as r:
            data    = json.loads(r.read())
            alerts  = data.get("alerts", [])
            new     = [a for a in alerts if a["id"] > last_id]
            if new:
                for a in new:
                    print(f"\n🚨 [{a['timestamp']}] BULLYING DETECTED!")
                    print(f"   Mic:        {a['mic']}")
                    print(f"   Transcript: {a['transcript']}")
                    print(f"   Certainty:  {a['certainty']}")
                    print(f"   Toxic:      {a['toxic_pct']}%")
                    print("-" * 60)
                last_id = new[-1]["id"]
    except Exception as e:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Cannot reach server: {e}")


def check_status():
    try:
        with urllib.request.urlopen(
                f"{url}/status", timeout=5) as r:
            data = json.loads(r.read())
            return data.get("status", "unknown")
    except:
        return "unreachable"


print(f"BullyDetector Monitor")
print(f"Connecting to {SERVER_IP}:{SERVER_PORT}...")
print(f"Polling every {POLL_SECS} seconds for new alerts\n")

status = check_status()
print(f"System status: {status}")
print("=" * 60)
print("Watching for bullying alerts...")
print("=" * 60 + "\n")

while True:
    check_alerts()
    time.sleep(POLL_SECS)
