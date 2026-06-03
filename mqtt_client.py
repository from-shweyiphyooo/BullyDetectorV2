"""
mqtt_client.py - MQTT publishing matching Willowglen system format.

Topics:
    alarms/bullying     - bullying detection alarm (matches Willowglen alarm format)
    board/status        - system status (matches Willowglen telemetry format)
    board/transcript    - live transcript telemetry
"""
import json
import threading
import logging
import os
from datetime import datetime, timezone

# ── MQTT Log file setup ───────────────────────────────────────────────────────
LOG_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, f"mqtt_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

logging.basicConfig(
    level    = logging.INFO,
    format   = "%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt  = "%Y-%m-%d %H:%M:%S",
    handlers = [
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(),   # also print to terminal
    ]
)
log = logging.getLogger("mqtt")

# ── Broker config (from mosquitto_ite.conf) ───────────────────────────────────
MQTT_BROKER   = "localhost"
MQTT_PORT     = 1883
MQTT_USERNAME = ""
MQTT_PASSWORD = ""

# ── Willowglen device config ──────────────────────────────────────────────────
STATION_ID    = "BULLY-DETECTOR-001"
DEVICE_ID     = "101"

_client    = None
_connected = False


def connect() -> bool:
    global _client, _connected

    try:
        import paho.mqtt.client as mqtt
    except ImportError:
        log.error("paho-mqtt not installed — run: pip install paho-mqtt")
        return False

    def on_connect(client, userdata, flags, rc):
        global _connected
        if rc == 0:
            _connected = True
            log.info(f"Connected to {MQTT_BROKER}:{MQTT_PORT}  |  Log: {LOG_FILE}")
            # Publish status immediately on connect
            import time; time.sleep(0.3)
            msg = json.dumps({
                "stationId": STATION_ID,
                "timestamp": _iso_now(),
                "data": {
                    "status":  "online",
                    "system":  "BullyDetector",
                    "version": "2.0"
                }
            })
            client.publish("board/status", msg, qos=1)
            log.info("PUBLISH → board/status (online)")
            log.warning(f"STATUS    {msg}")
        else:
            _connected = False
            log.warning(f"Connection failed (code {rc})")

    def on_disconnect(client, userdata, rc):
        global _connected
        _connected = False
        if rc != 0:
            log.warning(f"Disconnected unexpectedly (code {rc})")

    try:
        try:
            client = mqtt.Client(
                mqtt.CallbackAPIVersion.VERSION1,
                client_id     = "bully_detector_001",
                clean_session = True)
        except AttributeError:
            client = mqtt.Client(
                client_id     = "bully_detector_001",
                clean_session = True)
        client.on_connect    = on_connect
        client.on_disconnect = on_disconnect

        if MQTT_USERNAME:
            client.username_pw_set(MQTT_USERNAME, MQTT_PASSWORD)

        client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
        client.loop_start()

        # Wait up to 3s for connection
        for _ in range(30):
            if _connected:
                break
            threading.Event().wait(0.1)

        if _connected:
            _client = client
            return True
        else:
            client.loop_stop()
            print("[MQTT] Could not connect — is Mosquitto running?")
            return False

    except Exception as e:
        log.error(f"Connection error: {e}")
        return False


def disconnect():
    global _client, _connected
    if _client and _connected:
        _publish_raw("board/status", {
            "stationId": STATION_ID,
            "timestamp": _iso_now(),
            "data": {
                "status": "offline",
                "system": "BullyDetector",
            }
        })
        _client.loop_stop()
        _client.disconnect()
        _connected = False
        log.info("Disconnected cleanly")


def publish_alert(mic_name: str, transcript: str,
                  scores: dict, certainty: str):
    """
    Publish bullying alert in Willowglen alarm format.
    Topic: alarms/bullying
    """
    pct = int(scores.get("toxic", 0) * 100)

    # Map certainty to severity
    severity = ("High"   if certainty == "High"   else
                "Medium" if certainty == "Medium" else
                "Low")

    payload = {
        "stationId":       STATION_ID,
        "timestamp":       _iso_now(),
        "event":           "bullying_detected",
        "severity":        severity,
        "confidence":      round(scores.get("toxic", 0), 4),
        "mic":             mic_name,
        "data": {
            "transcript":    transcript,
            "toxic":         scores.get("toxic",         0),
            "severe_toxic":  scores.get("severe_toxic",  0),
            "obscene":       scores.get("obscene",       0),
            "threat":        scores.get("threat",        0),
            "insult":        scores.get("insult",        0),
            "identity_hate": scores.get("identity_hate", 0),
            "toxic_pct":     pct,
            "certainty":     certainty,
        }
    }
    _publish_raw("alarms/bullying", payload)


def publish_transcript(mic_name: str, text: str):
    """
    Publish live transcript in Willowglen telemetry format.
    Topic: board/transcript
    """
    _publish_raw("board/transcript", {
        "stationId": STATION_ID,
        "timestamp": _iso_now(),
        "data": {
            "mic":  mic_name,
            "text": text,
        }
    })


def publish_safe(mic_name: str, transcript: str):
    """
    Publish safe speech event.
    Topic: board/transcript
    """
    _publish_raw("board/transcript", {
        "stationId": STATION_ID,
        "timestamp": _iso_now(),
        "data": {
            "mic":        mic_name,
            "text":       transcript,
            "assessment": "safe",
        }
    })


def publish_status(status: str):
    _publish_raw("board/status", {
        "stationId": STATION_ID,
        "timestamp": _iso_now(),
        "data": {
            "status": status,
            "system": "BullyDetector",
        }
    })


def is_connected() -> bool:
    return _connected


def _status_heartbeat():
    """Publish board/status every 30 seconds so teammates never miss it."""
    import time
    while _connected:
        _publish_raw("board/status", {
            "stationId": STATION_ID,
            "timestamp": _iso_now(),
            "data": {
                "status":  "online",
                "system":  "BullyDetector",
                "version": "2.0"
            }
        })
        time.sleep(30)


def _publish_raw(topic: str, payload: dict):
    if not _client or not _connected:
        return
    try:
        msg = json.dumps(payload, ensure_ascii=False)
        _client.publish(topic, msg, qos=1, retain=False)
        log.info(f"PUBLISH → {topic}")
        log.info(f"PAYLOAD   {msg[:200]}")
        # Write full payload to log
        if "alarms" in topic:
            log.warning(f"ALERT     {msg}")
    except Exception as e:
        log.error(f"Publish error: {e}")


def _iso_now() -> str:
    """ISO 8601 timestamp matching Willowglen format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")