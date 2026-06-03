"""
mqtt_monitor.py - Subscribe to BullyDetector in Willowglen format.
Run in separate terminal while main.py is running.
"""
import json
from datetime import datetime

try:
    import paho.mqtt.client as mqtt
except ImportError:
    print("Run: pip install paho-mqtt")
    exit(1)

BROKER = "localhost"   # teammate uses: 192.3.50.70
PORT   = 1883


def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print("\n Connected to Mosquitto broker")
        print("=" * 60)
        print("  Subscribed to Willowglen topics:")
        print("  - alarms/bullying   (bullying alerts)")
        print("  - board/status      (system status)")
        print("  - board/transcript  (live speech)")
        print("=" * 60 + "\n")
        # Subscribe to all BullyDetector topics
        client.subscribe([
            ("alarms/bullying",   1),
            ("board/status",      1),
            ("board/transcript",  1),
        ])
    else:
        print(f"Failed to connect (code {rc})")


def on_message(client, userdata, msg):
    topic = msg.topic
    ts    = datetime.now().strftime("%H:%M:%S")

    try:
        data = json.loads(msg.payload.decode())
    except:
        print(f"[{ts}] {topic}: {msg.payload.decode()}")
        return

    if topic == "alarms/bullying":
        severity = data.get("severity", "")
        col = "HIGH" if severity == "High" else severity.upper()
        print(f"\n[{ts}] BULLYING ALERT — {col}")
        print(f"  Station:    {data.get('stationId','')}")
        print(f"  Timestamp:  {data.get('timestamp','')}")
        print(f"  Mic:        {data.get('mic','')}")
        print(f"  Confidence: {data.get('confidence',0):.2%}")
        inner = data.get("data", {})
        print(f"  Transcript: {inner.get('transcript','')}")
        print(f"  Severity:   {inner.get('certainty','')}  "
              f"Toxic: {inner.get('toxic_pct',0)}%")
        print(f"\n  Raw JSON:")
        print(f"  {json.dumps(data, indent=4)}")
        print("-" * 60)

    elif topic == "board/status":
        inner = data.get("data", {})
        print(f"[{ts}] STATUS: {inner.get('status','').upper()}")

    elif topic == "board/transcript":
        inner = data.get("data", {})
        assessment = inner.get("assessment", "")
        tag = " [SAFE]" if assessment == "safe" else ""
        print(f"[{ts}] SPEECH{tag}: {inner.get('text','')[:80]}")


def on_disconnect(client, userdata, rc):
    print(f"\nDisconnected (code {rc})")


try:
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1, client_id="bully_monitor")
except AttributeError:
    client = mqtt.Client(client_id="bully_monitor")
client.on_connect    = on_connect
client.on_message    = on_message
client.on_disconnect = on_disconnect

print(f"Connecting to {BROKER}:{PORT}...")
try:
    client.connect(BROKER, PORT, keepalive=60)
    client.loop_forever()
except Exception as e:
    print(f"Cannot connect: {e}")
    print('Make sure Mosquitto is running with mosquitto_ite.conf')