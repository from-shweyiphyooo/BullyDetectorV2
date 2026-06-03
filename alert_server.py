"""
alert_server.py - Clean dashboard matching BullyDetector UI style.
Auto-refreshes every 3 seconds. No manual refresh needed.
"""
import json
import threading
from datetime import datetime
from http.server import HTTPServer, BaseHTTPRequestHandler

_alerts = []
_status = {"status": "offline", "timestamp": None}
_lock   = threading.Lock()
PORT    = 5000


def add_alert(mic_name, transcript, scores, certainty):
    with _lock:
        alert = {
            "id":         len(_alerts) + 1,
            "event":      "bullying_detected",
            "mic":        mic_name,
            "transcript": transcript,
            "certainty":  certainty,
            "toxic_pct":  int(scores.get("toxic", 0) * 100),
            "timestamp":  datetime.now().strftime("%H:%M:%S"),
            "date":       datetime.now().strftime("%Y-%m-%d"),
        }
        _alerts.append(alert)
        print(f"[API] Alert #{alert['id']} stored")
        return alert


def set_status(status):
    with _lock:
        _status["status"]    = status
        _status["timestamp"] = datetime.now().strftime("%H:%M:%S")


def get_alerts():
    with _lock:
        return list(_alerts)


def get_latest():
    with _lock:
        return _alerts[-1] if _alerts else None


def _build_dashboard():
    alerts     = get_alerts()
    count      = len(alerts)
    with _lock:
        sys_status = _status.get("status", "offline")

    is_online   = sys_status == "online"
    status_col  = "#10B981" if is_online else "#EF4444"
    status_dot  = "#10B981" if is_online else "#EF4444"

    # Build alert cards
    cards_html = ""
    for a in reversed(alerts):
        cert_col = (
            "#EF4444" if a["certainty"] == "High"   else
            "#F59E0B" if a["certainty"] == "Medium" else
            "#9CA3AF"
        )
        cards_html += f"""
        <div class="card">
            <div class="card-top">
                <div class="card-left">
                    <span class="alert-label">BULLYING DETECTED</span>
                    <span class="mic-name">{a["mic"]}</span>
                </div>
                <span class="card-time">{a["timestamp"]}</span>
            </div>
            <div class="transcript-box">
                {a["transcript"]}
            </div>
            <div class="card-footer">
                <span style="color:{cert_col};font-weight:600;font-size:13px">
                    Certainty: {a["certainty"]} &nbsp;&nbsp; Toxic: {a["toxic_pct"]}%
                </span>
                <span class="id-badge">#{a["id"]}</span>
            </div>
        </div>"""

    if not alerts:
        cards_html = """
        <div class="empty-state">
            <div class="empty-icon"></div>
            <div class="empty-title">Environment Safe</div>
            <div class="empty-sub">No bullying detected — monitoring in progress</div>
        </div>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="3">
<title>Bully Detector — Live Dashboard</title>
<style>
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}

  body {{
    font-family: 'Segoe UI', system-ui, sans-serif;
    background: #111827;
    color: #F9FAFB;
    min-height: 100vh;
  }}

  /* ── Header ── */
  .header {{
    background: #0F172A;
    padding: 0 32px;
    height: 56px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid #1F2937;
    position: sticky;
    top: 0;
    z-index: 100;
  }}
  .brand {{
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 15px;
    font-weight: 700;
    color: #F9FAFB;
  }}
  .brand-icon {{
    width: 28px; height: 28px;
    background: #1F2937;
    border-radius: 6px;
    display: flex; align-items: center; justify-content: center;
    font-size: 14px;
  }}
  .live-pill {{
    background: #EF4444;
    color: white;
    font-size: 10px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 20px;
    letter-spacing: 0.5px;
  }}
  .status-indicator {{
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    color: {status_col};
    font-weight: 600;
  }}
  .status-dot {{
    width: 8px; height: 8px;
    background: {status_dot};
    border-radius: 50%;
  }}

  /* ── Stats bar ── */
  .stats-bar {{
    background: #1F2937;
    padding: 0 32px;
    height: 72px;
    display: flex;
    align-items: center;
    gap: 48px;
    border-bottom: 1px solid #374151;
  }}
  .stat {{
    display: flex;
    flex-direction: column;
    gap: 2px;
  }}
  .stat-value {{
    font-size: 26px;
    font-weight: 800;
    line-height: 1;
    color: #EF4444;
  }}
  .stat-value.green {{ color: #10B981; }}
  .stat-value.yellow {{ color: #F59E0B; }}
  .stat-label {{
    font-size: 10px;
    color: #6B7280;
    text-transform: uppercase;
    letter-spacing: 1px;
    font-weight: 600;
  }}
  .divider {{ width: 1px; height: 36px; background: #374151; }}

  /* ── Progress bar ── */
  .progress-wrap {{
    height: 3px;
    background: #1F2937;
    overflow: hidden;
  }}
  .progress-bar {{
    height: 100%;
    background: #10B981;
    animation: shrink 3s linear infinite;
  }}
  @keyframes shrink {{
    from {{ width: 100%; }}
    to   {{ width: 0%; }}
  }}

  /* ── Content ── */
  .content {{
    max-width: 860px;
    margin: 28px auto;
    padding: 0 24px;
  }}
  .section-label {{
    font-size: 11px;
    font-weight: 700;
    color: #6B7280;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-bottom: 14px;
  }}

  /* ── Alert card ── */
  .card {{
    background: #1A0A0A;
    border: 1px solid #EF4444;
    border-radius: 10px;
    padding: 18px 20px;
    margin-bottom: 12px;
  }}
  .card-top {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    margin-bottom: 12px;
  }}
  .card-left {{
    display: flex;
    flex-direction: column;
    gap: 4px;
  }}
  .alert-label {{
    font-size: 13px;
    font-weight: 700;
    color: #EF4444;
    letter-spacing: 0.5px;
  }}
  .mic-name {{
    font-size: 12px;
    color: #6B7280;
  }}
  .card-time {{
    font-size: 12px;
    color: #6B7280;
    font-family: 'Courier New', monospace;
    white-space: nowrap;
  }}
  .transcript-box {{
    background: #2A0F0F;
    border-radius: 8px;
    padding: 14px 16px;
    font-size: 15px;
    font-weight: 500;
    color: #F9FAFB;
    line-height: 1.6;
    margin-bottom: 12px;
  }}
  .card-footer {{
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .id-badge {{
    background: #374151;
    color: #6B7280;
    font-size: 11px;
    padding: 2px 8px;
    border-radius: 4px;
    font-family: monospace;
  }}

  /* ── Empty state ── */
  .empty-state {{
    text-align: center;
    padding: 64px 20px;
    background: #1F2937;
    border-radius: 10px;
    border: 1px solid #374151;
  }}
  .empty-icon {{
    width: 48px; height: 48px;
    background: #10B981;
    border-radius: 50%;
    margin: 0 auto 16px;
    opacity: 0.3;
  }}
  .empty-title {{
    font-size: 18px;
    font-weight: 700;
    color: #10B981;
    margin-bottom: 8px;
  }}
  .empty-sub {{
    font-size: 13px;
    color: #6B7280;
  }}

  /* ── Footer ── */
  .page-footer {{
    max-width: 860px;
    margin: 0 auto 24px;
    padding: 0 24px;
    font-size: 11px;
    color: #374151;
    text-align: center;
  }}
</style>
</head>
<body>

<div class="header">
  <div class="brand">
    <div class="brand-icon">BD</div>
    Bully Detector
    <span class="live-pill">LIVE</span>
  </div>
  <div class="status-indicator">
    <div class="status-dot"></div>
    {sys_status.upper()}
  </div>
</div>

<div class="stats-bar">
  <div class="stat">
    <div class="stat-value">{count}</div>
    <div class="stat-label">Total Alerts</div>
  </div>
  <div class="divider"></div>
  <div class="stat">
    <div class="stat-value {'green' if count == 0 else ''}">
      {alerts[-1]["certainty"] if alerts else "None"}
    </div>
    <div class="stat-label">Latest Certainty</div>
  </div>
  <div class="divider"></div>
  <div class="stat">
    <div class="stat-value yellow">{alerts[-1]["toxic_pct"] if alerts else 0}%</div>
    <div class="stat-label">Latest Toxic</div>
  </div>
</div>

<div class="progress-wrap">
  <div class="progress-bar"></div>
</div>

<div class="content">
  <div class="section-label">Bullying Alerts — Latest First</div>
  {cards_html}
</div>

<div class="page-footer">
  Auto-refreshing every 3 seconds
</div>

</body>
</html>"""
    return html


class Handler(BaseHTTPRequestHandler):

    def do_GET(self):
        if self.path in ("/", "/dashboard"):
            body = _build_dashboard().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type",  "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif self.path == "/alerts":
            self._json({"alerts": get_alerts(), "count": len(get_alerts())})

        elif self.path == "/alerts/latest":
            latest = get_latest()
            self._json(latest if latest else {"message": "No alerts yet"})

        elif self.path == "/alerts/count":
            self._json({"count": len(get_alerts())})

        elif self.path == "/status":
            with _lock:
                self._json(_status)

        else:
            self._json({"error": "Not found"}, 404)

    def do_POST(self):
        if self.path == "/clear":
            with _lock:
                _alerts.clear()
            self._json({"message": "Alerts cleared"})
        else:
            self._json({"error": "Not found"}, 404)

    def _json(self, data, code=200):
        body = json.dumps(data, ensure_ascii=False, indent=2).encode()
        self.send_response(code)
        self.send_header("Content-Type",   "application/json")
        self.send_header("Content-Length",  str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


def start_server():
    server = HTTPServer(("0.0.0.0", PORT), Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    print(f"[API] Dashboard: http://192.3.50.70:{PORT}/")
    print(f"[API] JSON API:  http://192.3.50.70:{PORT}/alerts")
    return server