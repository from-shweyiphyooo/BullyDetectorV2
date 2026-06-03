import requests
from datetime import datetime
from config import TELEGRAM_TOKEN, TELEGRAM_CHAT_ID

def send_alert(mic_name, transcript, scores):
    if TELEGRAM_TOKEN == "YOUR_BOT_TOKEN_HERE":
        print("[Telegram] Not configured")
        return False
    msg = (f"🚨 *BULLYING DETECTED*\n"
           f"Mic: {mic_name}\n"
           f"Time: {datetime.now().strftime('%H:%M:%S')}\n"
           f"_{transcript[:400]}_\n"
           f"Toxic: {int(scores.get('toxic',0)*100)}%")
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": msg,
                  "parse_mode": "Markdown"}, timeout=10)
        return r.ok
    except Exception as e:
        print(f"[Telegram] Error: {e}")
        return False
