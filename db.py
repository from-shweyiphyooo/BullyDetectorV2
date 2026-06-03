import sqlite3, os
from datetime import datetime
from config import DB_PATH, DB_DIR

def _conn():
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c

def init_db():
    os.makedirs(DB_DIR, exist_ok=True)
    with _conn() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS microphones (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            device_id INTEGER, name TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            mic_id INTEGER, transcript TEXT, result TEXT,
            score_toxic REAL DEFAULT 0, score_severe REAL DEFAULT 0,
            score_obscene REAL DEFAULT 0, score_threat REAL DEFAULT 0,
            score_insult REAL DEFAULT 0, score_idhate REAL DEFAULT 0,
            alerted INTEGER DEFAULT 0, recording_path TEXT,
            detected_at TEXT DEFAULT (datetime('now'))
        );
        """)
    print("[DB] Ready")

def save_microphone(device_id, name):
    with _conn() as c:
        ex = c.execute("SELECT * FROM microphones WHERE device_id=?", (device_id,)).fetchone()
        if ex:
            return dict(ex)
        cur = c.execute("INSERT INTO microphones (device_id,name) VALUES (?,?)", (device_id,name))
        return {"id": cur.lastrowid, "device_id": device_id, "name": name}

def save_detection(mic_id, transcript, result, scores, alerted=False, recording_path=None):
    with _conn() as c:
        c.execute("""INSERT INTO detections
            (mic_id,transcript,result,score_toxic,score_severe,score_obscene,
             score_threat,score_insult,score_idhate,alerted,recording_path)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)""", (
            mic_id, transcript, result,
            scores.get("toxic",0), scores.get("severe_toxic",0),
            scores.get("obscene",0), scores.get("threat",0),
            scores.get("insult",0), scores.get("identity_hate",0),
            1 if alerted else 0, recording_path
        ))
