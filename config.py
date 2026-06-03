import os

BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR      = os.path.join(BASE_DIR, "models")
DB_DIR         = os.path.join(BASE_DIR, "db")
DB_PATH        = os.path.join(DB_DIR,   "bully.db")
BERT_PATH      = os.path.join(MODEL_DIR, "toxic-bert.onnx")
VOCAB_PATH     = os.path.join(MODEL_DIR, "vocab.txt")
RECORDINGS_DIR = os.path.join(BASE_DIR, "recordings")

WHISPER_MODEL  = "base"
BERT_THRESHOLD = 0.3
CHUNK_SECONDS  = 5
SAVE_RECORDINGS= True
SAVE_ALL       = False

TELEGRAM_TOKEN   = "YOUR_BOT_TOKEN_HERE"
TELEGRAM_CHAT_ID = "YOUR_CHAT_ID_HERE"  