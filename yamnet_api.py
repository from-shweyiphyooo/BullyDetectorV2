"""
yamnet_api.py - YAMNet API using onnxruntime (no TensorFlow needed)
====================================================================
INSTALL:
  pip install flask flask-cors librosa soundfile onnxruntime

USAGE:
  python yamnet_api.py

ENDPOINTS:
  POST /predict  - upload audio, get prediction
  GET  /status   - check API status
  GET  /history  - get all predictions
  POST /clear    - clear history
"""

import os
import json
import numpy as np
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS

app      = Flask(__name__)
CORS(app)

MODELS_DIR    = "models"
UPLOAD_DIR    = "uploads_temp"
SAMPLE_RATE   = 16000
CLIP_DURATION = 5
LABELS        = ["normal", "bullying"]
history       = []

os.makedirs(UPLOAD_DIR, exist_ok=True)

# Load config
config_path = os.path.join(MODELS_DIR, "model_config.json")
if os.path.exists(config_path):
    with open(config_path) as f:
        cfg = json.load(f)
    LABELS        = cfg.get("labels", LABELS)
    SAMPLE_RATE   = cfg.get("sample_rate", SAMPLE_RATE)
    CLIP_DURATION = cfg.get("clip_duration", CLIP_DURATION)

# ── Load models at startup ─────────────────────────────────────────────────────
print("[API] Loading models...")

yamnet_session    = None
classifier_session = None

# Load YAMNet ONNX (optional — download separately)
try:
    import onnxruntime as ort
    yamnet_path = os.path.join(MODELS_DIR, "yamnet.onnx")
    if os.path.exists(yamnet_path):
        yamnet_session = ort.InferenceSession(yamnet_path)
        print("[API] YAMNet ONNX loaded")
    else:
        print("[API] yamnet.onnx not found — using TF Hub fallback")
except Exception as e:
    print(f"[API] YAMNet load error: {e}")

# Load classifier — prefer LSTM over YAMNet
try:
    import onnxruntime as ort
    import json

    # Try LSTM first (better accuracy)
    lstm_path  = os.path.join(MODELS_DIR, "bullying_lstm.onnx")
    yamnet_path = os.path.join(MODELS_DIR, "bullying_yamnet.onnx")

    if os.path.exists(lstm_path):
        classifier_session = ort.InferenceSession(lstm_path)
        print(f"[API] LSTM model loaded: {lstm_path}")

        # Load LSTM config
        cfg_path = os.path.join(MODELS_DIR, "lstm_config.json")
        if os.path.exists(cfg_path):
            with open(cfg_path) as f:
                lstm_cfg = json.load(f)
            SEQ_LENGTH = lstm_cfg.get("seq_length", 6)
            print(f"[API] Sequence length: {SEQ_LENGTH} clips x {CLIP_DURATION}s = {SEQ_LENGTH*CLIP_DURATION}s")
        else:
            SEQ_LENGTH = 6
        USE_LSTM = True
        print(f"[API] Accuracy: {lstm_cfg.get('accuracy','?')}%")
        print("[API] Ready!")

    elif os.path.exists(yamnet_path):
        classifier_session = ort.InferenceSession(yamnet_path)
        print(f"[API] YAMNet classifier loaded: {yamnet_path}")
        SEQ_LENGTH = 1
        USE_LSTM   = False
        print("[API] Ready!")
    else:
        print(f"[API] No model found in {MODELS_DIR}/")
        SEQ_LENGTH = 6
        USE_LSTM   = False

except Exception as e:
    print(f"[API] Classifier load error: {e}")
    SEQ_LENGTH = 6
    USE_LSTM   = False

# ── YAMNet embedding extraction ───────────────────────────────────────────────

def get_yamnet_embedding(audio: np.ndarray) -> np.ndarray:
    """Extract 1024-dim YAMNet embedding from audio."""

    # Method 1: TF Hub (if TF works)
    try:
        import tensorflow_hub as hub
        yamnet = hub.load("https://tfhub.dev/google/yamnet/1")
        _, embed, _ = yamnet(audio)
        import tensorflow as tf
        return tf.reduce_mean(embed, axis=0).numpy()
    except Exception:
        pass

    # Method 2: YAMNet ONNX
    if yamnet_session:
        try:
            inp_name = yamnet_session.get_inputs()[0].name
            inp_shape = yamnet_session.get_inputs()[0].shape
            print(f"[YAMNET] Input name: {inp_name}, shape: {inp_shape}")

            # Try both input shapes
            try:
                outputs = yamnet_session.run(None,
                    {inp_name: audio[np.newaxis, :].astype(np.float32)})
            except:
                outputs = yamnet_session.run(None,
                    {inp_name: audio.astype(np.float32)})

            print(f"[YAMNET] Outputs: {len(outputs)} tensors")
            for i, o in enumerate(outputs):
                print(f"  output[{i}] shape: {o.shape}")

            # Find the 1024-dim embedding output
            for o in outputs:
                if len(o.shape) >= 1 and o.shape[-1] == 1024:
                    result = o if len(o.shape) == 1 else np.mean(o, axis=0)
                    if result.shape[-1] == 1024:
                        return result.flatten()[:1024]

            # Fallback: use first output
            return np.mean(outputs[0], axis=0).flatten()[:1024]

        except Exception as e:
            print(f"[YAMNET] ONNX error: {e}")

    # Method 3: Log-mel spectrogram fallback
    # Simple feature extraction when YAMNet unavailable
    print("[API] Using spectrogram fallback (less accurate)")
    return _spectrogram_features(audio)


def _spectrogram_features(audio: np.ndarray) -> np.ndarray:
    """
    Fallback: extract 1024 features from log-mel spectrogram.
    Less accurate than YAMNet but works without any ML framework.
    """
    try:
        import librosa
        # Mel spectrogram
        mel = librosa.feature.melspectrogram(
            y=audio, sr=SAMPLE_RATE, n_mels=128, fmax=8000)
        log_mel = librosa.power_to_db(mel, ref=np.max)

        # Extract stats per band → 128 × 8 = 1024 features
        features = []
        for band in log_mel:
            features.extend([
                np.mean(band), np.std(band),
                np.min(band),  np.max(band),
                np.median(band), np.percentile(band, 25),
                np.percentile(band, 75), np.ptp(band)
            ])
        return np.array(features[:1024], dtype=np.float32)
    except Exception as e:
        print(f"[FALLBACK] Error: {e}")
        return np.zeros(1024, dtype=np.float32)


def load_audio(path: str) -> np.ndarray:
    """Load and preprocess audio/video file using ffmpeg."""
    import librosa
    import subprocess
    import tempfile

    # Point librosa to ffmpeg in project folder
    ffmpeg_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "ffmpeg.exe")
    if os.path.exists(ffmpeg_path):
        os.environ["PATH"] = (os.path.dirname(ffmpeg_path)
                              + os.pathsep + os.environ.get("PATH",""))

    # If MP4/video file — extract audio first using ffmpeg
    ext = os.path.splitext(path)[1].lower()
    if ext in (".mp4", ".avi", ".mov", ".mkv", ".m4v"):
        tmp_wav = path + "_converted.wav"
        try:
            cmd = [ffmpeg_path if os.path.exists(ffmpeg_path) else "ffmpeg",
                   "-y", "-i", path,
                   "-ar", str(SAMPLE_RATE),
                   "-ac", "1",
                   "-f", "wav",
                   tmp_wav]
            subprocess.run(cmd, capture_output=True, timeout=30)
            data, sr = librosa.load(tmp_wav, sr=SAMPLE_RATE, mono=True)
            os.remove(tmp_wav)
        except Exception as e:
            print(f"[AUDIO] ffmpeg conversion failed: {e}")
            data, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    else:
        data, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)

    target = SAMPLE_RATE * CLIP_DURATION
    if len(data) < target:
        data = np.pad(data, (0, target - len(data)))
    else:
        data = data[:target]
    return data.astype(np.float32)


def predict_audio(path: str, filename: str) -> dict:
    """Run full prediction pipeline — supports both LSTM and YAMNet."""
    if classifier_session is None:
        return {"error": "Classifier model not loaded"}

    # Load full audio
    data = load_audio(path)

    if USE_LSTM:
        # LSTM needs sequence of SEQ_LENGTH clips
        # Split audio into SEQ_LENGTH segments
        segment_len = SAMPLE_RATE * CLIP_DURATION
        total_len   = SEQ_LENGTH * segment_len

        # Pad or trim to exact length
        if len(data) < total_len:
            data = np.pad(data, (0, total_len - len(data)))
        else:
            data = data[:total_len]

        # Extract embedding for each segment
        embeddings = []
        for i in range(SEQ_LENGTH):
            seg   = data[i*segment_len:(i+1)*segment_len]
            embed = get_yamnet_embedding(seg)
            embeddings.append(embed)

        # Stack into sequence [1, SEQ_LENGTH, 1024]
        sequence = np.array(embeddings, dtype=np.float32)
        sequence = sequence[np.newaxis, :, :]  # add batch dim

        inp_name = classifier_session.get_inputs()[0].name
        outputs  = classifier_session.run(
            None, {inp_name: sequence})
        prob = float(outputs[0][0][0])

    else:
        # YAMNet single clip
        embedding = get_yamnet_embedding(data)
        inp_name  = classifier_session.get_inputs()[0].name
        outputs   = classifier_session.run(
            None,
            {inp_name: embedding[np.newaxis,:].astype(np.float32)})
        prob = float(outputs[0][0][0])

    label = "bullying" if prob > 0.5 else "normal"
    conf  = prob if label == "bullying" else 1 - prob

    return {
        "filename":   filename,
        "label":      label,
        "confidence": round(conf * 100, 2),
        "bully_prob": round(prob * 100, 2),
        "certainty":  ("High"   if conf > 0.7 else
                       "Medium" if conf > 0.5 else "Low"),
        "model":      "LSTM" if USE_LSTM else "YAMNet",
        "window_secs": SEQ_LENGTH * CLIP_DURATION,
        "timestamp":  datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/status", methods=["GET"])
def status():
    return jsonify({
        "status":            "online",
        "classifier_loaded": classifier_session is not None,
        "yamnet_loaded":     yamnet_session is not None,
        "labels":            LABELS,
        "model_accuracy":    cfg.get("accuracy", "unknown") if os.path.exists(config_path) else "unknown",
        "timestamp":         datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })


@app.route("/predict", methods=["POST"])
def predict():
    if classifier_session is None:
        return jsonify({
            "error": "Model not loaded. Put bullying_yamnet.onnx in models/ folder."
        }), 500

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "Empty filename"}), 400

    # Save uploaded file temporarily
    path = os.path.join(UPLOAD_DIR, file.filename)
    file.save(path)

    try:
        result = predict_audio(path, file.filename)
        if "error" not in result:
            history.append(result)
            print(f"[API] {file.filename} → "
                  f"{result['label']} ({result['confidence']}%)")
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        try: os.remove(path)
        except: pass


@app.route("/history", methods=["GET"])
def get_history():
    return jsonify({
        "history":        history,
        "count":          len(history),
        "bullying_count": len([h for h in history
                               if h["label"] == "bullying"]),
        "normal_count":   len([h for h in history
                               if h["label"] == "normal"]),
    })


@app.route("/clear", methods=["POST"])
def clear():
    history.clear()
    return jsonify({"message": "History cleared"})


if __name__ == "__main__":
    print(f"[API] Dashboard: http://localhost:8000")
    print(f"[API] Open frontend/index.html in browser")
    app.run(host="0.0.0.0", port=8000, debug=False)