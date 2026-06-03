"""
test_model_lite.py - Test YAMNet model using TFLite (no AVX needed)
====================================================================
Works on OLD CPUs that cannot run full TensorFlow.

INSTALL:
  pip install tflite-runtime librosa soundfile
  OR
  pip install tensorflow-cpu librosa soundfile  (try this first)

USAGE:
  python test_model_lite.py              <- pick file via dialog
  python test_model_lite.py audio.wav   <- specific file
"""

import os
import sys
import json
import numpy as np

MODELS_DIR    = "models"
SAMPLE_RATE   = 16000
CLIP_DURATION = 5
LABELS        = ["normal", "bullying"]

# Load config
config_path = os.path.join(MODELS_DIR, "model_config.json")
if os.path.exists(config_path):
    with open(config_path) as f:
        cfg = json.load(f)
    LABELS        = cfg.get("labels", LABELS)
    SAMPLE_RATE   = cfg.get("sample_rate", SAMPLE_RATE)
    CLIP_DURATION = cfg.get("clip_duration", CLIP_DURATION)


def load_audio(path):
    try:
        import librosa
        data, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
        target   = SAMPLE_RATE * CLIP_DURATION
        if len(data) < target:
            data = np.pad(data, (0, target - len(data)))
        else:
            data = data[:target]
        return data.astype(np.float32)
    except ImportError:
        print("[ERROR] librosa not installed: pip install librosa")
        sys.exit(1)
    except Exception as e:
        print(f"[ERROR] Cannot load audio: {e}")
        return None


def get_yamnet_embedding(audio):
    """Get YAMNet embedding — tries multiple methods."""

    # Method 1: Full TensorFlow
    try:
        import tensorflow as tf
        import tensorflow_hub as hub
        print("[YAMNET] Using TensorFlow Hub...")
        yamnet = hub.load("https://tfhub.dev/google/yamnet/1")
        _, embed, _ = yamnet(audio)
        return tf.reduce_mean(embed, axis=0).numpy()
    except Exception:
        pass

    # Method 2: TFLite runtime
    try:
        import tflite_runtime.interpreter as tflite
        yamnet_path = os.path.join(MODELS_DIR, "yamnet.tflite")
        if os.path.exists(yamnet_path):
            print("[YAMNET] Using TFLite runtime...")
            interp = tflite.Interpreter(model_path=yamnet_path)
            interp.allocate_tensors()
            inp  = interp.get_input_details()
            out  = interp.get_output_details()
            interp.set_tensor(inp[0]["index"], audio[np.newaxis,:])
            interp.invoke()
            embed = interp.get_tensor(out[1]["index"])
            return np.mean(embed, axis=0)
    except Exception:
        pass

    print("[ERROR] Cannot load YAMNet.")
    print("Try: pip install tensorflow-hub")
    sys.exit(1)


def predict(audio_path):
    """Predict bullying probability for an audio file."""

    # Load audio
    print(f"\n[LOAD] {os.path.basename(audio_path)}")
    data = load_audio(audio_path)
    if data is None:
        return

    # Get embedding
    print("[EMBED] Extracting features...")
    embedding = get_yamnet_embedding(data)

    # Load classifier
    tflite_path = os.path.join(MODELS_DIR, "bullying_yamnet_best.h5")
    if not os.path.exists(tflite_path):
        tflite_path = os.path.join(MODELS_DIR, "bullying_yamnet.h5")

    try:
        # Try full TF
        import tensorflow as tf
        model = tf.keras.models.load_model(tflite_path)
        prob  = model.predict(
            embedding[np.newaxis, :], verbose=0)[0][0]
    except Exception:
        try:
            # Try TFLite
            import tflite_runtime.interpreter as tflite
            lite_path = os.path.join(MODELS_DIR,
                                     "bullying_yamnet.tflite")
            interp = tflite.Interpreter(model_path=lite_path)
            interp.allocate_tensors()
            inp_d = interp.get_input_details()
            out_d = interp.get_output_details()
            interp.set_tensor(
                inp_d[0]["index"],
                embedding[np.newaxis,:].astype(np.float32))
            interp.invoke()
            prob = interp.get_tensor(out_d[0]["index"])[0][0]
        except Exception as e:
            print(f"[ERROR] Cannot load model: {e}")
            return

    label = "BULLYING" if prob > 0.5 else "NORMAL"
    conf  = prob if label == "BULLYING" else 1 - prob

    print("\n" + "=" * 45)
    if label == "BULLYING":
        print("  🚨 BULLYING DETECTED")
    else:
        print("  ✅ NORMAL SOUND")
    print(f"  Confidence:      {conf*100:.1f}%")
    print(f"  Bully prob:      {prob*100:.1f}%")
    print(f"  File:            {os.path.basename(audio_path)}")
    print("=" * 45)


def main():
    print("=" * 45)
    print("  BullyDetector V3 — Model Tester")
    print("=" * 45)

    if len(sys.argv) > 1:
        target = sys.argv[1]
        if os.path.isdir(target):
            files = [os.path.join(target, f)
                     for f in os.listdir(target)
                     if f.endswith((".wav",".mp3",".flac"))]
            for f in files:
                predict(f)
        else:
            predict(target)
    else:
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk(); root.withdraw()
            path = filedialog.askopenfilename(
                title="Select audio file",
                filetypes=[
                    ("Audio", "*.wav *.mp3 *.flac *.ogg"),
                    ("All",   "*.*")])
            root.destroy()
            if path:
                predict(path)
        except Exception:
            print("Usage: python test_model_lite.py audio.wav")


if __name__ == "__main__":
    main()
