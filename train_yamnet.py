"""
train_yamnet.py - Fine-tune YAMNet for Bullying Sound Detection
===============================================================
PURPOSE:
  Fine-tunes Google's YAMNet model on your labelled audio dataset
  to detect bullying-related sounds (screaming, crying, aggression)
  vs normal sounds.

REQUIREMENTS:
  pip install tensorflow tensorflow-hub librosa soundfile scikit-learn matplotlib

DATASET STRUCTURE (from audio_labeller.py):
  dataset/
  ├── bullying/   ← WAV files of bullying sounds
  └── normal/     ← WAV files of normal sounds

OUTPUT:
  models/bullying_yamnet.h5        ← trained model
  models/bullying_yamnet.tflite    ← lightweight version for deployment
  models/training_history.png      ← accuracy/loss chart
  models/confusion_matrix.png      ← performance breakdown

USAGE:
  python train_yamnet.py
"""

import os
import sys
import numpy as np
import json
from datetime import datetime

# ── Check libraries ───────────────────────────────────────────────────────────
try:
    import tensorflow as tf
    import tensorflow_hub as hub
    TF_OK = True
except ImportError:
    TF_OK = False
    print("[ERROR] TensorFlow not installed")
    print("Run: pip install tensorflow tensorflow-hub")
    sys.exit(1)

try:
    import librosa
    import soundfile as sf
    AUDIO_OK = True
except ImportError:
    AUDIO_OK = False
    print("[ERROR] librosa not installed")
    print("Run: pip install librosa soundfile")
    sys.exit(1)

try:
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, confusion_matrix
    SK_OK = True
except ImportError:
    SK_OK = False
    print("[ERROR] scikit-learn not installed")
    print("Run: pip install scikit-learn")
    sys.exit(1)

# ── Config ────────────────────────────────────────────────────────────────────
DATASET_DIR   = "dataset"
MODELS_DIR    = "models"
SAMPLE_RATE   = 16000     # YAMNet requires 16kHz
CLIP_DURATION = 5         # seconds
YAMNET_URL    = "https://tfhub.dev/google/yamnet/1"

# Training config
EPOCHS        = 30
BATCH_SIZE    = 16
LEARNING_RATE = 0.001
TEST_SPLIT    = 0.2       # 20% for testing
VAL_SPLIT     = 0.1       # 10% for validation

LABELS        = ["normal", "bullying"]   # 0=normal, 1=bullying

os.makedirs(MODELS_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Load & Preprocess Audio
# ══════════════════════════════════════════════════════════════════════════════

def load_audio(path: str) -> np.ndarray:
    """Load WAV file and resample to 16kHz mono."""
    try:
        data, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
        # Pad or trim to exact clip duration
        target_len = SAMPLE_RATE * CLIP_DURATION
        if len(data) < target_len:
            data = np.pad(data, (0, target_len - len(data)))
        else:
            data = data[:target_len]
        return data.astype(np.float32)
    except Exception as e:
        print(f"  [SKIP] {os.path.basename(path)}: {e}")
        return None


def load_dataset():
    """Load all audio files from dataset/bullying and dataset/normal."""
    X, y = [], []
    total = 0

    for label_idx, label_name in enumerate(LABELS):
        folder = os.path.join(DATASET_DIR, label_name)
        if not os.path.exists(folder):
            print(f"[WARNING] Folder not found: {folder}")
            continue

        files = [f for f in os.listdir(folder)
                 if f.endswith((".wav", ".mp3", ".flac"))]

        print(f"\n[DATA] Loading {label_name}: {len(files)} files...")

        for i, fname in enumerate(files):
            path = os.path.join(folder, fname)
            data = load_audio(path)
            if data is not None:
                X.append(data)
                y.append(label_idx)
                total += 1
                if (i+1) % 20 == 0:
                    print(f"  Loaded {i+1}/{len(files)}")

        print(f"  Done: {len([l for l in y if l == label_idx])} "
              f"{label_name} clips loaded")

    if total == 0:
        print("\n[ERROR] No audio files found in dataset folder!")
        print(f"Expected: {os.path.abspath(DATASET_DIR)}/bullying/ "
              f"and .../normal/")
        sys.exit(1)

    print(f"\n[DATA] Total: {total} clips")
    print(f"  Normal:   {y.count(0)}")
    print(f"  Bullying: {y.count(1)}")

    return np.array(X), np.array(y)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Extract YAMNet Embeddings
# ══════════════════════════════════════════════════════════════════════════════

def extract_embeddings(X: np.ndarray, yamnet_model) -> np.ndarray:
    """
    Pass audio through YAMNet to get 1024-dim embeddings.
    These embeddings capture rich audio features learned from
    521 sound categories — much better than raw audio for training.
    """
    print(f"\n[EMBED] Extracting YAMNet embeddings for "
          f"{len(X)} clips...")
    embeddings = []

    for i, audio in enumerate(X):
        # YAMNet returns: scores, embeddings, log_mel_spectrogram
        scores, embed, _ = yamnet_model(audio)
        # Average embeddings across time frames → single 1024-dim vector
        mean_embed = tf.reduce_mean(embed, axis=0).numpy()
        embeddings.append(mean_embed)

        if (i+1) % 50 == 0:
            print(f"  Processed {i+1}/{len(X)}")

    print(f"  Embedding shape: {np.array(embeddings).shape}")
    return np.array(embeddings)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Build Classification Head
# ══════════════════════════════════════════════════════════════════════════════

def build_model(input_dim: int = 1024) -> tf.keras.Model:
    """
    Build a small classification head on top of YAMNet embeddings.
    YAMNet is frozen — we only train this head.
    Architecture: 1024 → 256 → 128 → 1 (binary classification)
    """
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),

        # Dense layer 1
        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.4),

        # Dense layer 2
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),

        # Dense layer 3
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.2),

        # Output: sigmoid for binary (normal vs bullying)
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ], name="bullying_classifier")

    model.compile(
        optimizer = tf.keras.optimizers.Adam(LEARNING_RATE),
        loss      = "binary_crossentropy",
        metrics   = ["accuracy",
                     tf.keras.metrics.Precision(name="precision"),
                     tf.keras.metrics.Recall(name="recall")]
    )

    model.summary()
    return model


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Train
# ══════════════════════════════════════════════════════════════════════════════

def train(X_embed, y):
    """Split data and train the classification head."""

    # Split: 70% train, 10% val, 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        X_embed, y,
        test_size    = TEST_SPLIT,
        random_state = 42,
        stratify     = y)

    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train,
        test_size    = VAL_SPLIT / (1 - TEST_SPLIT),
        random_state = 42,
        stratify     = y_train)

    print(f"\n[TRAIN] Dataset split:")
    print(f"  Train: {len(X_train)} samples")
    print(f"  Val:   {len(X_val)} samples")
    print(f"  Test:  {len(X_test)} samples")

    # Handle class imbalance
    n_normal   = np.sum(y_train == 0)
    n_bullying = np.sum(y_train == 1)
    if n_normal > 0 and n_bullying > 0:
        weight_normal   = len(y_train) / (2 * n_normal)
        weight_bullying = len(y_train) / (2 * n_bullying)
        class_weight    = {0: weight_normal, 1: weight_bullying}
        print(f"\n[TRAIN] Class weights: "
              f"normal={weight_normal:.2f}, "
              f"bullying={weight_bullying:.2f}")
    else:
        class_weight = None

    model = build_model(X_embed.shape[1])

    # Callbacks
    callbacks = [
        # Stop early if no improvement
        tf.keras.callbacks.EarlyStopping(
            monitor              = "val_accuracy",
            patience             = 8,
            restore_best_weights = True,
            verbose              = 1),

        # Save best model
        tf.keras.callbacks.ModelCheckpoint(
            filepath        = os.path.join(MODELS_DIR,
                                           "bullying_yamnet_best.h5"),
            monitor         = "val_accuracy",
            save_best_only  = True,
            verbose         = 1),

        # Reduce learning rate if stuck
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor  = "val_loss",
            factor   = 0.5,
            patience = 4,
            verbose  = 1),
    ]

    print(f"\n[TRAIN] Starting training for up to {EPOCHS} epochs...")
    print("=" * 60)

    history = model.fit(
        X_train, y_train,
        epochs          = EPOCHS,
        batch_size      = BATCH_SIZE,
        validation_data = (X_val, y_val),
        class_weight    = class_weight,
        callbacks       = callbacks,
        verbose         = 1,
    )

    return model, history, X_test, y_test


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — Evaluate
# ══════════════════════════════════════════════════════════════════════════════

def evaluate(model, X_test, y_test, history):
    """Evaluate model and save charts."""
    print("\n[EVAL] Evaluating on test set...")
    print("=" * 60)

    # Predictions
    y_pred_prob = model.predict(X_test, verbose=0).flatten()
    y_pred      = (y_pred_prob > 0.5).astype(int)

    # Classification report
    report = classification_report(
        y_test, y_pred,
        target_names=LABELS,
        digits=4)
    print(report)

    # Test metrics
    loss, acc, prec, rec = model.evaluate(
        X_test, y_test, verbose=0)
    f1 = 2 * prec * rec / (prec + rec + 1e-8)

    print(f"\n[EVAL] Final Results:")
    print(f"  Accuracy:  {acc*100:.2f}%")
    print(f"  Precision: {prec*100:.2f}%")
    print(f"  Recall:    {rec*100:.2f}%")
    print(f"  F1 Score:  {f1*100:.2f}%")

    # Save charts
    _save_training_chart(history)
    _save_confusion_matrix(y_test, y_pred)

    # Save results JSON
    results = {
        "date":      datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "accuracy":  round(acc * 100, 2),
        "precision": round(prec * 100, 2),
        "recall":    round(rec * 100, 2),
        "f1":        round(f1 * 100, 2),
        "epochs":    len(history.history["loss"]),
        "test_size": len(y_test),
    }
    with open(os.path.join(MODELS_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    return results


def _save_training_chart(history):
    """Save accuracy and loss chart."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        fig.patch.set_facecolor("#111827")

        # Accuracy
        ax1.set_facecolor("#1F2937")
        ax1.plot(history.history["accuracy"],
                 color="#10B981", label="Train", linewidth=2)
        ax1.plot(history.history["val_accuracy"],
                 color="#3B82F6", label="Validation",
                 linewidth=2, linestyle="--")
        ax1.set_title("Accuracy", color="white", pad=10)
        ax1.set_xlabel("Epoch", color="#9CA3AF")
        ax1.set_ylabel("Accuracy", color="#9CA3AF")
        ax1.legend(facecolor="#374151", labelcolor="white")
        ax1.tick_params(colors="#9CA3AF")
        ax1.spines[:].set_color("#374151")

        # Loss
        ax2.set_facecolor("#1F2937")
        ax2.plot(history.history["loss"],
                 color="#EF4444", label="Train", linewidth=2)
        ax2.plot(history.history["val_loss"],
                 color="#F59E0B", label="Validation",
                 linewidth=2, linestyle="--")
        ax2.set_title("Loss", color="white", pad=10)
        ax2.set_xlabel("Epoch", color="#9CA3AF")
        ax2.set_ylabel("Loss", color="#9CA3AF")
        ax2.legend(facecolor="#374151", labelcolor="white")
        ax2.tick_params(colors="#9CA3AF")
        ax2.spines[:].set_color("#374151")

        plt.tight_layout()
        out = os.path.join(MODELS_DIR, "training_history.png")
        plt.savefig(out, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close()
        print(f"\n[CHART] Training history saved: {out}")

    except ImportError:
        print("[CHART] matplotlib not installed — skipping chart")


def _save_confusion_matrix(y_true, y_pred):
    """Save confusion matrix."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        cm = confusion_matrix(y_true, y_pred)

        fig, ax = plt.subplots(figsize=(6, 5))
        fig.patch.set_facecolor("#111827")
        ax.set_facecolor("#1F2937")

        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(LABELS, color="white")
        ax.set_yticklabels(LABELS, color="white")
        ax.set_xlabel("Predicted", color="#9CA3AF")
        ax.set_ylabel("Actual", color="#9CA3AF")
        ax.set_title("Confusion Matrix", color="white", pad=10)
        ax.tick_params(colors="#9CA3AF")
        ax.spines[:].set_color("#374151")

        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i][j]),
                        ha="center", va="center",
                        color="white", fontsize=16,
                        fontweight="bold")

        plt.tight_layout()
        out = os.path.join(MODELS_DIR, "confusion_matrix.png")
        plt.savefig(out, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close()
        print(f"[CHART] Confusion matrix saved: {out}")

    except ImportError:
        pass


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 — Export model
# ══════════════════════════════════════════════════════════════════════════════

def export_model(model):
    """Save model in multiple formats."""

    # Save as H5
    h5_path = os.path.join(MODELS_DIR, "bullying_yamnet.h5")
    model.save(h5_path)
    print(f"\n[EXPORT] Saved H5 model: {h5_path}")

    # Save as TFLite (lightweight for deployment)
    try:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()
        tflite_path  = os.path.join(MODELS_DIR,
                                    "bullying_yamnet.tflite")
        with open(tflite_path, "wb") as f:
            f.write(tflite_model)
        size_kb = os.path.getsize(tflite_path) / 1024
        print(f"[EXPORT] Saved TFLite model: {tflite_path} "
              f"({size_kb:.1f} KB)")
    except Exception as e:
        print(f"[EXPORT] TFLite conversion failed: {e}")

    # Save model config
    config = {
        "model_type":    "YAMNet + Dense classifier",
        "yamnet_url":    YAMNET_URL,
        "labels":        LABELS,
        "sample_rate":   SAMPLE_RATE,
        "clip_duration": CLIP_DURATION,
        "input_dim":     1024,
        "threshold":     0.5,
        "date_trained":  datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    config_path = os.path.join(MODELS_DIR, "model_config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"[EXPORT] Saved config: {config_path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  BullyDetector V3 — YAMNet Training")
    print("=" * 60)
    print(f"  TensorFlow:  {tf.__version__}")
    print(f"  Dataset:     {os.path.abspath(DATASET_DIR)}")
    print(f"  Output:      {os.path.abspath(MODELS_DIR)}")
    print(f"  Epochs:      {EPOCHS}")
    print(f"  Batch size:  {BATCH_SIZE}")
    print("=" * 60)

    # Step 1: Load dataset
    print("\n[STEP 1/5] Loading dataset...")
    X, y = load_dataset()

    # Check minimum data
    if len(X) < 20:
        print(f"\n[WARNING] Only {len(X)} clips found.")
        print("Recommended: at least 50 clips per class")
        print("Use audio_labeller.py to label more clips first")
        if len(X) < 4:
            print("[ERROR] Too few clips to train. Minimum 4 needed.")
            sys.exit(1)

    # Step 2: Load YAMNet
    print("\n[STEP 2/5] Loading YAMNet from TensorFlow Hub...")
    print("  (First run downloads ~30MB — please wait)")
    yamnet = hub.load(YAMNET_URL)
    print("  YAMNet loaded successfully")

    # Step 3: Extract embeddings
    print("\n[STEP 3/5] Extracting embeddings...")
    X_embed = extract_embeddings(X, yamnet)

    # Step 4: Train
    print("\n[STEP 4/5] Training classifier...")
    model, history, X_test, y_test = train(X_embed, y)

    # Step 5: Evaluate
    print("\n[STEP 5/5] Evaluating model...")
    results = evaluate(model, X_test, y_test, history)

    # Export
    export_model(model)

    # Summary
    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE")
    print("=" * 60)
    print(f"  Accuracy:  {results['accuracy']}%")
    print(f"  Precision: {results['precision']}%")
    print(f"  Recall:    {results['recall']}%")
    print(f"  F1 Score:  {results['f1']}%")
    print(f"\n  Model saved to: {os.path.abspath(MODELS_DIR)}")
    print("=" * 60)

    if results["accuracy"] >= 85:
        print("\n  Good accuracy! Model is ready for testing.")
    elif results["accuracy"] >= 70:
        print("\n  Decent accuracy. Consider adding more training data.")
    else:
        print("\n  Low accuracy. Need more labelled data.")
        print("  Tip: Add at least 100 clips per class for better results.")


if __name__ == "__main__":
    main()
