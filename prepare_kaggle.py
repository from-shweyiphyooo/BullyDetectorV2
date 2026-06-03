"""
prepare_kaggle.py - Combine ALL datasets into one balanced dataset
==================================================================
Handles:
  1. Audio Emotions        → kaggle_data/Emotions/
  2. Scream & Non-Scream   → kaggle_data/scream_nonscream/
  3. Human Screaming       → kaggle_data/human_screaming/
  4. UrbanSound8K          → kaggle_data/UrbanSound8K/

OUTPUT:
  dataset/
  ├── bullying/  ← screaming + angry + fearful + disgusted + sad
  └── normal/    ← non-scream + neutral + happy + urban sounds

USAGE:
  python prepare_kaggle.py
"""

import os
import sys
import shutil
import tkinter as tk
from tkinter import messagebox

# ── Dataset paths (inside kaggle_data folder) ─────────────────────────────────
BASE         = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "kaggle_data")
DATASET_DIR  = "dataset"

# Audio Emotions folders
BULLYING_EMOTIONS = ["Angry", "Fearful", "Disgusted", "Sad"]
NORMAL_EMOTIONS   = ["Neutral", "Happy"]

# UrbanSound8K classes to use as normal sounds
URBAN_NORMAL = [
    "children_playing",
    "street_music",
    "air_conditioner",
    "dog_bark",
]

TARGET_PER_CLASS = 800   # aim for 800 per class = 1600 total balanced


def find_folder(base, candidates):
    """Find a folder by trying multiple possible names."""
    for name in candidates:
        path = os.path.join(base, name)
        if os.path.exists(path):
            return path
    # Try case-insensitive search
    if os.path.exists(base):
        for item in os.listdir(base):
            if item.lower() in [c.lower() for c in candidates]:
                return os.path.join(base, item)
    return None


def collect_audio_files(folder, limit=None):
    """Collect all audio files recursively from a folder."""
    if not folder or not os.path.exists(folder):
        return []
    files = []
    for root, dirs, fnames in os.walk(folder):
        for f in fnames:
            if f.lower().endswith((".wav", ".mp3", ".flac", ".ogg")):
                files.append(os.path.join(root, f))
    if limit:
        files = files[:limit]
    return files


def copy_to_dataset(files, dst_folder, prefix, label):
    """Copy files to dataset folder with unique names."""
    os.makedirs(dst_folder, exist_ok=True)
    copied = 0
    for i, src in enumerate(files):
        ext      = os.path.splitext(src)[1]
        new_name = f"{prefix}_{i:05d}{ext}"
        dst      = os.path.join(dst_folder, new_name)
        if not os.path.exists(dst):
            try:
                shutil.copy2(src, dst)
                copied += 1
            except Exception as e:
                pass
    return copied


def main():
    print("\n" + "=" * 65)
    print("  BullyDetector V3 — Multi-Dataset Preparation")
    print("=" * 65)
    print(f"  Base folder: {BASE}")
    print(f"  Output:      {os.path.abspath(DATASET_DIR)}")
    print(f"  Target:      {TARGET_PER_CLASS} clips per class")
    print("=" * 65)

    # Check base folder exists
    if not os.path.exists(BASE):
        print(f"\n[ERROR] kaggle_data folder not found: {BASE}")
        print("Make sure your datasets are in C:\\BullyDetectorV2\\kaggle_data\\")
        return

    # Show what's in kaggle_data
    print(f"\n[INFO] Contents of kaggle_data/:")
    for item in os.listdir(BASE):
        path  = os.path.join(BASE, item)
        ftype = "folder" if os.path.isdir(path) else "file"
        print(f"  - {item} ({ftype})")

    os.makedirs(os.path.join(DATASET_DIR, "bullying"), exist_ok=True)
    os.makedirs(os.path.join(DATASET_DIR, "normal"),   exist_ok=True)

    bullying_files = []
    normal_files   = []

    # ── 1. Audio Emotions ─────────────────────────────────────────────────────
    print("\n[1/4] Audio Emotions dataset...")
    emotions_path = find_folder(BASE, ["Emotions", "emotions",
                                       "audio-emotions", "Audio Emotions"])
    if emotions_path:
        per_emotion = TARGET_PER_CLASS // len(BULLYING_EMOTIONS)
        for emotion in BULLYING_EMOTIONS:
            folder = find_folder(emotions_path, [emotion, emotion.lower()])
            files  = collect_audio_files(folder, limit=per_emotion)
            bullying_files.extend(files)
            print(f"  ✓ {emotion:<12} → {len(files)} bullying files")

        per_emotion = TARGET_PER_CLASS // len(NORMAL_EMOTIONS)
        for emotion in NORMAL_EMOTIONS:
            folder = find_folder(emotions_path, [emotion, emotion.lower()])
            files  = collect_audio_files(folder, limit=per_emotion)
            normal_files.extend(files)
            print(f"  ✓ {emotion:<12} → {len(files)} normal files")
    else:
        print("  [SKIP] Emotions folder not found")

    # ── 2. Scream and Non-Scream (Screaming / NotScreaming folders) ─────────
    print("\n[2/4] Scream and Non-Scream dataset...")
    scream_folder    = os.path.join(BASE, "Screaming")
    nonscream_folder = os.path.join(BASE, "NotScreaming")

    if os.path.exists(scream_folder):
        files = collect_audio_files(scream_folder, limit=300)
        bullying_files.extend(files)
        print(f"  ✓ Screaming    → {len(files)} bullying files")
    else:
        print("  [SKIP] Screaming folder not found")

    if os.path.exists(nonscream_folder):
        files = collect_audio_files(nonscream_folder, limit=300)
        normal_files.extend(files)
        print(f"  ✓ NotScreaming → {len(files)} normal files")
    else:
        print("  [SKIP] NotScreaming folder not found")

    # ── 3. Human Screaming (Converted_Separately folder) ─────────────────────
    print("\n[3/4] Human Screaming Detection dataset...")
    converted_path = os.path.join(BASE, "Converted_Separately")

    if os.path.exists(converted_path):
        # Check subfolders inside Converted_Separately
        subfolders = [d for d in os.listdir(converted_path)
                      if os.path.isdir(os.path.join(converted_path, d))]
        print(f"  Found subfolders: {subfolders}")

        scream_sub    = find_folder(converted_path,
            ["scream", "Scream", "screaming", "Screaming",
             "yes", "1", "positive", "bully"])
        nonscream_sub = find_folder(converted_path,
            ["non_scream", "non-scream", "nonscream", "NotScreaming",
             "no", "0", "normal", "Normal", "negative", "not_screaming"])

        if scream_sub:
            files = collect_audio_files(scream_sub, limit=300)
            bullying_files.extend(files)
            print(f"  ✓ Screaming    → {len(files)} bullying files")
        elif not subfolders:
            # Files directly in Converted_Separately — treat as screaming
            files = collect_audio_files(converted_path, limit=300)
            bullying_files.extend(files)
            print(f"  ✓ All files    → {len(files)} bullying files")
        else:
            print(f"  [INFO] Could not auto-detect scream subfolder")
            print(f"  Subfolders found: {subfolders}")

        if nonscream_sub:
            files = collect_audio_files(nonscream_sub, limit=300)
            normal_files.extend(files)
            print(f"  ✓ Not Screaming→ {len(files)} normal files")
    else:
        print("  [SKIP] Converted_Separately folder not found")

    # ── 4. UrbanSound8K (fold1-fold10 directly in kaggle_data) ───────────────
    print("\n[4/4] UrbanSound8K dataset...")
    fold_folders = [os.path.join(BASE, f"fold{i}") for i in range(1, 11)]
    fold_folders = [f for f in fold_folders if os.path.exists(f)]

    if fold_folders:
        all_urban = []
        for folder in fold_folders:
            for f in os.listdir(folder):
                if f.lower().endswith((".wav", ".mp3")):
                    all_urban.append(os.path.join(folder, f))

        # Use 400 files as extra normal sounds
        normal_files.extend(all_urban[:400])
        print(f"  ✓ Urban sounds → {min(400, len(all_urban))} normal files")
        print(f"  (from {len(fold_folders)} fold folders)")
    else:
        print("  [SKIP] No fold folders found")

    # ── Balance the classes ───────────────────────────────────────────────────
    print(f"\n[BALANCE] Before balancing:")
    print(f"  Bullying: {len(bullying_files)} files")
    print(f"  Normal:   {len(normal_files)} files")

    # Shuffle and balance
    import random
    random.seed(42)
    random.shuffle(bullying_files)
    random.shuffle(normal_files)

    # Take equal amount from each
    limit        = min(len(bullying_files), len(normal_files), TARGET_PER_CLASS)
    bullying_files = bullying_files[:limit]
    normal_files   = normal_files[:limit]

    print(f"\n[BALANCE] After balancing (limit={limit}):")
    print(f"  Bullying: {len(bullying_files)} files")
    print(f"  Normal:   {len(normal_files)} files")

    # ── Copy to dataset ───────────────────────────────────────────────────────
    print(f"\n[COPY] Copying files to dataset folder...")

    nb = copy_to_dataset(bullying_files,
                         os.path.join(DATASET_DIR, "bullying"),
                         "bully", "bullying")
    nn = copy_to_dataset(normal_files,
                         os.path.join(DATASET_DIR, "normal"),
                         "normal", "normal")

    # ── Summary ───────────────────────────────────────────────────────────────
    ratio = nb / nn if nn > 0 else 999
    print("\n" + "=" * 65)
    print("  DATASET READY")
    print("=" * 65)
    print(f"  Bullying clips: {nb}")
    print(f"  Normal clips:   {nn}")
    print(f"  Total:          {nb + nn}")
    print(f"  Balance ratio:  {ratio:.2f} (ideal = 1.00)")
    print(f"\n  Saved to: {os.path.abspath(DATASET_DIR)}")
    print("=" * 65)

    if nb == 0 or nn == 0:
        print("\n[ERROR] One class is empty!")
        print("Check folder names inside kaggle_data/")
        print("Run this to see what folders you have:")
        print("  dir C:\\BullyDetectorV2\\kaggle_data")
    elif 0.8 <= ratio <= 1.2:
        print("\n  ✅ Perfectly balanced! Ready to train.")
        print(f"\n  Next step:")
        print(f"  1. ZIP the dataset folder")
        print(f"  2. Upload to Google Colab")
        print(f"  3. Run train_yamnet_colab_v2.ipynb")
    else:
        print("\n  ⚠ Slightly imbalanced but acceptable.")

    return nb, nn


if __name__ == "__main__":
    main()
