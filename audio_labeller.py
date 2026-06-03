"""
audio_labeller.py - Audio Labelling Tool for BullyDetector V3
=====================================================================
PURPOSE:
  - Load a long audio file (from client or Kaggle)
  - Automatically slice into 5-second clips
  - Play each clip and label it: Bullying / Normal / Skip
  - Save labelled clips into organised folders ready for YAMNet training

FOLDER OUTPUT:
  dataset/
  ├── bullying/   ← clips you labelled as bullying
  ├── normal/     ← clips you labelled as normal
  └── labels.csv  ← full log of all labels

INSTALL:
  pip install librosa soundfile

USAGE:
  python audio_labeller.py
"""

import tkinter as tk
from tkinter import filedialog, messagebox
import threading
import os
import csv
import time
import json
import math
from datetime import datetime

# ── Try importing audio libraries ────────────────────────────────────────────
try:
    import librosa
    import soundfile as sf
    import numpy as np
    AUDIO_OK = True
except ImportError:
    AUDIO_OK = False

# ── Try importing playback ────────────────────────────────────────────────────
try:
    import pygame
    pygame.mixer.init()
    PLAY_OK = True
except ImportError:
    PLAY_OK = False

# ── Colours ───────────────────────────────────────────────────────────────────
C = {
    "bg":      "#111827",
    "panel":   "#1F2937",
    "card":    "#374151",
    "green":   "#10B981",
    "red":     "#EF4444",
    "yellow":  "#F59E0B",
    "blue":    "#3B82F6",
    "muted":   "#9CA3AF",
    "text":    "#F9FAFB",
    "border":  "#4B5563",
    "nav":     "#0F172A",
}

FH = "Segoe UI"
FB = "Segoe UI"
FM = "Segoe UI Mono"

CLIP_SECONDS  = 5      # seconds per clip
SAMPLE_RATE   = 16000  # 16kHz for YAMNet
DATASET_DIR   = "dataset"
CSV_FILE      = os.path.join(DATASET_DIR, "labels.csv")


class AudioLabeller(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("BullyDetector V3 — Audio Labelling Tool")
        self.geometry("900x680")
        self.configure(bg=C["bg"])
        self.resizable(True, True)

        # State
        self.audio_path    = None
        self.audio_data    = None
        self.sample_rate   = SAMPLE_RATE
        self.clips         = []        # list of (start, end, array)
        self.current_idx   = 0
        self.labels        = {}        # idx → "bullying" / "normal" / "skip"
        self.is_playing    = False
        self._play_thread  = None

        # Stats
        self.total_bullying = 0
        self.total_normal   = 0
        self.total_skip     = 0

        self._build()
        self._setup_dataset_dir()

        # Keyboard shortcuts
        self.bind("<space>", lambda e: self._play_clip())
        self.bind("<b>",     lambda e: self._label("bullying"))
        self.bind("<n>",     lambda e: self._label("normal"))
        self.bind("<s>",     lambda e: self._label("skip"))
        self.bind("<Left>",  lambda e: self._nav(-1))
        self.bind("<Right>", lambda e: self._nav(1))

    def _setup_dataset_dir(self):
        os.makedirs(os.path.join(DATASET_DIR, "bullying"), exist_ok=True)
        os.makedirs(os.path.join(DATASET_DIR, "normal"),   exist_ok=True)
        if not os.path.exists(CSV_FILE):
            with open(CSV_FILE, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["filename", "label", "start_s",
                             "end_s", "timestamp"])

    def _build(self):
        # ── Header ────────────────────────────────────────────────────────────
        hdr = tk.Frame(self, bg=C["nav"])
        hdr.pack(fill="x")
        tk.Label(hdr, text="BullyDetector V3",
                 bg=C["nav"], fg=C["text"],
                 font=(FH, 14, "bold")).pack(side="left", padx=20, pady=12)
        tk.Label(hdr, text="Audio Labelling Tool",
                 bg=C["nav"], fg=C["muted"],
                 font=(FB, 10)).pack(side="left")
        tk.Frame(self, bg=C["border"], height=1).pack(fill="x")

        # ── Top: File load + stats ────────────────────────────────────────────
        top = tk.Frame(self, bg=C["bg"])
        top.pack(fill="x", padx=20, pady=(16,0))

        # File section
        file_card = tk.Frame(top, bg=C["panel"],
                             highlightthickness=1,
                             highlightbackground=C["border"])
        file_card.pack(side="left", fill="x", expand=True, padx=(0,10))

        tk.Label(file_card, text="AUDIO FILE",
                 bg=C["panel"], fg=C["muted"],
                 font=(FB, 8, "bold")).pack(anchor="w", padx=14, pady=(10,4))

        file_row = tk.Frame(file_card, bg=C["panel"])
        file_row.pack(fill="x", padx=14, pady=(0,10))

        self.file_lbl = tk.Label(file_row,
                                  text="No file loaded",
                                  bg=C["panel"], fg=C["muted"],
                                  font=(FM, 9), anchor="w")
        self.file_lbl.pack(side="left", fill="x", expand=True)

        tk.Button(file_row, text="Load Audio File",
                  bg=C["blue"], fg="white",
                  font=(FB, 9, "bold"),
                  relief="flat", padx=14, pady=6,
                  cursor="hand2",
                  activebackground="#2563EB",
                  command=self._load_file).pack(side="right")

        # Stats section
        stats_card = tk.Frame(top, bg=C["panel"],
                               highlightthickness=1,
                               highlightbackground=C["border"])
        stats_card.pack(side="right")

        tk.Label(stats_card, text="DATASET STATS",
                 bg=C["panel"], fg=C["muted"],
                 font=(FB, 8, "bold")).pack(anchor="w", padx=14, pady=(10,4))

        stats_row = tk.Frame(stats_card, bg=C["panel"])
        stats_row.pack(padx=14, pady=(0,10))

        for label, col, attr in [
            ("Bullying", C["red"],    "stat_bully"),
            ("Normal",   C["green"],  "stat_normal"),
            ("Skipped",  C["muted"],  "stat_skip"),
        ]:
            f = tk.Frame(stats_row, bg=C["panel"])
            f.pack(side="left", padx=12)
            v = tk.Label(f, text="0",
                         bg=C["panel"], fg=col,
                         font=(FH, 22, "bold"))
            v.pack()
            tk.Label(f, text=label,
                     bg=C["panel"], fg=C["muted"],
                     font=(FB, 8)).pack()
            setattr(self, attr, v)

        # ── Progress bar ──────────────────────────────────────────────────────
        prog_frame = tk.Frame(self, bg=C["bg"])
        prog_frame.pack(fill="x", padx=20, pady=(12,0))

        prog_top = tk.Frame(prog_frame, bg=C["bg"])
        prog_top.pack(fill="x")
        tk.Label(prog_top, text="PROGRESS",
                 bg=C["bg"], fg=C["muted"],
                 font=(FB, 8, "bold")).pack(side="left")
        self.prog_lbl = tk.Label(prog_top, text="0 / 0 clips",
                                  bg=C["bg"], fg=C["muted"],
                                  font=(FM, 8))
        self.prog_lbl.pack(side="right")

        self.prog_bar_bg = tk.Frame(prog_frame, bg=C["panel"],
                                     height=8)
        self.prog_bar_bg.pack(fill="x", pady=(4,0))
        self.prog_bar = tk.Frame(self.prog_bar_bg, bg=C["green"],
                                  height=8, width=0)
        self.prog_bar.place(x=0, y=0, height=8)

        # ── Main: Waveform + controls ─────────────────────────────────────────
        mid = tk.Frame(self, bg=C["bg"])
        mid.pack(fill="both", expand=True, padx=20, pady=(12,0))

        # Waveform canvas
        wave_card = tk.Frame(mid, bg=C["panel"],
                              highlightthickness=1,
                              highlightbackground=C["border"])
        wave_card.pack(fill="both", expand=True)

        wave_top = tk.Frame(wave_card, bg=C["panel"])
        wave_top.pack(fill="x", padx=14, pady=(10,4))
        tk.Label(wave_top, text="WAVEFORM",
                 bg=C["panel"], fg=C["muted"],
                 font=(FB, 8, "bold")).pack(side="left")
        self.clip_info = tk.Label(wave_top, text="Load a file to begin",
                                   bg=C["panel"], fg=C["muted"],
                                   font=(FM, 9))
        self.clip_info.pack(side="right")

        self.wave_cv = tk.Canvas(wave_card, height=150,
                                  bg=C["nav"],
                                  highlightthickness=0)
        self.wave_cv.pack(fill="both", expand=True,
                          padx=14, pady=(0,14))

        # Label display
        self.label_display = tk.Label(wave_card,
                                       text="",
                                       bg=C["panel"], fg=C["muted"],
                                       font=(FH, 13, "bold"))
        self.label_display.pack(pady=(0,10))

        # ── Controls ──────────────────────────────────────────────────────────
        ctrl = tk.Frame(self, bg=C["bg"])
        ctrl.pack(fill="x", padx=20, pady=(10,0))

        # Navigation
        nav_frame = tk.Frame(ctrl, bg=C["bg"])
        nav_frame.pack(side="left")

        self.btn_prev = tk.Button(nav_frame, text="◀  Prev",
                                   bg=C["panel"], fg=C["muted"],
                                   font=(FB, 10), relief="flat",
                                   padx=16, pady=8, cursor="hand2",
                                   state="disabled",
                                   command=lambda: self._nav(-1))
        self.btn_prev.pack(side="left", padx=(0,6))

        self.btn_play = tk.Button(nav_frame, text="▶  Play Clip",
                                   bg=C["blue"], fg="white",
                                   font=(FB, 10, "bold"), relief="flat",
                                   padx=20, pady=8, cursor="hand2",
                                   state="disabled",
                                   activebackground="#2563EB",
                                   command=self._play_clip)
        self.btn_play.pack(side="left", padx=(0,6))

        self.btn_next = tk.Button(nav_frame, text="Next  ▶",
                                   bg=C["panel"], fg=C["muted"],
                                   font=(FB, 10), relief="flat",
                                   padx=16, pady=8, cursor="hand2",
                                   state="disabled",
                                   command=lambda: self._nav(1))
        self.btn_next.pack(side="left")

        # Label buttons
        lbl_frame = tk.Frame(ctrl, bg=C["bg"])
        lbl_frame.pack(side="right")

        tk.Label(lbl_frame, text="Label this clip:",
                 bg=C["bg"], fg=C["muted"],
                 font=(FB, 9)).pack(side="left", padx=(0,10))

        self.btn_bully = tk.Button(lbl_frame, text="🚨  Bullying  [B]",
                                    bg=C["red"], fg="white",
                                    font=(FB, 11, "bold"), relief="flat",
                                    padx=20, pady=8, cursor="hand2",
                                    state="disabled",
                                    activebackground="#CC1010",
                                    command=lambda: self._label("bullying"))
        self.btn_bully.pack(side="left", padx=(0,6))

        self.btn_normal = tk.Button(lbl_frame, text="✅  Normal  [N]",
                                     bg=C["green"], fg="white",
                                     font=(FB, 11, "bold"), relief="flat",
                                     padx=20, pady=8, cursor="hand2",
                                     state="disabled",
                                     activebackground="#059669",
                                     command=lambda: self._label("normal"))
        self.btn_normal.pack(side="left", padx=(0,6))

        self.btn_skip = tk.Button(lbl_frame, text="⏭  Skip  [S]",
                                   bg=C["panel"], fg=C["muted"],
                                   font=(FB, 11), relief="flat",
                                   padx=20, pady=8, cursor="hand2",
                                   state="disabled",
                                   activebackground=C["border"],
                                   command=lambda: self._label("skip"))
        self.btn_skip.pack(side="left")

        # ── Bottom: Export + shortcuts ────────────────────────────────────────
        tk.Frame(self, bg=C["border"], height=1).pack(
            fill="x", padx=20, pady=(12,0))

        bot = tk.Frame(self, bg=C["bg"])
        bot.pack(fill="x", padx=20, pady=(8,12))

        tk.Label(bot,
                 text="Shortcuts:  [Space] Play  [B] Bullying  "
                      "[N] Normal  [S] Skip  [←/→] Navigate",
                 bg=C["bg"], fg=C["muted"],
                 font=(FB, 8)).pack(side="left")

        tk.Button(bot, text="Export Dataset Summary",
                  bg=C["yellow"], fg=C["nav"],
                  font=(FB, 9, "bold"), relief="flat",
                  padx=16, pady=6, cursor="hand2",
                  activebackground="#D97706",
                  command=self._export_summary).pack(side="right")

        # ── Status bar ────────────────────────────────────────────────────────
        tk.Frame(self, bg=C["border"], height=1).pack(fill="x")
        sb = tk.Frame(self, bg=C["nav"], height=28)
        sb.pack(fill="x")
        sb.pack_propagate(False)
        self.status_lbl = tk.Label(sb,
                                    text="Ready — Load an audio file to begin",
                                    bg=C["nav"], fg=C["muted"],
                                    font=(FB, 8))
        self.status_lbl.pack(side="left", padx=16)

    # ── Load file ─────────────────────────────────────────────────────────────
    def _load_file(self):
        if not AUDIO_OK:
            messagebox.showerror("Missing Library",
                "Please install librosa:\n\npip install librosa soundfile")
            return

        path = filedialog.askopenfilename(
            title="Select Audio File",
            filetypes=[
                ("Audio files", "*.wav *.mp3 *.m4a *.flac *.ogg"),
                ("All files",   "*.*")
            ])
        if not path:
            return

        self.audio_path = path
        fname = os.path.basename(path)
        self.file_lbl.config(text=fname, fg=C["text"])
        self._set_status(f"Loading {fname}...")
        self.btn_play.config(state="disabled")

        threading.Thread(target=self._do_load,
                         daemon=True).start()

    def _do_load(self):
        try:
            self._set_status("Loading audio — please wait...")
            data, sr = librosa.load(
                self.audio_path,
                sr=SAMPLE_RATE,
                mono=True)

            self.audio_data  = data
            self.sample_rate = sr
            dur = len(data) / sr

            # Slice into CLIP_SECONDS clips
            clips = []
            step  = CLIP_SECONDS * sr
            for i in range(0, len(data) - step, step):
                clips.append((i / sr,
                               (i + step) / sr,
                               data[i:i+step]))

            self.clips       = clips
            self.current_idx = 0

            self.after(0, lambda: self._on_load_done(dur))

        except Exception as e:
            self.after(0, lambda: self._set_status(
                f"Error loading file: {e}"))

    def _on_load_done(self, duration):
        n = len(self.clips)
        self._set_status(
            f"Loaded {duration:.1f}s audio → {n} clips "
            f"× {CLIP_SECONDS}s each")
        self._set_buttons_enabled(True)
        self._show_clip(0)

    # ── Show clip ─────────────────────────────────────────────────────────────
    def _show_clip(self, idx):
        if not self.clips:
            return
        idx = max(0, min(idx, len(self.clips)-1))
        self.current_idx = idx

        start, end, data = self.clips[idx]
        self.clip_info.config(
            text=f"Clip {idx+1} / {len(self.clips)}  "
                 f"({start:.1f}s – {end:.1f}s)")

        # Update progress
        pct = (idx + 1) / len(self.clips)
        self.prog_lbl.config(
            text=f"{idx+1} / {len(self.clips)} clips")
        self.prog_bar_bg.update_idletasks()
        bar_w = int(self.prog_bar_bg.winfo_width() * pct)
        self.prog_bar.place(x=0, y=0, height=8, width=bar_w)

        # Draw waveform
        self._draw_waveform(data)

        # Show existing label if any
        lbl = self.labels.get(idx)
        if lbl == "bullying":
            self.label_display.config(
                text="BULLYING", fg=C["red"])
            self.wave_cv.config(bg="#1A0808")
        elif lbl == "normal":
            self.label_display.config(
                text="NORMAL", fg=C["green"])
            self.wave_cv.config(bg="#0A1A0F")
        elif lbl == "skip":
            self.label_display.config(
                text="SKIPPED", fg=C["muted"])
            self.wave_cv.config(bg=C["nav"])
        else:
            self.label_display.config(text="", fg=C["muted"])
            self.wave_cv.config(bg=C["nav"])

        # Nav buttons
        self.btn_prev.config(
            state="normal" if idx > 0 else "disabled")
        self.btn_next.config(
            state="normal" if idx < len(self.clips)-1 else "disabled")

    def _draw_waveform(self, data):
        c = self.wave_cv
        c.update_idletasks()
        w = c.winfo_width()
        h = c.winfo_height()
        if w < 2 or h < 2:
            return
        c.delete("all")

        mid    = h // 2
        n_bars = min(200, w // 3)
        chunk  = max(1, len(data) // n_bars)
        bw     = w / n_bars

        # Draw centre line
        c.create_line(0, mid, w, mid,
                      fill=C["border"], width=1)

        for i in range(n_bars):
            seg   = data[i*chunk:(i+1)*chunk]
            if len(seg) == 0:
                continue
            amp   = float(np.max(np.abs(seg)))
            amp   = min(amp * (mid - 4), mid - 4)
            amp   = max(amp, 1)
            x     = i * bw
            alpha = 0.3 + (i / n_bars) * 0.7
            col   = _blend(C["blue"], C["nav"], alpha)
            c.create_rectangle(x+1, mid-amp, x+bw-1, mid+amp,
                                fill=col, outline="")

    # ── Play clip ─────────────────────────────────────────────────────────────
    def _play_clip(self):
        if not self.clips:
            return
        if not PLAY_OK:
            self._set_status(
                "pygame not installed — pip install pygame")
            return

        _, _, data = self.clips[self.current_idx]

        def _play():
            try:
                import io
                import wave
                import struct

                # Convert to 16-bit PCM wav in memory
                buf = io.BytesIO()
                with wave.open(buf, 'wb') as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(SAMPLE_RATE)
                    pcm = (data * 32767).astype(np.int16)
                    wf.writeframes(pcm.tobytes())

                buf.seek(0)
                pygame.mixer.music.load(buf)
                pygame.mixer.music.play()
                self.after(0, lambda: self.btn_play.config(
                    text="⏸  Playing...", bg=C["yellow"],
                    fg=C["nav"]))

                # Wait until done
                while pygame.mixer.music.get_busy():
                    time.sleep(0.1)

                self.after(0, lambda: self.btn_play.config(
                    text="▶  Play Clip", bg=C["blue"],
                    fg="white"))
            except Exception as e:
                self.after(0, lambda: self._set_status(
                    f"Playback error: {e}"))

        self._play_thread = threading.Thread(
            target=_play, daemon=True)
        self._play_thread.start()

    # ── Label ─────────────────────────────────────────────────────────────────
    def _label(self, label):
        if not self.clips:
            return
        idx = self.current_idx

        # Update label count if changing
        old = self.labels.get(idx)
        if old == "bullying": self.total_bullying -= 1
        elif old == "normal": self.total_normal   -= 1
        elif old == "skip":   self.total_skip     -= 1

        self.labels[idx] = label

        if label == "bullying": self.total_bullying += 1
        elif label == "normal": self.total_normal   += 1
        elif label == "skip":   self.total_skip     += 1

        self._update_stats()

        # Save clip to dataset folder
        if label in ("bullying", "normal"):
            self._save_clip(idx, label)

        self._set_status(
            f"Clip {idx+1} labelled as {label.upper()}")

        # Auto-advance to next clip
        if idx < len(self.clips) - 1:
            self._show_clip(idx + 1)
        else:
            self._show_clip(idx)
            messagebox.showinfo(
                "Done!",
                f"All clips labelled!\n\n"
                f"Bullying: {self.total_bullying}\n"
                f"Normal:   {self.total_normal}\n"
                f"Skipped:  {self.total_skip}\n\n"
                f"Saved to: {os.path.abspath(DATASET_DIR)}")

    def _save_clip(self, idx, label):
        try:
            _, _, data  = self.clips[idx]
            src_name    = os.path.splitext(
                os.path.basename(self.audio_path))[0]
            fname       = f"{src_name}_clip{idx:04d}.wav"
            out_path    = os.path.join(DATASET_DIR, label, fname)

            sf.write(out_path, data, SAMPLE_RATE)

            # Append to CSV
            with open(CSV_FILE, "a", newline="") as f:
                w = csv.writer(f)
                start, end, _ = self.clips[idx]
                w.writerow([fname, label, f"{start:.2f}",
                             f"{end:.2f}",
                             datetime.now().strftime(
                                 "%Y-%m-%d %H:%M:%S")])
        except Exception as e:
            self._set_status(f"Save error: {e}")

    # ── Navigation ────────────────────────────────────────────────────────────
    def _nav(self, direction):
        if not self.clips:
            return
        new_idx = self.current_idx + direction
        new_idx = max(0, min(new_idx, len(self.clips)-1))
        self._show_clip(new_idx)

    # ── Update stats ──────────────────────────────────────────────────────────
    def _update_stats(self):
        self.stat_bully.config(text=str(self.total_bullying))
        self.stat_normal.config(text=str(self.total_normal))
        self.stat_skip.config(text=str(self.total_skip))

    # ── Export summary ────────────────────────────────────────────────────────
    def _export_summary(self):
        total  = self.total_bullying + self.total_normal
        if total == 0:
            messagebox.showinfo("No Data", "No clips labelled yet.")
            return

        summary = {
            "date":           datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "total_clips":    len(self.clips),
            "labelled":       total,
            "bullying":       self.total_bullying,
            "normal":         self.total_normal,
            "skipped":        self.total_skip,
            "bullying_pct":   f"{self.total_bullying/total*100:.1f}%",
            "normal_pct":     f"{self.total_normal/total*100:.1f}%",
            "dataset_path":   os.path.abspath(DATASET_DIR),
            "csv_file":       os.path.abspath(CSV_FILE),
        }

        path = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON", "*.json"), ("All", "*.*")],
            initialfile="dataset_summary.json",
            title="Save Summary")
        if path:
            with open(path, "w") as f:
                json.dump(summary, f, indent=2)
            messagebox.showinfo("Saved",
                f"Summary saved to:\n{path}\n\n"
                f"Bullying clips: {self.total_bullying}\n"
                f"Normal clips:   {self.total_normal}")

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _set_status(self, msg):
        try:
            self.status_lbl.config(text=msg)
        except: pass

    def _set_buttons_enabled(self, v):
        state = "normal" if v else "disabled"
        for btn in [self.btn_play, self.btn_bully,
                    self.btn_normal, self.btn_skip]:
            btn.config(state=state)


def _blend(c1, c2, a):
    r1,g1,b1=int(c1[1:3],16),int(c1[3:5],16),int(c1[5:7],16)
    r2,g2,b2=int(c2[1:3],16),int(c2[3:5],16),int(c2[5:7],16)
    return "#{:02x}{:02x}{:02x}".format(
        int(r1*a+r2*(1-a)),
        int(g1*a+g2*(1-a)),
        int(b1*a+b2*(1-a)))


if __name__ == "__main__":
    if not AUDIO_OK:
        import tkinter.messagebox as mb
        root = tk.Tk(); root.withdraw()
        mb.showerror("Missing Libraries",
            "Please install required libraries first:\n\n"
            "pip install librosa soundfile\n"
            "pip install pygame  (for audio playback)")
        root.destroy()
    else:
        app = AudioLabeller()
        app.mainloop()
