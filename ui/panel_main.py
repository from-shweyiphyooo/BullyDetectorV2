"""
panel_main.py - Complete clean rewrite. No mixed old/new code.
"""
import tkinter as tk
from tkinter import filedialog
import threading
import queue
import time
import os
import math
from datetime import datetime

from theme    import C
from recorder import ContinuousRecorder
from detector import transcribe, is_toxic
from db       import save_microphone, save_detection
from config   import RECORDINGS_DIR

FH = "Segoe UI"
FB = "Segoe UI"
FM = "Segoe UI Mono"

CHUNK_SECS = 5


# ── MicCard ───────────────────────────────────────────────────────────────────

class MicCard(tk.Frame):
    def __init__(self, parent, mic, on_stop, on_start, **kw):
        super().__init__(parent, bg=C["panel"],
                         highlightthickness=2,
                         highlightbackground=C["green"], **kw)
        self.mic        = mic
        self._on_stop   = on_stop
        self._on_start  = on_start
        self.running    = True
        self.wave_data  = [0.0] * 40
        self._pr        = 5.0
        self._pg        = True

        # Build UI first, then start animations
        self._build()
        self.after(100, self._tick_wave)
        self.after(100, self._tick_pulse)

    def _build(self):
        mid  = self.mic["id"]
        name = self.mic["name"]

        # ── Header ────────────────────────────────────────────────────────────
        hdr = tk.Frame(self, bg=C["card2"])
        hdr.pack(fill="x")

        # Left: pulse + name
        lh = tk.Frame(hdr, bg=C["card2"])
        lh.pack(side="left", padx=10, pady=8, fill="x", expand=True)

        self.pulse_cv = tk.Canvas(lh, width=12, height=12,
                                  bg=C["card2"], highlightthickness=0)
        self.pulse_cv.pack(side="left", padx=(0,6))

        icon = "🎥" if any(x in name.lower()
                           for x in ["webcam","logitech","camera"]) else "🎙"
        tk.Label(lh, text=f"{icon}  {name}",
                 bg=C["card2"], fg=C["text"],
                 font=(FH, 9, "bold"),
                 wraplength=260,
                 justify="left").pack(side="left", anchor="w")

        # Right: Start + Stop buttons
        btn_frame = tk.Frame(hdr, bg=C["card2"])
        btn_frame.pack(side="right", padx=8, pady=6)

        self.btn_start = tk.Button(
            btn_frame, text="Start",
            bg=C["panel"], fg=C["green"],
            font=(FB, 8, "bold"),
            relief="solid", bd=1,
            highlightbackground=C["green"],
            padx=10, pady=3,
            cursor="hand2",
            state="disabled",
            activebackground=C["green_dim"],
            activeforeground="white",
            command=lambda: self._on_start(mid))
        self.btn_start.pack(side="left", padx=(0,4))

        self.btn_stop = tk.Button(
            btn_frame, text="Stop",
            bg=C["red"], fg="white",
            font=(FB, 8, "bold"),
            relief="flat",
            padx=10, pady=3,
            cursor="hand2",
            activebackground="#cc1010",
            activeforeground="white",
            command=lambda: self._on_stop(mid))
        self.btn_stop.pack(side="left")

        tk.Frame(self, bg=C["border"], height=1).pack(fill="x")

        # ── Waveform ──────────────────────────────────────────────────────────
        self.wave_cv = tk.Canvas(self, height=50, bg=C["wave"],
                                 highlightthickness=0)
        self.wave_cv.pack(fill="x")

        tk.Frame(self, bg=C["border"], height=1).pack(fill="x")

        # ── Status pill ───────────────────────────────────────────────────────
        bot = tk.Frame(self, bg=C["panel"])
        bot.pack(fill="x", padx=10, pady=8)

        self.status_pill = tk.Label(bot,
                                    text="🎙  Listening",
                                    bg=C["green_dim"], fg="white",
                                    font=(FB, 8, "bold"),
                                    padx=10, pady=3)
        self.status_pill.pack(side="left")

        self.timer_lbl = tk.Label(bot, text="",
                                  bg=C["panel"], fg=C["muted"],
                                  font=(FM, 8))
        self.timer_lbl.pack(side="right")

    # ── Public ────────────────────────────────────────────────────────────────
    def set_status(self, text):
        if not self.winfo_exists():
            return
        t = text.upper()
        if "RECORD" in t or "LISTEN" in t:
            self.status_pill.config(text="🎙  Listening",
                                    bg=C["green_dim"], fg="white")
            self.configure(highlightbackground=C["green"])
        elif "TRANSCRIB" in t or "PROCESS" in t:
            self.status_pill.config(text="📝  Processing",
                                    bg=C["blue"], fg="white")
        elif "ANALYS" in t:
            self.status_pill.config(text="🔍  Analysing",
                                    bg=C["yellow"], fg="white")
        elif "ALERT" in t:
            self.status_pill.config(text="🚨  Alert!",
                                    bg=C["red"], fg="white")
        elif "SILENT" in t:
            self.status_pill.config(text="🔇  Silence",
                                    bg=C["card2"], fg=C["muted"])
        elif "STOP" in t:
            self.status_pill.config(text="⚫  Stopped",
                                    bg=C["card2"], fg=C["muted"])
            self.configure(highlightbackground=C["border"])

    def set_timer(self, elapsed, total):
        if not self.winfo_exists():
            return
        if total > 0:
            pct = min(1.0, elapsed / total)
            col = C["red"] if pct > 0.8 else C["green"]
            self.timer_lbl.config(
                text=f"{elapsed:.0f}s / {total}s", fg=col)

    def set_running(self, v):
        self.running = v
        if not v:
            self.configure(highlightbackground=C["border"])
            try:
                self.btn_stop.config(
                    state="disabled", bg=C["border"], fg=C["muted"],
                    relief="flat")
                self.btn_start.config(
                    state="normal", bg=C["green"], fg=C["bg"],
                    relief="flat")
            except Exception:
                pass
            self.set_status("STOPPED")
        else:
            self.configure(highlightbackground=C["green"])
            try:
                self.btn_stop.config(
                    state="normal", bg=C["red"], fg="white",
                    relief="flat")
                self.btn_start.config(
                    state="disabled", bg=C["panel"], fg=C["green"],
                    relief="solid")
            except Exception:
                pass

    def push_level(self, lvl):
        self.wave_data.pop(0)
        self.wave_data.append(lvl)

    def _tick_wave(self):
        if not self.winfo_exists():
            return
        c = self.wave_cv
        c.update_idletasks()
        w = c.winfo_width()
        h = c.winfo_height()
        if w > 2 and h > 2:
            c.delete("all")
            mid = h // 2
            bw  = w / len(self.wave_data)
            col = C["green"] if self.running else C["muted"]
            for i, lvl in enumerate(self.wave_data):
                x   = i * bw
                amp = min(lvl * 360, mid - 2)
                amp = max(amp, 1)
                a   = 0.15 + (i / len(self.wave_data)) * 0.85
                shade = _blend(col, C["wave"], a)
                c.create_rectangle(x+1, mid-amp, x+bw-1, mid+amp,
                                   fill=shade, outline="")
            c.create_line(0, mid, w, mid, fill=C["border"])
            if self.running:
                c.create_oval(w-10, 3, w-3, 10,
                              fill=C["red"], outline="")
        self.after(80, self._tick_wave)

    def _tick_pulse(self):
        if not self.winfo_exists():
            return
        c = self.pulse_cv
        c.delete("all")
        if self.running:
            r = self._pr
            c.create_oval(6-r, 6-r, 6+r, 6+r,
                          outline=_blend(C["green"], C["card2"], 0.3),
                          width=1)
            c.create_oval(3, 3, 9, 9, fill=C["green"], outline="")
            self._pr += (0.2 if self._pg else -0.2)
            if self._pr >= 5: self._pg = False
            if self._pr <= 2: self._pg = True
        else:
            c.create_oval(3, 3, 9, 9, fill=C["muted"], outline="")
        self.after(60, self._tick_pulse)


# ── MicMonitor ────────────────────────────────────────────────────────────────

class MicMonitor:
    def __init__(self, mic, ui_queue, models_ready):
        self.mic    = mic
        self.q      = ui_queue
        self.stop   = threading.Event()
        self.aq     = queue.Queue()
        self._ready = models_ready
        self._alive = False

    def start(self, on_level):
        self._alive = True
        threading.Thread(target=self._loop,
                         args=(on_level,), daemon=True).start()

    def stop_now(self):
        self.stop.set()
        self._alive = False

    def is_alive(self):
        return self._alive

    def _loop(self, on_level):
        mid  = self.mic["id"]
        name = self.mic["name"]
        n    = 0

        if not self._ready.is_set():
            self.q.put(("card_status", (mid, "Loading...")))
            self._ready.wait()

        rec = ContinuousRecorder(
            device_id     = self.mic["device_id"],
            stop_event    = self.stop,
            result_queue  = self.aq,
            on_level      = on_level,
            chunk_seconds = CHUNK_SECS,
        )
        rec.start()

        self.q.put(("card_status",      (mid, "RECORDING")))
        self.q.put(("card_timer_start", (mid, CHUNK_SECS)))

        while not self.stop.is_set():
            try:
                path = self.aq.get(timeout=1)
            except queue.Empty:
                continue

            if path is None:
                break
            if self.stop.is_set():
                try: os.remove(path)
                except: pass
                break

            # Drain stale chunks
            while True:
                try:
                    newer = self.aq.get_nowait()
                    if newer is None:
                        self.aq.put(None)
                        path = None
                        break
                    try: os.remove(path)
                    except: pass
                    path = newer
                except queue.Empty:
                    break
            if path is None:
                break

            n += 1
            self.q.put(("card_status",      (mid, "TRANSCRIBING")))
            self.q.put(("card_timer_start", (mid, 30)))

            t0 = time.time()

            def on_seg(partial, _mid=mid):
                self.q.put(("live_text", (_mid, partial)))

            tx = transcribe(path, on_segment=on_seg)
            self.q.put(("card_timer_stop", mid))
            print(f"[{name}] #{n}: {time.time()-t0:.1f}s -> '{tx[:60]}'")

            try: os.remove(path)
            except: pass

            if self.stop.is_set():
                break

            if not tx or not tx.strip():
                self.q.put(("live_text",       (mid, "")))
                self.q.put(("card_status",     (mid, "SILENT")))
                self.q.put(("card_timer_start",(mid, CHUNK_SECS)))
                continue

            self.q.put(("card_status",      (mid, "ANALYSING")))
            self.q.put(("card_timer_start", (mid, 5)))

            result, scores = is_toxic(tx)
            self.q.put(("card_timer_stop", mid))

            if self.stop.is_set():
                break

            save_detection(mic_id=mid, transcript=tx,
                           result="YES" if result else "NO",
                           scores=scores, alerted=result)

            pct  = int(scores.get("toxic", 0) * 100)
            cert = ("High"   if pct > 70 else
                    "Medium" if pct > 40 else "Low")

            if result:
                self.q.put(("bully_alert", {
                    "mic_id": mid, "name": name,
                    "transcript": tx, "scores": scores,
                    "certainty": cert,
                    "time": datetime.now().strftime("%H:%M:%S"),
                }))
                from telegram_bot import send_alert
                send_alert(mic_name=name, transcript=tx, scores=scores)
                self.q.put(("card_status", (mid, "ALERT")))
                time.sleep(0.5)

                try:
                    from alert_server import add_alert as api_add
                    api_add(name, tx, scores, cert)
                except: pass

                try:
                    from mqtt_client import publish_alert
                    publish_alert(name, tx, scores, cert)
                except: pass
            else:
                try:
                    from mqtt_client import publish_safe
                    publish_safe(name, tx)
                except: pass

            if not self.stop.is_set():
                self.q.put(("card_status",      (mid, "RECORDING")))
                self.q.put(("card_timer_start", (mid, CHUNK_SECS)))

        self._alive = False
        self.q.put(("card_status",     (mid, "STOPPED")))
        self.q.put(("card_timer_stop",  mid))
        self.q.put(("monitor_stopped",  mid))


# ── MainPanel ─────────────────────────────────────────────────────────────────

class MainPanel(tk.Frame):
    def __init__(self, parent, models_ready_event, on_rescan, **kw):
        super().__init__(parent, **kw)
        self._models_ready = models_ready_event
        self._on_rescan    = on_rescan
        self.q             = queue.Queue()
        self.monitors      = {}
        self.cards         = {}
        self._timers       = {}
        self.yes_n         = 0
        self._live_texts   = {}
        self._typewriter   = {}
        self._live_placeholder = None
        self._det_empty    = None
        self._build()
        self._process_queue()
        self._tick_timers()

    def launch(self, mics):
        for mic in mics:
            db_mic = save_microphone(
                device_id=mic["id"], name=mic["name"])
            mic["db_id"] = db_mic["id"]
            self._add_card(mic)
            mid = mic["db_id"]
            mon = MicMonitor(
                mic          = {"id": mid,
                                "device_id": mic["id"],
                                "name": mic["name"]},
                ui_queue     = self.q,
                models_ready = self._models_ready,
            )
            self.monitors[mid] = mon
            mon.start(on_level=lambda lvl, _m=mid:
                self.cards[_m].push_level(lvl)
                if _m in self.cards else None)

    def _build(self):
        self.configure(bg=C["bg"])

        # ── Header ────────────────────────────────────────────────────────────
        hdr = tk.Frame(self, bg=C["nav"])
        hdr.pack(fill="x")

        lh = tk.Frame(hdr, bg=C["nav"])
        lh.pack(side="left", padx=20, pady=12)
        tk.Label(lh, text="Bully Detector",
                 bg=C["nav"], fg=C["text"],
                 font=(FH, 15, "bold")).pack(anchor="w")
        tk.Label(lh, text="Real-time speech safety detection",
                 bg=C["nav"], fg=C["muted"],
                 font=(FB, 9)).pack(anchor="w")

        rh = tk.Frame(hdr, bg=C["nav"])
        rh.pack(side="right", padx=20)
        tk.Button(rh, text="Rescan",
                  bg=C["card2"], fg=C["text"],
                  font=(FB, 9), relief="flat",
                  padx=14, pady=7, cursor="hand2",
                  activebackground=C["border"],
                  command=self._on_rescan
                  ).pack(side="right", padx=(8,0))
        self.live_lbl = tk.Label(rh, text="LIVE",
                                 bg=C["nav"], fg=C["red"],
                                 font=(FB, 10, "bold"))
        self.live_lbl.pack(side="right")
        tk.Label(rh, text="🔴 ",
                 bg=C["nav"], fg=C["red"],
                 font=(FB, 10)).pack(side="right")

        tk.Frame(self, bg=C["border"], height=1).pack(fill="x")

        # ── Mic cards ─────────────────────────────────────────────────────────
        mic_sec = tk.Frame(self, bg=C["bg"])
        mic_sec.pack(fill="x", padx=16, pady=(14,0))

        tk.Label(mic_sec, text="AUDIO SOURCES",
                 bg=C["bg"], fg=C["muted"],
                 font=(FB, 8, "bold")).pack(anchor="w", pady=(0,8))

        self.mic_row = tk.Frame(mic_sec, bg=C["bg"])
        self.mic_row.pack(fill="x")
        for i in range(3):
            self.mic_row.columnconfigure(i, weight=1, uniform="mic")

        self.slots = []
        for i in range(3):
            slot = tk.Frame(self.mic_row, bg=C["panel"],
                            highlightthickness=1,
                            highlightbackground=C["border"],
                            height=155)
            slot.grid(row=0, column=i,
                      padx=(0 if i == 0 else 6, 0), sticky="nsew")
            slot.grid_propagate(False)
            tk.Label(slot, text=f"Slot {i+1}",
                     bg=C["panel"], fg=C["border"],
                     font=(FB, 9)).pack(expand=True)
            self.slots.append(slot)

        tk.Frame(self, bg=C["border"], height=1).pack(
            fill="x", padx=16, pady=(14,0))

        # ── Bottom labels ─────────────────────────────────────────────────────
        bot_lbl = tk.Frame(self, bg=C["bg"])
        bot_lbl.pack(fill="x", padx=16, pady=(10,4))
        tk.Label(bot_lbl, text="LIVE TRANSCRIPT",
                 bg=C["bg"], fg=C["muted"],
                 font=(FB, 8, "bold")).pack(side="left")
        tk.Label(bot_lbl, text="BULLY DETECTION",
                 bg=C["bg"], fg=C["muted"],
                 font=(FB, 8, "bold")).pack(side="right")

        # ── Bottom panels ─────────────────────────────────────────────────────
        bot = tk.Frame(self, bg=C["bg"])
        bot.pack(fill="both", expand=True, padx=16, pady=(0,16))
        bot.columnconfigure(0, weight=1)
        bot.columnconfigure(1, weight=1)
        bot.rowconfigure(0, weight=1)

        # LEFT: Live transcript
        lp = tk.Frame(bot, bg=C["panel"],
                      highlightthickness=1,
                      highlightbackground=C["border"])
        lp.grid(row=0, column=0, sticky="nsew", padx=(0,6))

        lp_vsb = tk.Scrollbar(lp, bg=C["border"],
                               troughcolor=C["panel"],
                               relief="flat", width=6)
        lp_vsb.pack(side="right", fill="y")
        lp_cv = tk.Canvas(lp, bg=C["panel"],
                           highlightthickness=0,
                           yscrollcommand=lp_vsb.set)
        lp_cv.pack(side="left", fill="both", expand=True)
        lp_vsb.config(command=lp_cv.yview)

        self.live_panel = tk.Frame(lp_cv, bg=C["panel"])
        lp_win = lp_cv.create_window(
            (0, 0), window=self.live_panel, anchor="nw")
        self.live_panel.bind("<Configure>",
            lambda e: lp_cv.configure(
                scrollregion=lp_cv.bbox("all")))
        lp_cv.bind("<Configure>",
            lambda e: lp_cv.itemconfig(lp_win, width=e.width))
        tk.Frame(self.live_panel, bg=C["panel"], height=10).pack()

        self._live_placeholder = tk.Label(
            self.live_panel,
            text="Live speech will appear here...",
            bg=C["panel"], fg=C["muted"],
            font=(FB, 11), justify="center")
        self._live_placeholder.pack(expand=True, pady=30)

        # RIGHT: Bully detection
        rp = tk.Frame(bot, bg=C["panel"],
                      highlightthickness=1,
                      highlightbackground=C["border"])
        rp.grid(row=0, column=1, sticky="nsew", padx=(6,0))

        det_hdr = tk.Frame(rp, bg=C["panel"])
        det_hdr.pack(fill="x", padx=14, pady=(10,0))
        tk.Label(det_hdr, text="Bullying Alerts",
                 bg=C["panel"], fg=C["muted"],
                 font=(FB, 9, "bold")).pack(side="left")
        self.alert_count = tk.Label(det_hdr, text="0 alerts",
                                    bg=C["panel"], fg=C["red"],
                                    font=(FB, 9, "bold"))
        self.alert_count.pack(side="right")

        tk.Frame(rp, bg=C["border"], height=1).pack(
            fill="x", pady=(8,0))

        det_wrap = tk.Frame(rp, bg=C["panel"])
        det_wrap.pack(fill="both", expand=True)

        det_vsb = tk.Scrollbar(det_wrap, bg=C["card2"],
                                troughcolor=C["panel"],
                                activebackground=C["muted"],
                                relief="flat", width=10)
        det_vsb.pack(side="right", fill="y", pady=2)
        self.det_cv = tk.Canvas(det_wrap, bg=C["panel"],
                                highlightthickness=0,
                                yscrollcommand=det_vsb.set)
        self.det_cv.pack(side="left", fill="both", expand=True)
        det_vsb.config(command=self.det_cv.yview)

        self.det_frame = tk.Frame(self.det_cv, bg=C["panel"])
        self._dwin = self.det_cv.create_window(
            (0, 0), window=self.det_frame, anchor="nw")
        self.det_frame.bind("<Configure>",
            lambda e: self.det_cv.configure(
                scrollregion=self.det_cv.bbox("all")))
        self.det_cv.bind("<Configure>",
            lambda e: self.det_cv.itemconfig(
                self._dwin, width=e.width))
        self.det_cv.bind("<MouseWheel>",
            lambda e: self.det_cv.yview_scroll(
                int(-1*(e.delta/120)), "units"))
        self.det_frame.bind("<MouseWheel>",
            lambda e: self.det_cv.yview_scroll(
                int(-1*(e.delta/120)), "units"))

        self._det_empty = tk.Label(
            self.det_frame,
            text="No alerts yet.\nMonitoring in progress...",
            bg=C["panel"], fg=C["muted"],
            font=(FB, 10), justify="center")
        self._det_empty.pack(expand=True, pady=40)

        # ── Status bar ────────────────────────────────────────────────────────
        tk.Frame(self, bg=C["border"], height=1).pack(fill="x")
        sb = tk.Frame(self, bg=C["nav"], height=32)
        sb.pack(fill="x")
        sb.pack_propagate(False)
        self.env_lbl = tk.Label(sb,
                                text="STATUS:  Environment Safe",
                                bg=C["nav"], fg=C["green"],
                                font=(FB, 9, "bold"))
        self.env_lbl.pack(side="left", padx=16)

    # ── Add card ──────────────────────────────────────────────────────────────
    def _add_card(self, mic):
        slot_idx = len(self.cards)
        if slot_idx >= 3:
            return
        slot = self.slots[slot_idx]
        for w in slot.winfo_children():
            w.destroy()

        mid = mic["db_id"]
        card = MicCard(
            slot,
            mic      = {"id": mid, "name": mic["name"]},
            on_stop  = self._stop_monitor,
            on_start = self._restart_monitor,
        )
        card.pack(fill="both", expand=True)
        self.cards[mid] = card
        slot.configure(highlightbackground=C["green"])
        self._ensure_live_widget(mid, mic["name"])

    # ── Live transcript ───────────────────────────────────────────────────────
    def _ensure_live_widget(self, mid, name):
        if self._live_placeholder and self._live_placeholder.winfo_exists():
            self._live_placeholder.destroy()
            self._live_placeholder = None

        row = tk.Frame(self.live_panel, bg=C["panel"])
        row.pack(fill="x", padx=14, pady=(8,8))

        mic_row = tk.Frame(row, bg=C["panel"])
        mic_row.pack(fill="x", pady=(0,6))

        pulse_cv = tk.Canvas(mic_row, width=10, height=10,
                             bg=C["panel"], highlightthickness=0)
        pulse_cv.pack(side="left", padx=(0,6))
        pulse_cv.create_oval(1,1,9,9,
                             fill=C["green"], outline="", tags="dot")

        icon = "🎥" if any(x in name.lower()
                           for x in ["webcam","logitech","camera"]) else "🎙"
        tk.Label(mic_row, text=f"{icon}  {name[:30]}",
                 bg=C["panel"], fg=C["muted"],
                 font=(FB, 9, "bold")).pack(side="left")

        bubble = tk.Frame(row, bg=C["card2"],
                          highlightthickness=2,
                          highlightbackground=C["border"],
                          height=160)
        bubble.pack(fill="x")
        bubble.pack_propagate(False)

        status_row = tk.Frame(bubble, bg=C["card2"])
        status_row.pack(fill="x", padx=10, pady=(6,0))
        chip = tk.Label(status_row, text="Listening",
                        bg=C["card2"], fg=C["green"],
                        font=(FB, 8))
        chip.pack(side="left")

        lbl = tk.Label(bubble, text="",
                       bg=C["card2"], fg=C["text"],
                       font=(FB, 16, "bold"),
                       wraplength=500, justify="left",
                       padx=10, pady=4, anchor="w")
        lbl.pack(fill="x", anchor="w", expand=True)

        self._live_texts[mid] = {"lbl": lbl, "after_id": None}
        self._typewriter[mid] = {
            "words":    [],
            "idx":      0,
            "after_id": None,
            "clear_id": None,
            "lbl":      lbl,
            "bubble":   bubble,
            "chip":     chip,
            "pulse_cv": pulse_cv,
            "phase":    0,
        }
        self._tick_live_pulse(mid)

    def _tick_live_pulse(self, mid):
        if mid not in self._typewriter:
            return
        tw = self._typewriter[mid]
        cv = tw.get("pulse_cv")
        if not cv or not cv.winfo_exists():
            return
        phase = tw["phase"]
        alpha = 0.4 + 0.6 * abs(math.sin(phase * 0.15))
        col   = _blend(C["green"], C["panel"], alpha)
        cv.delete("dot")
        cv.create_oval(1, 1, 9, 9, fill=col, outline="", tags="dot")
        tw["phase"] = phase + 1
        self.after(80, lambda m=mid: self._tick_live_pulse(m))

    def _set_bubble_state(self, mid, state):
        if mid not in self._typewriter:
            return
        tw     = self._typewriter[mid]
        chip   = tw.get("chip")
        bubble = tw.get("bubble")
        if not chip or not chip.winfo_exists():
            return
        if state == "listening":
            chip.config(text="Listening",  fg=C["green"])
            if bubble: bubble.config(highlightbackground=C["border"])
        elif state == "speaking":
            chip.config(text="Speaking",   fg=C["blue"])
            if bubble: bubble.config(highlightbackground=C["blue"])
        elif state == "analysing":
            chip.config(text="Analysing",  fg=C["yellow"])
            if bubble: bubble.config(highlightbackground=C["yellow"])
        elif state == "alert":
            chip.config(text="Bullying!",  fg=C["red"])
            if bubble: bubble.config(highlightbackground=C["red"])
        elif state == "silent":
            chip.config(text="Silence",    fg=C["muted"])
            if bubble: bubble.config(highlightbackground=C["border"])

    # ── Stop / Restart ────────────────────────────────────────────────────────
    def _stop_monitor(self, mic_id):
        if mic_id in self.monitors:
            self.monitors[mic_id].stop_now()
        if mic_id in self.cards:
            self.cards[mic_id].set_running(False)
        self._timers.pop(mic_id, None)

    def _restart_monitor(self, mic_id):
        if mic_id not in self.monitors:
            return
        mic_info = self.monitors[mic_id].mic

        mon = MicMonitor(
            mic          = mic_info,
            ui_queue     = self.q,
            models_ready = self._models_ready,
        )
        self.monitors[mic_id] = mon
        mon.start(on_level=lambda lvl, _m=mic_id:
            self.cards[_m].push_level(lvl)
            if _m in self.cards else None)

        if mic_id in self.cards:
            self.cards[mic_id].set_running(True)

    # ── Queue ─────────────────────────────────────────────────────────────────
    def _process_queue(self):
        try:
            while True:
                kind, data = self.q.get_nowait()

                if kind == "card_status":
                    mid, txt = data
                    if mid in self.cards:
                        self.cards[mid].set_status(txt)
                    t = txt.upper()
                    if "RECORD" in t or "LISTEN" in t:
                        self._set_bubble_state(mid, "listening")
                    elif "TRANSCRIB" in t or "PROCESS" in t:
                        self._set_bubble_state(mid, "speaking")
                    elif "ANALYS" in t:
                        self._set_bubble_state(mid, "analysing")
                    elif "ALERT" in t:
                        self._set_bubble_state(mid, "alert")
                    elif "SILENT" in t:
                        self._set_bubble_state(mid, "silent")

                elif kind == "card_timer_start":
                    mid, total = data
                    self._timers[mid] = (time.time(), total)

                elif kind == "card_timer_stop":
                    self._timers.pop(data, None)
                    if data in self.cards:
                        self.cards[data].timer_lbl.config(text="")

                elif kind == "live_text":
                    mid, tx = data
                    self._update_live(mid, tx)

                elif kind == "bully_alert":
                    self._add_alert(data)

                elif kind == "monitor_stopped":
                    mid = data
                    if mid in self.cards:
                        self.cards[mid].set_running(False)

        except queue.Empty:
            pass
        self.after(40, self._process_queue)

    def _tick_timers(self):
        now = time.time()
        for mid, (start, total) in list(self._timers.items()):
            if mid in self.cards:
                self.cards[mid].set_timer(now-start, total)
        self.after(300, self._tick_timers)

    # ── Typewriter ────────────────────────────────────────────────────────────
    def _update_live(self, mid, text):
        if mid not in self._typewriter:
            return
        tw = self._typewriter[mid]

        if tw["clear_id"]:
            try: self.after_cancel(tw["clear_id"])
            except: pass
            tw["clear_id"] = None

        if not text or not text.strip():
            if not tw["after_id"]:
                self._set_tw_text(mid, "")
            return

        new_words     = text.strip().split()
        current_count = tw["idx"]

        try: tw["lbl"].config(fg=C["text"])
        except: pass

        if len(new_words) > current_count:
            tw["words"] = new_words
            if not tw["after_id"]:
                self._tw_tick(mid)
        else:
            if tw["after_id"]:
                try: self.after_cancel(tw["after_id"])
                except: pass
            tw["words"] = new_words
            tw["idx"]   = 0
            self._set_tw_text(mid, "")
            self._tw_tick(mid)

    def _tw_tick(self, mid):
        if mid not in self._typewriter:
            return
        tw = self._typewriter[mid]

        if tw["idx"] >= len(tw["words"]):
            tw["after_id"] = None
            try:
                cur = tw["lbl"].cget("text")
                if cur.endswith(" \u258c"):
                    tw["lbl"].config(text=cur[:-2])
            except: pass
            self._set_bubble_state(mid, "listening")
            tw["clear_id"] = self.after(
                8000, lambda m=mid: self._clear_live(m))
            return

        if tw["idx"] == 0:
            self._set_bubble_state(mid, "speaking")

        shown = " ".join(tw["words"][:tw["idx"]+1])
        self._set_tw_text(mid, shown + " \u258c")
        tw["idx"] += 1
        tw["after_id"] = self.after(
            60, lambda m=mid: self._tw_tick(m))

    def _clear_live(self, mid):
        if mid not in self._typewriter:
            return
        tw = self._typewriter[mid]
        tw["words"]    = []
        tw["idx"]      = 0
        tw["after_id"] = None
        tw["clear_id"] = None
        self._set_tw_text(mid, "")
        self._set_bubble_state(mid, "listening")

    def _set_tw_text(self, mid, text):
        if mid not in self._typewriter:
            return
        lbl = self._typewriter[mid]["lbl"]
        try:
            if not lbl.winfo_exists():
                return
            lbl.config(text=text,
                       fg=C["text"] if text else C["muted"])
        except Exception:
            pass

    # ── Alert card ────────────────────────────────────────────────────────────
    def _add_alert(self, data):
        name       = data["name"]
        transcript = data["transcript"]
        scores     = data["scores"]
        ts         = data["time"]
        certainty  = data.get("certainty","High")

        self.yes_n += 1
        self.alert_count.config(
            text=f"{self.yes_n} alert{'s' if self.yes_n!=1 else ''}")

        self.env_lbl.config(
            text="STATUS:  Bullying Detected!",
            fg=C["red"])
        self.after(5000, lambda: self.env_lbl.config(
            text="STATUS:  Environment Safe",
            fg=C["green"]))

        if self._det_empty and self._det_empty.winfo_exists():
            self._det_empty.destroy()
            self._det_empty = None

        pct = int(scores.get("toxic", 0) * 100)

        card = tk.Frame(self.det_frame, bg="#1A0808",
                        highlightthickness=1,
                        highlightbackground=C["red"])
        card.pack(fill="x", padx=8, pady=(0,8))

        hf = tk.Frame(card, bg="#1A0808")
        hf.pack(fill="x", padx=12, pady=(10,4))
        tk.Label(hf, text="BULLYING DETECTED",
                 bg="#1A0808", fg=C["red"],
                 font=(FH, 11, "bold")).pack(side="left")
        tk.Label(hf, text=ts,
                 bg="#1A0808", fg=C["muted"],
                 font=(FM, 9)).pack(side="right")

        tk.Label(card, text=f"  {name}",
                 bg="#1A0808", fg=C["muted"],
                 font=(FB, 9)).pack(anchor="w", padx=12)

        tx_box = tk.Frame(card, bg="#2A1010")
        tx_box.pack(fill="x", padx=12, pady=(6,6))
        tk.Label(tx_box,
                 text=f'"{transcript}"',
                 bg="#2A1010", fg="#FFFFFF",
                 font=(FB, 12),
                 wraplength=400, justify="left",
                 pady=10, padx=10).pack(fill="x")

        ff = tk.Frame(card, bg="#1A0808")
        ff.pack(fill="x", padx=12, pady=(0,10))

        cert_col = (C["red"]    if certainty=="High"   else
                    C["yellow"] if certainty=="Medium" else
                    C["muted"])
        tk.Label(ff,
                 text=f"Certainty: {certainty}  |  Toxic: {pct}%",
                 bg="#1A0808", fg=cert_col,
                 font=(FB, 10, "bold")).pack(side="left")

        tk.Button(ff, text="Save Evidence",
                  bg=C["card2"], fg=C["text"],
                  font=(FB, 9), relief="flat",
                  padx=10, pady=4, cursor="hand2",
                  activebackground=C["border"],
                  command=lambda t=transcript, s=ts, m=name:
                      self._save_evidence(t, s, m)
                  ).pack(side="right")

        tk.Frame(card, bg=C["red"], height=2).pack(fill="x")

        def _bind_mw(w):
            w.bind("<MouseWheel>",
                lambda e: self.det_cv.yview_scroll(
                    int(-1*(e.delta/120)), "units"))
            for ch in w.winfo_children():
                _bind_mw(ch)
        card.after(50, lambda c=card: _bind_mw(c))

        kids = list(self.det_frame.winfo_children())
        if len(kids) > 30:
            kids[0].destroy()

        self.det_cv.after(60,
            lambda: self.det_cv.yview_moveto(1.0))

    def _save_evidence(self, transcript, timestamp, mic_name):
        try:
            os.makedirs(RECORDINGS_DIR, exist_ok=True)
            safe_ts = timestamp.replace(":", "-")
            path = filedialog.asksaveasfilename(
                defaultextension=".txt",
                filetypes=[("Text files","*.txt"),("All","*.*")],
                initialfile=f"evidence_{safe_ts}.txt",
                title="Save Evidence")
            if path:
                with open(path,"w",encoding="utf-8") as f:
                    f.write("BULLY DETECTOR - EVIDENCE LOG\n")
                    f.write("="*40+"\n")
                    f.write(f"Time:       {timestamp}\n")
                    f.write(f"Microphone: {mic_name}\n")
                    f.write("="*40+"\n\n")
                    f.write(f"TRANSCRIPT:\n{transcript}\n")
        except Exception as e:
            print(f"[Save] {e}")


def _blend(c1, c2, a):
    r1,g1,b1=int(c1[1:3],16),int(c1[3:5],16),int(c1[5:7],16)
    r2,g2,b2=int(c2[1:3],16),int(c2[3:5],16),int(c2[5:7],16)
    return "#{:02x}{:02x}{:02x}".format(
        int(r1*a+r2*(1-a)),
        int(g1*a+g2*(1-a)),
        int(b1*a+b2*(1-a)))