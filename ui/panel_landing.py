"""
panel_landing.py - Clean landing page matching panel_main.py style.
"""
import tkinter as tk
from theme import C

FH = "Segoe UI"
FB = "Segoe UI"


class LandingPanel(tk.Frame):
    def __init__(self, parent, on_start, **kw):
        super().__init__(parent, **kw)
        self._on_start = on_start
        self._pulse_r  = 30
        self._grow     = True
        self._build()

    def apply_theme(self):
        for w in self.winfo_children():
            w.destroy()
        self._build()

    def _build(self):
        self.configure(bg=C["bg"])

        # ── Header ────────────────────────────────────────────────────────────
        hdr = tk.Frame(self, bg=C["nav"])
        hdr.pack(fill="x")
        tk.Label(hdr, text="Bully Detector",
                 bg=C["nav"], fg=C["text"],
                 font=(FH, 13, "bold")).pack(side="left", padx=20, pady=14)
        tk.Frame(self, bg=C["border"], height=1).pack(fill="x")

        # ── Center content ────────────────────────────────────────────────────
        center = tk.Frame(self, bg=C["bg"])
        center.pack(expand=True, fill="both")

        hero = tk.Frame(center, bg=C["bg"])
        hero.place(relx=0.5, rely=0.5, anchor="center")

        # Shield canvas
        self.cv = tk.Canvas(hero, width=120, height=120,
                            bg=C["bg"], highlightthickness=0)
        self.cv.pack(pady=(0, 28))
        self._draw_shield()
        self._tick()

        # Title
        tk.Label(hero,
                 text="Bully Speech Detection System",
                 bg=C["bg"], fg=C["text"],
                 font=(FH, 28, "bold")).pack()

        tk.Label(hero,
                 text="Real-time voice monitoring  ·  AI-powered detection  ·  Instant alerts",
                 bg=C["bg"], fg=C["muted"],
                 font=(FB, 11)).pack(pady=(8, 32))

        # Feature pills
        pills = tk.Frame(hero, bg=C["bg"])
        pills.pack(pady=(0, 36))

        for label, border, fg in [
            ("Whisper ASR",     C["blue"],   C["blue"]),
            ("Toxic-BERT",      C["border"], C["muted"]),
            ("Live Transcript", C["border"], C["muted"]),
            ("MQTT + REST API", C["border"], C["muted"]),
        ]:
            pill = tk.Frame(pills, bg=C["panel"],
                            highlightthickness=1,
                            highlightbackground=border)
            pill.pack(side="left", padx=5)
            tk.Label(pill, text=label,
                     bg=C["panel"], fg=fg,
                     font=(FB, 9),
                     padx=14, pady=7).pack()

        # Start button
        tk.Button(
            hero,
            text="Start Detection System",
            bg=C["green"], fg=C["bg"],
            font=(FH, 13, "bold"),
            relief="flat",
            padx=44, pady=14,
            cursor="hand2",
            activebackground=C["green_dim"],
            activeforeground=C["bg"],
            command=self._on_start,
        ).pack()

        tk.Label(hero,
                 text="Scan and select microphones on the next screen",
                 bg=C["bg"], fg=C["muted"],
                 font=(FB, 9)).pack(pady=(10, 0))

        # ── Status bar ────────────────────────────────────────────────────────
        tk.Frame(self, bg=C["border"], height=1).pack(fill="x")
        sb = tk.Frame(self, bg=C["nav"], height=32)
        sb.pack(fill="x")
        sb.pack_propagate(False)
        tk.Label(sb,
                 text="Real-time Speech Safety Detection  —  2026",
                 bg=C["nav"], fg=C["muted"],
                 font=(FB, 8)).pack(side="left", padx=16)

    def _draw_shield(self):
        c  = self.cv
        cx = cy = 60
        c.delete("all")
        c.create_oval(8, 8, 112, 112,
                      outline=C["border"], width=1)
        pts = [cx, 14, cx+40, 28, cx+40, 64,
               cx, 102, cx-40, 64, cx-40, 28]
        c.create_polygon(pts, fill=C["panel"],
                         outline=C["green"], width=2, tags="shield")
        c.create_line(cx-15, cy+4, cx-3, cy+17,
                      cx+18, cy-12,
                      fill=C["green"], width=3, tags="shield")

    def _tick(self):
        if not self.winfo_exists():
            return
        c  = self.cv
        cx = cy = 60
        c.delete("pulse")
        r     = self._pulse_r
        alpha = max(0.04, 0.5 - (r - 28) / 55)
        col   = _blend(C["green"], C["bg"], alpha)
        c.create_oval(cx-r, cy-r, cx+r, cy+r,
                      outline=col, width=2, tags="pulse")
        c.tag_raise("shield")
        if self._grow:
            self._pulse_r += 1
            if self._pulse_r >= 58: self._grow = False
        else:
            self._pulse_r -= 1
            if self._pulse_r <= 28: self._grow = True
        self.after(35, self._tick)


def _blend(c1, c2, a):
    r1,g1,b1 = int(c1[1:3],16),int(c1[3:5],16),int(c1[5:7],16)
    r2,g2,b2 = int(c2[1:3],16),int(c2[3:5],16),int(c2[5:7],16)
    return "#{:02x}{:02x}{:02x}".format(
        int(r1*a+r2*(1-a)),
        int(g1*a+g2*(1-a)),
        int(b1*a+b2*(1-a)))