"""
panel_scan.py - Scan & Select microphones. Matches panel_main.py style.
"""
import tkinter as tk
import math
import threading
from theme import C
from recorder import get_verified_devices

FH = "Segoe UI"
FB = "Segoe UI"
FM = "Segoe UI Mono"


class ScanPanel(tk.Frame):
    def __init__(self, parent, on_proceed, **kw):
        super().__init__(parent, **kw)
        self._on_proceed  = on_proceed
        self._devices     = []
        self._selected    = {}
        self._cards       = {}
        self._radar_angle = 0
        self._radar_on    = False
        self._build()

    def apply_theme(self):
        for w in self.winfo_children():
            w.destroy()
        self._build()
        if self._devices:
            self._render_devices()

    def _build(self):
        self.configure(bg=C["bg"])

        # ── Header — same as panel_main ───────────────────────────────────────
        hdr = tk.Frame(self, bg=C["nav"])
        hdr.pack(fill="x")
        lh = tk.Frame(hdr, bg=C["nav"])
        lh.pack(side="left", padx=20, pady=12)
        tk.Label(lh, text="Bully Detector",
                 bg=C["nav"], fg=C["text"],
                 font=(FH, 13, "bold")).pack(anchor="w")
        tk.Label(lh, text="Scan & select your microphones",
                 bg=C["nav"], fg=C["muted"],
                 font=(FB, 9)).pack(anchor="w")
        tk.Frame(self, bg=C["border"], height=1).pack(fill="x")

        # ── Body ──────────────────────────────────────────────────────────────
        body = tk.Frame(self, bg=C["bg"])
        body.pack(fill="both", expand=True, padx=32, pady=20)

        # Left — radar + scan button
        left = tk.Frame(body, bg=C["bg"])
        left.pack(side="left", fill="y", padx=(0, 32))

        self.radar = tk.Canvas(left, width=200, height=200,
                               bg=C["bg"], highlightthickness=0)
        self.radar.pack(pady=(0, 16))
        self._draw_radar_base()
        self._tick_radar()

        # Scan button — matches panel_main card button style
        self.btn_scan = tk.Button(
            left,
            text="Scan Microphones",
            bg=C["green"], fg=C["bg"],
            font=(FH, 10, "bold"),
            relief="flat",
            padx=20, pady=10,
            cursor="hand2",
            activebackground=C["green_dim"],
            activeforeground=C["bg"],
            command=self._do_scan,
        )
        self.btn_scan.pack(fill="x")

        self.scan_lbl = tk.Label(left, text="",
                                 bg=C["bg"], fg=C["muted"],
                                 font=(FB, 8),
                                 wraplength=200, justify="left")
        self.scan_lbl.pack(pady=(8, 0), anchor="w")

        # Divider
        tk.Frame(body, bg=C["border"], width=1).pack(side="left", fill="y")

        # Right — device grid
        right = tk.Frame(body, bg=C["bg"])
        right.pack(side="left", fill="both", expand=True, padx=(24, 0))

        # Label matching panel_main section labels
        top_row = tk.Frame(right, bg=C["bg"])
        top_row.pack(fill="x", pady=(0, 12))
        tk.Label(top_row, text="AVAILABLE MICROPHONES",
                 bg=C["bg"], fg=C["muted"],
                 font=(FB, 8, "bold")).pack(side="left")
        tk.Label(top_row, text="Select up to 3",
                 bg=C["bg"], fg=C["muted"],
                 font=(FB, 8)).pack(side="right")

        # Scrollable grid
        grid_wrap = tk.Frame(right, bg=C["bg"])
        grid_wrap.pack(fill="both", expand=True)

        vsb = tk.Scrollbar(grid_wrap, bg=C["border"],
                           troughcolor=C["bg"], relief="flat", width=6)
        vsb.pack(side="right", fill="y")

        self._grid_cv = tk.Canvas(grid_wrap, bg=C["bg"],
                                  highlightthickness=0,
                                  yscrollcommand=vsb.set)
        self._grid_cv.pack(side="left", fill="both", expand=True)
        vsb.config(command=self._grid_cv.yview)

        self.grid_inner = tk.Frame(self._grid_cv, bg=C["bg"])
        self._gwin = self._grid_cv.create_window(
            (0, 0), window=self.grid_inner, anchor="nw")

        self.grid_inner.bind("<Configure>",
            lambda e: self._grid_cv.configure(
                scrollregion=self._grid_cv.bbox("all")))
        self._grid_cv.bind("<Configure>",
            lambda e: self._grid_cv.itemconfig(self._gwin, width=e.width))
        self._grid_cv.bind("<MouseWheel>",
            lambda e: self._grid_cv.yview_scroll(int(-1*(e.delta/120)), "units"))
        self.grid_inner.bind("<MouseWheel>",
            lambda e: self._grid_cv.yview_scroll(int(-1*(e.delta/120)), "units"))

        self.empty_lbl = tk.Label(
            self.grid_inner,
            text="Click Scan Microphones to detect available devices",
            bg=C["bg"], fg=C["muted"],
            font=(FB, 10))
        self.empty_lbl.pack(pady=40)

        # ── Bottom bar — same as panel_main status bar ────────────────────────
        tk.Frame(self, bg=C["border"], height=1).pack(fill="x")
        bot = tk.Frame(self, bg=C["nav"], height=48)
        bot.pack(fill="x")
        bot.pack_propagate(False)

        self.sel_lbl = tk.Label(bot,
                                text="No microphones selected",
                                bg=C["nav"], fg=C["muted"],
                                font=(FB, 9))
        self.sel_lbl.pack(side="left", padx=16)

        self.btn_proceed = tk.Button(
            bot,
            text="Proceed to Detection",
            bg=C["green"], fg=C["bg"],
            font=(FH, 10, "bold"),
            relief="flat",
            padx=24, pady=8,
            cursor="hand2",
            state="disabled",
            activebackground=C["green_dim"],
            activeforeground=C["bg"],
            command=self._do_proceed,
        )
        self.btn_proceed.pack(side="right", padx=16, pady=8)

    # ── Radar ─────────────────────────────────────────────────────────────────
    def _draw_radar_base(self):
        c = self.radar; cx = cy = 100
        c.delete("all")
        for r in [90, 65, 40, 16]:
            c.create_oval(cx-r, cy-r, cx+r, cy+r,
                          outline=C["border"], width=1)
        c.create_line(cx, cy-90, cx, cy+90, fill=C["border"])
        c.create_line(cx-90, cy, cx+90, cy, fill=C["border"])
        c.create_oval(cx-4, cy-4, cx+4, cy+4,
                      fill=C["green"], outline="")

    def _tick_radar(self):
        if not self.winfo_exists():
            return
        if self._radar_on:
            c = self.radar; cx = cy = 100
            c.delete("sweep")
            a = math.radians(self._radar_angle)
            for i, alpha in enumerate([0.5, 0.25, 0.08]):
                off = math.radians(self._radar_angle - i * 12)
                xe = cx + 90*math.sin(off)
                ye = cy - 90*math.cos(off)
                col = _blend(C["green"], C["bg"], alpha)
                c.create_line(cx, cy, xe, ye, fill=col,
                              width=max(1, 3-i), tags="sweep")
            xe = cx + 90*math.sin(a)
            ye = cy - 90*math.cos(a)
            c.create_line(cx, cy, xe, ye,
                          fill=C["green"], width=2, tags="sweep")
            self._radar_angle = (self._radar_angle + 4) % 360
        self.after(30, self._tick_radar)

    def _add_blip(self, idx, total, name):
        c = self.radar; cx = cy = 100
        a = (idx / max(total, 1)) * 2 * math.pi - math.pi/2
        r = 25 + (idx % 3) * 24
        x = cx + r * math.cos(a)
        y = cy + r * math.sin(a)
        c.create_oval(x-4, y-4, x+4, y+4,
                      fill=C["green"], outline="", tags="blip")
        c.create_text(x+7, y, text=name[:10],
                      fill=C["green"], font=(FB, 6),
                      anchor="w", tags="blip")

    # ── Scan ──────────────────────────────────────────────────────────────────
    def _do_scan(self):
        self.btn_scan.config(state="disabled",
                             text="Scanning…",
                             bg=C["border"], fg=C["muted"])
        self.scan_lbl.config(text="Testing each microphone — please wait…",
                             fg=C["yellow"])
        self.radar.delete("blip")
        self._radar_on = True

        for w in self.grid_inner.winfo_children():
            w.destroy()
        self.empty_lbl = tk.Label(
            self.grid_inner,
            text="Testing microphones…",
            bg=C["bg"], fg=C["yellow"], font=(FB, 10))
        self.empty_lbl.pack(pady=40)

        self._selected.clear()
        self._cards.clear()
        self._update_proceed()

        def _t():
            devs = get_verified_devices()
            self.after(0, lambda: self._on_scan_done(devs))

        threading.Thread(target=_t, daemon=True).start()

    def _on_scan_done(self, devs):
        self._radar_on = False
        self._devices  = devs

        self.btn_scan.config(state="normal",
                             text="Scan Microphones",
                             bg=C["green"], fg=C["bg"])

        if not devs:
            self.scan_lbl.config(
                text="No working microphones found.",
                fg=C["red"])
        else:
            self.scan_lbl.config(
                text=f"Found {len(devs)} working microphone(s)",
                fg=C["green"])

        for i, d in enumerate(devs):
            self._add_blip(i, len(devs), d["name"])

        self._render_devices()

    def _render_devices(self):
        for w in self.grid_inner.winfo_children():
            w.destroy()
        self._cards.clear()

        if not self._devices:
            tk.Label(self.grid_inner,
                     text="No working microphones found.",
                     bg=C["bg"], fg=C["muted"],
                     font=(FB, 10)).pack(pady=40)
            return

        COLS = 3
        row_frame = None
        for i, dev in enumerate(self._devices):
            if i % COLS == 0:
                row_frame = tk.Frame(self.grid_inner, bg=C["bg"])
                row_frame.pack(fill="x", pady=4)
            card = self._make_card(row_frame, dev, dev["id"] in self._selected)
            self._cards[dev["id"]] = card

    def _make_card(self, parent, dev, selected):
        border = C["green"] if selected else C["border"]
        card = tk.Frame(parent, bg=C["panel"],
                        highlightthickness=1,
                        highlightbackground=border,
                        width=260, height=120)
        card.pack(side="left", padx=4, expand=True, fill="x")
        card.pack_propagate(False)

        # Header
        hdr = tk.Frame(card, bg=C["card2"])
        hdr.pack(fill="x")

        icon = "🎥" if any(x in dev["name"].lower()
                           for x in ["webcam","logitech","camera"]) else "🎙"
        tk.Label(hdr, text=icon,
                 bg=C["card2"],
                 font=("Segoe UI Emoji", 14)).pack(side="left", padx=(10,6), pady=6)

        info = tk.Frame(hdr, bg=C["card2"])
        info.pack(side="left", fill="x", expand=True, pady=6)
        tk.Label(info, text=dev["name"][:40],
                 bg=C["card2"], fg=C["text"],
                 font=(FH, 9, "bold"),
                 wraplength=200, justify="left").pack(anchor="w")
        tk.Label(info, text=f"{dev['rate']}Hz",
                 bg=C["card2"], fg=C["muted"],
                 font=(FM, 7)).pack(anchor="w")

        tk.Frame(card, bg=C["border"], height=1).pack(fill="x")

        # Select button — matches mic card STOP button style
        if selected:
            tk.Label(card, text="Selected",
                     bg=C["green_dim"], fg="white",
                     font=(FB, 8, "bold"),
                     padx=10, pady=5).pack(
                     anchor="e", padx=10, pady=(8,0))
        else:
            tk.Button(
                card,
                text="Select",
                bg=C["panel"], fg=C["green"],
                font=(FB, 8, "bold"),
                relief="solid", bd=1,
                highlightbackground=C["green"],
                padx=10, pady=4,
                cursor="hand2",
                activebackground=C["green_dim"],
                activeforeground="white",
                command=lambda d=dev: self._toggle(d),
            ).pack(anchor="e", padx=10, pady=(8,0))

        return card

    def _toggle(self, dev):
        did = dev["id"]
        if did in self._selected:
            return
        if len(self._selected) >= 3:
            self.scan_lbl.config(
                text="Maximum 3 microphones selected",
                fg=C["yellow"])
            return

        self._selected[did] = dev
        card = self._cards.get(did)
        if card:
            for w in card.winfo_children():
                w.destroy()
            self._make_card(card.master, dev, True)
            self._cards[did].destroy()
            new = self._make_card(card.master, dev, True)
            self._cards[did] = new
        self._render_devices()
        self._update_proceed()

    def _update_proceed(self):
        n = len(self._selected)
        if n == 0:
            self.sel_lbl.config(text="No microphones selected",
                                fg=C["muted"])
            self.btn_proceed.config(state="disabled",
                                    bg=C["border"], fg=C["muted"])
        else:
            names = ", ".join(d["name"][:18]
                              for d in self._selected.values())
            self.sel_lbl.config(
                text=f"Selected {n}/3:  {names}",
                fg=C["green"])
            self.btn_proceed.config(state="normal",
                                    bg=C["green"], fg=C["bg"])

    def _do_proceed(self):
        if self._selected:
            self._on_proceed(list(self._selected.values()))


def _blend(c1, c2, a):
    r1,g1,b1 = int(c1[1:3],16),int(c1[3:5],16),int(c1[5:7],16)
    r2,g2,b2 = int(c2[1:3],16),int(c2[3:5],16),int(c2[5:7],16)
    return "#{:02x}{:02x}{:02x}".format(
        int(r1*a+r2*(1-a)),
        int(g1*a+g2*(1-a)),
        int(b1*a+b2*(1-a)))