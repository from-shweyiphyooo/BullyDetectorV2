"""
BullyDetector V2 - Clean single-flow app.
Flow: Landing → Scan+Select → Main Detection (no back)
"""
import tkinter as tk
import threading
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import theme
from theme import C
from db     import init_db
from detector import preload_models

from ui.panel_landing import LandingPanel
from ui.panel_scan    import ScanPanel
from ui.panel_main    import MainPanel

F = "Courier New"


class App:
    def __init__(self, root: tk.Tk):
        self.root          = root
        self.models_ready  = threading.Event()
        self._current      = None

        init_db()

        # Start REST API server for teammate access
        try:
            from alert_server import start_server, set_status
            self._api_server = start_server()
            set_status("online")
        except Exception as e:
            print(f"[API] Could not start: {e}")

        # Connect to MQTT broker in background (optional)
        self._mqtt_disconnect = None
        threading.Thread(target=self._connect_mqtt, daemon=True).start()

        self._setup_window()
        self._build_chrome()

        # Preload models in background
        threading.Thread(target=self._load_models, daemon=True).start()

        # Start with landing
        self._show_landing()

    def _connect_mqtt(self):
        import time
        time.sleep(1)   # wait for chrome/status_lbl to be built
        try:
            import paho.mqtt.client as _test  # check installed
        except ImportError:
            print("[MQTT] paho-mqtt not installed — run: pip install paho-mqtt")
            self.root.after(0, lambda: self.status_lbl.config(
                text="MQTT: run 'pip install paho-mqtt' then restart",
                fg=C["yellow"]))
            return
        try:
            from mqtt_client import connect, disconnect
            self._mqtt_disconnect = disconnect
            success = connect()
            if success:
                import time as _t; _t.sleep(1)  # wait for on_connect callback
                self.root.after(0, lambda: self.status_lbl.config(
                    text="✓ Models ready  |  🟢 MQTT connected to localhost:1883",
                    fg=C["green"]))
            else:
                self.root.after(0, lambda: self.status_lbl.config(
                    text="MQTT: could not connect — is Mosquitto running?",
                    fg=C["yellow"]))
        except Exception as e:
            print(f"[MQTT] Error: {e}")
            self.root.after(0, lambda: self.status_lbl.config(
                text=f"MQTT error: {e}",
                fg=C["red"]))

    def _load_models(self):
        preload_models()
        self.models_ready.set()
        self.root.after(0, lambda: self.status_lbl.config(
            text="✓ Models ready — start monitoring",
            fg=C["green"]))

    # ── Window ────────────────────────────────────────────────────────────────
    def _setup_window(self):
        self.root.title("BullyDetector — Speech Detection System")
        self.root.configure(bg=C["bg"])
        self.root.geometry("1350x880")
        self.root.minsize(1000, 700)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _on_close(self):
        try:
            if hasattr(self, '_mqtt_disconnect') and self._mqtt_disconnect:
                self._mqtt_disconnect()
        except: pass
        self.root.destroy()

    # ── Chrome ────────────────────────────────────────────────────────────────
    def _build_chrome(self):
        # Header
        self.header = tk.Frame(self.root, bg=C["nav"], height=50)
        self.header.pack(fill="x")
        self.header.pack_propagate(False)

        tk.Label(self.header, text="🛡  Bully Detector",
                 bg=C["nav"], fg=C["text"],
                 font=("Segoe UI",13,"bold")).pack(side="left", padx=20)

        # Theme toggle
        self.theme_btn = tk.Button(
            self.header,
            text="☀  Light Mode",
            bg=C["nav"], fg=C["muted"],
            font=("Segoe UI",9), relief="flat",
            padx=12, pady=8,
            cursor="hand2",
            activebackground=C["border"],
            command=self._toggle_theme,
        )
        self.theme_btn.pack(side="right", padx=10)

        self.live_dot = tk.Label(self.header, text="⚫  Idle",
                                 bg=C["nav"], fg=C["muted"],
                                 font=("Segoe UI",9))
        self.live_dot.pack(side="right", padx=10)

        tk.Frame(self.root, bg=C["border"], height=1).pack(fill="x")

        # Page area
        self.page_area = tk.Frame(self.root, bg=C["bg"])
        self.page_area.pack(fill="both", expand=True)

        # Status bar
        tk.Frame(self.root, bg=C["border"], height=1).pack(fill="x")
        sb = tk.Frame(self.root, bg=C["nav"], height=26)
        sb.pack(fill="x")
        sb.pack_propagate(False)
        self.status_lbl = tk.Label(sb,
                                   text="Loading models in background…",
                                   bg=C["nav"], fg=C["yellow"], font=(F,7))
        self.status_lbl.pack(side="left", padx=12)

    # ── Theme toggle ──────────────────────────────────────────────────────────
    def _toggle_theme(self):
        if theme.is_dark():
            theme.set_mode("light")
            self.theme_btn.config(text="🌙 Dark Mode")
        else:
            theme.set_mode("dark")
            self.theme_btn.config(text="☀ Light Mode")
        self._apply_theme_to_chrome()
        if self._current:
            if hasattr(self._current, "apply_theme"):
                self._current.apply_theme()
            else:
                self._current.configure(bg=C["bg"])

    def _apply_theme_to_chrome(self):
        self.header.configure(bg=C["nav"])
        for w in self.header.winfo_children():
            if isinstance(w, (tk.Label, tk.Button)):
                w.configure(bg=C["nav"])
        self.live_dot.configure(bg=C["nav"])
        self.theme_btn.configure(bg=C["nav"])
        self.page_area.configure(bg=C["bg"])
        self.status_lbl.master.configure(bg=C["nav"])
        self.status_lbl.configure(bg=C["nav"])
        self.root.configure(bg=C["bg"])

    # ── Navigation ────────────────────────────────────────────────────────────
    def _clear_page(self):
        if self._current:
            self._current.destroy()
            self._current = None

    def _show_landing(self):
        self._clear_page()
        p = LandingPanel(self.page_area,
                         on_start=self._show_scan,
                         bg=C["bg"])
        p.place(relx=0, rely=0, relwidth=1, relheight=1)
        self._current = p
        # Auto-proceed to scan after 2 seconds
        self.root.after(2000, lambda: self._show_scan()
                        if self._current == p else None)

    def _show_scan(self):
        self._clear_page()
        p = ScanPanel(self.page_area,
                      on_proceed=self._show_main,
                      bg=C["bg"])
        p.place(relx=0, rely=0, relwidth=1, relheight=1)
        self._current = p

    def _show_main(self, mics: list):
        """Transition to main detection panel — no going back."""
        self._clear_page()
        p = MainPanel(self.page_area,
                      models_ready_event = self.models_ready,
                      on_rescan          = self._restart,
                      bg                 = C["bg"])
        p.place(relx=0, rely=0, relwidth=1, relheight=1)
        self._current = p
        p.launch(mics)
        self.live_dot.config(text="🔴  LIVE", fg=C["red"])
        self.status_lbl.config(text="Monitoring active", fg=C["green"])

    def _restart(self):
        """Full fresh restart — clears everything, goes to landing."""
        self._clear_page()
        if hasattr(self, 'live_dot'):
            self.live_dot.config(text="⚫  Idle", fg=C["muted"])
        if hasattr(self, 'status_lbl'):
            self.status_lbl.config(
                text="Click Start to begin",
                fg=C["muted"])
        self._show_landing()


if __name__ == "__main__":
    root = tk.Tk()
    app  = App(root)
    root.mainloop()