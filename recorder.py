"""
recorder.py - Continuous chunked recorder with stream verification.
Only returns devices that can actually open an audio stream.
"""
import os, wave, tempfile, threading, queue
from math import gcd
import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly

TARGET_RATE = 16000
DTYPE       = "float32"


def get_verified_devices() -> list:
    """
    Returns only microphones that can actually open an audio stream.
    Tests each device trying multiple APIs (default, WASAPI, MME).
    Deduplicates by name so same mic on multiple APIs appears once.
    """
    verified   = []
    seen_names = set()
    all_devs   = list(sd.query_devices())
    all_apis   = sd.query_hostapis()

    print("[Scanner] Testing microphones...")

    for i, dev in enumerate(all_devs):
        if dev["max_input_channels"] < 1:
            continue

        name  = dev["name"]
        rate  = int(dev["default_samplerate"])

        # Skip virtual/loopback devices
        name_l = name.lower()
        if any(x in name_l for x in
               ["stereo mix", "what u hear", "loopback",
                "wave out", "output", "speaker"]):
            print(f"[Scanner]  SKIP [{i}] {name} (virtual)")
            continue

        # Try to open stream — test native rate first, then fallbacks
        worked     = False
        used_rate  = rate
        test_rates = [rate, 44100, 48000, 16000, 22050]

        for r in test_rates:
            try:
                test = sd.InputStream(
                    device    = i,
                    samplerate= r,
                    channels  = 1,
                    dtype     = DTYPE,
                    blocksize = int(r * 0.1),
                )
                test.start()
                test.stop()
                test.close()
                worked    = True
                used_rate = r
                break
            except Exception:
                continue

        if worked:
            # Deduplicate — keep first working instance of each mic name
            clean_name = name.strip()
            key = clean_name[:30].lower()
            if key not in seen_names:
                seen_names.add(key)
                api_name = all_apis[dev["hostapi"]]["name"] if dev["hostapi"] < len(all_apis) else "?"
                verified.append({
                    "id":       i,
                    "name":     clean_name,
                    "channels": dev["max_input_channels"],
                    "rate":     used_rate,
                    "hostapi":  dev["hostapi"],
                    "api_name": api_name,
                })
                print(f"[Scanner]  OK  [{i}] {clean_name} @ {used_rate}Hz ({api_name})")
            else:
                print(f"[Scanner]  DUP [{i}] {clean_name} (already listed)")
        else:
            print(f"[Scanner]  FAIL [{i}] {name}")

    print(f"[Scanner] {len(verified)} working microphone(s) found")
    return verified


def open_stream(device_id: int, native_rate: int,
                channels: int, callback) -> tuple:
    """Open best available stream for device. Returns (stream, actual_rate)."""
    blk = int(native_rate * 0.1)
    # Try native rate first
    try:
        s = sd.InputStream(device=device_id, samplerate=native_rate,
                           channels=channels, dtype=DTYPE,
                           blocksize=blk, callback=callback)
        s.start()
        return s, native_rate
    except Exception as e:
        print(f"[Recorder] Native rate failed: {e}")

    # Try alternative rates
    for r in [44100, 48000, 16000, 22050]:
        if r == native_rate:
            continue
        try:
            s = sd.InputStream(device=device_id, samplerate=r,
                               channels=channels, dtype=DTYPE,
                               blocksize=int(r*0.1), callback=callback)
            s.start()
            print(f"[Recorder] Using {r}Hz fallback")
            return s, r
        except:
            continue
    return None, native_rate


class ContinuousRecorder:
    def __init__(self, device_id, stop_event, result_queue,
                 on_level=None, chunk_seconds=8):
        self.device_id     = device_id
        self.stop_event    = stop_event
        self.result_queue  = result_queue
        self.on_level      = on_level
        self.chunk_seconds = chunk_seconds
        self._buf  = []
        self._lock = threading.Lock()

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            dev  = sd.query_devices(self.device_id)
            rate = int(dev["default_samplerate"])
            ch   = min(1, int(dev["max_input_channels"]))
            name = dev["name"]
        except Exception as e:
            print(f"[Recorder] Device error: {e}")
            self.result_queue.put(None)
            return

        def cb(indata, frames, t, status):
            chunk = indata[:,0].copy() if indata.ndim>1 else indata.flatten().copy()
            with self._lock:
                self._buf.append(chunk)
            if self.on_level:
                try: self.on_level(float(np.abs(chunk).mean()))
                except: pass

        stream, actual_rate = open_stream(self.device_id, rate, ch, cb)
        if stream is None:
            print(f"[Recorder] Cannot open stream for {name}")
            self.result_queue.put(None)
            return

        print(f"[Recorder] '{name}' recording @ {actual_rate}Hz, {self.chunk_seconds}s chunks")
        chunk_n = 0

        with stream:
            while not self.stop_event.is_set():
                # Wait chunk_seconds, checking stop every 0.5s
                elapsed = 0.0
                while elapsed < self.chunk_seconds:
                    if self.stop_event.is_set():
                        break
                    self.stop_event.wait(0.5)
                    elapsed += 0.5

                if self.stop_event.is_set():
                    break

                with self._lock:
                    frames = self._buf.copy()
                    self._buf.clear()

                if not frames:
                    continue

                path = self._save(frames, actual_rate)
                if path:
                    chunk_n += 1
                    self.result_queue.put(path)

        # Save remainder
        with self._lock:
            rem = self._buf.copy()
        if rem:
            path = self._save(rem, actual_rate)
            if path:
                self.result_queue.put(path)

        self.result_queue.put(None)
        print(f"[Recorder] '{name}' stopped — {chunk_n} chunks")

    def _save(self, frames, rate):
        try:
            audio = np.concatenate(frames)
            if len(audio) < rate:
                return None
            if rate != TARGET_RATE:
                g = gcd(TARGET_RATE, rate)
                audio = resample_poly(audio, TARGET_RATE//g, rate//g)
            peak = np.abs(audio).max()
            if peak > 0:
                audio = audio / peak * 0.95
            i16 = (audio * 32767).astype(np.int16)
            fd, path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            with wave.open(path, "wb") as wf:
                wf.setnchannels(1); wf.setsampwidth(2)
                wf.setframerate(TARGET_RATE)
                wf.writeframes(i16.tobytes())
            return path
        except Exception as e:
            print(f"[Recorder] Save error: {e}")
            return None