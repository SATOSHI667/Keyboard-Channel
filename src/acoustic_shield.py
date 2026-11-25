"""Acoustic Shield: real-time countermeasure against the keystroke attack.
OWNER: Member 3

When ON, it plays masking audio through the speakers so that:
  1. Shaped noise fills the keystroke frequency band (~1-10 kHz), burying the
     real click fingerprints the CNN relies on.
  2. Randomized fake click bursts trigger the attacker's onset detector, so it
     slices non-existent keystrokes and the decoded text desyncs.

Usage (standalone test):
    python src/acoustic_shield.py --mode mixed --volume 0.3 --duration 10

Usage (from app.py):
    shield = AcousticShield(mode="mixed", volume=0.3)
    shield.start()
    ...
    shield.stop()
"""

import threading
import numpy as np

try:
    import sounddevice as sd
except Exception:
    sd = None

SAMPLE_RATE = 44100


class AcousticShield:
    def __init__(self, mode: str = "mixed", volume: float = 0.3, sr: int = SAMPLE_RATE):
        """mode: 'pink' (noise only), 'clicks' (fake keystrokes only), 'mixed' (both)."""
        self.mode = mode
        self.volume = float(np.clip(volume, 0.0, 1.0))
        self.sr = sr
        self.stream = None
        self._lock = threading.Lock()
        # fake-click scheduler state (persists across audio callbacks)
        self._to_next = 0
        self._active_click = None
        self._active_pos = 0

    # ---------- sound generation ----------

    def _shaped_noise(self, n: int) -> np.ndarray:
        """White noise reshaped to concentrate energy in the keystroke band."""
        w = np.random.randn(n).astype(np.float32)
        spec = np.fft.rfft(w)
        freqs = np.fft.rfftfreq(n, 1.0 / self.sr)
        gain = np.ones_like(freqs)
        gain[freqs < 500] = 0.15          # cut low rumble
        gain[(freqs >= 1000) & (freqs <= 10000)] = 1.6   # boost click band
        gain[freqs > 13000] = 0.3         # cut harsh top
        shaped = np.fft.irfft(spec * gain, n=n).astype(np.float32)
        peak = np.max(np.abs(shaped)) + 1e-9
        return (shaped / peak) * 0.5

    def _make_click(self) -> np.ndarray:
        """A short decaying burst that mimics a real keystroke click."""
        dur = int(0.012 * self.sr)              # ~12 ms
        t = np.arange(dur)
        env = np.exp(-t / (0.003 * self.sr))    # sharp attack, fast decay
        noise = np.random.randn(dur).astype(np.float32)
        click = noise * env
        peak = np.max(np.abs(click)) + 1e-9
        return (click / peak) * 0.85

    def _click_stream(self, n: int) -> np.ndarray:
        """Emit randomly spaced fake clicks, continuous across callbacks."""
        out = np.zeros(n, dtype=np.float32)
        pos = 0
        while pos < n:
            if self._active_click is not None:
                c = self._active_click
                take = min(len(c) - self._active_pos, n - pos)
                out[pos:pos + take] += c[self._active_pos:self._active_pos + take]
                self._active_pos += take
                pos += take
                if self._active_pos >= len(c):
                    self._active_click = None
                    # next fake click in 60-300 ms (typing-like rhythm)
                    self._to_next = np.random.randint(int(0.06 * self.sr), int(0.30 * self.sr))
            else:
                if self._to_next <= (n - pos):
                    pos += self._to_next
                    self._to_next = 0
                    self._active_click = self._make_click()
                    self._active_pos = 0
                else:
                    self._to_next -= (n - pos)
                    pos = n
        return out

    def _callback(self, outdata, frames, time_info, status):
        block = np.zeros(frames, dtype=np.float32)
        if self.mode in ("pink", "mixed"):
            block += self._shaped_noise(frames)
        if self.mode in ("clicks", "mixed"):
            block += self._click_stream(frames)
        block *= self.volume
        np.clip(block, -1.0, 1.0, out=block)
        outdata[:] = block.reshape(-1, 1)

    # ---------- control ----------

    def start(self):
        if sd is None:
            raise RuntimeError("sounddevice is not available. pip install sounddevice")
        with self._lock:
            if self.stream is not None:
                return
            self._to_next = 0
            self._active_click = None
            self._active_pos = 0
            self.stream = sd.OutputStream(
                samplerate=self.sr, channels=1, dtype="float32",
                callback=self._callback, blocksize=1024,
            )
            self.stream.start()

    def stop(self):
        with self._lock:
            if self.stream is not None:
                self.stream.stop()
                self.stream.close()
                self.stream = None

    def is_on(self) -> bool:
        return self.stream is not None

    def set_volume(self, volume: float):
        self.volume = float(np.clip(volume, 0.0, 1.0))

    def set_mode(self, mode: str):
        self.mode = mode


if __name__ == "__main__":
    import argparse, time
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="mixed", choices=["pink", "clicks", "mixed"])
    ap.add_argument("--volume", type=float, default=0.3, help="0.0 to 1.0")
    ap.add_argument("--duration", type=float, default=10, help="seconds")
    args = ap.parse_args()

    shield = AcousticShield(mode=args.mode, volume=args.volume)
    print(f"Shield ON  (mode={args.mode}, volume={args.volume}) for {args.duration:.0f}s.")
    print("Play this through the speakers near the keyboard. Ctrl+C to stop early.")
    shield.start()
    try:
        time.sleep(args.duration)
    except KeyboardInterrupt:
        pass
    shield.stop()
    print("Shield OFF")
