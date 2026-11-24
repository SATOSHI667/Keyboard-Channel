"""Acoustic Shield: Audio masking and keystroke jamming defense.
OWNER: Member 3
"""

import threading
import time
import numpy as np


class AcousticShield:
    """Generates acoustic interference (noise or synthetic clicks) to protect typing."""

    def __init__(self, sample_rate: int = 44100):
        self.sr = sample_rate
        self.is_active = False
        self._thread = None
        self.mode = "pink_noise"  # 'pink_noise', 'white_noise', 'click_jammer'
        self.volume = 0.2

    def _audio_loop(self):
        """Background loop streaming masking audio to speakers."""
        # Member 3 implementation with sounddevice.OutputStream
        while self.is_active:
            time.sleep(0.05)

    def start(self, mode: str = "pink_noise", volume: float = 0.2):
        """Activate the acoustic shield."""
        if self.is_active:
            return
        self.mode = mode
        self.volume = volume
        self.is_active = True
        self._thread = threading.Thread(target=self._audio_loop, daemon=True)
        self._thread.start()
        print(f"[AcousticShield] Activated: mode={self.mode}, volume={self.volume}")

    def stop(self):
        """Deactivate the acoustic shield."""
        self.is_active = False
        if self._thread:
            self._thread.join(timeout=1.0)
        print("[AcousticShield] Deactivated.")


if __name__ == "__main__":
    shield = AcousticShield()
    shield.start(mode="pink_noise", volume=0.3)
    time.sleep(2)
    shield.stop()
