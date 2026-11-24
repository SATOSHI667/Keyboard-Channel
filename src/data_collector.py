"""Automated keystroke audio and timestamp logger.
OWNER: Member 1
"""

import time
import os
from pathlib import Path
import numpy as np


class KeystrokeDataCollector:
    """Captures microphone audio and synchronizes keystroke timestamps."""

    def __init__(self, output_dir: str = "data/raw"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.events = []
        self.is_recording = False

    def on_press(self, key):
        """Callback for keypress events."""
        t = time.perf_counter()
        try:
            char = key.char if hasattr(key, 'char') and key.char else str(key)
        except Exception:
            char = str(key)
        self.events.append((t, char))

    def record_prompt_session(self, prompts: list[str], session_name: str = "session_1"):
        """Guides user through typing prompts while recording audio."""
        print(f"Starting recording session: {session_name}")
        # Member 1 implementation:
        # Use sounddevice.InputStream and pynput.keyboard.Listener
        # Save output to data/raw/{session_name}.wav and data/raw/{session_name}_keys.csv
        pass


if __name__ == "__main__":
    collector = KeystrokeDataCollector()
    print("KeystrokeDataCollector initialized. Run data collection sessions here.")
