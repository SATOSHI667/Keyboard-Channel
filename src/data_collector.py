"""Automated keystroke audio and timestamp logger.
OWNER: Member 1
"""

import sys
import time
import threading
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import sounddevice as sd
import soundfile as sf
from pynput import keyboard

try:
    from src.signal_processing import process_session_to_dataset, SAMPLE_RATE, CLASSES
except ModuleNotFoundError:
    from signal_processing import process_session_to_dataset, SAMPLE_RATE, CLASSES


class KeystrokeDataCollector:
    """Captures microphone audio and synchronizes keystroke timestamps."""

    def __init__(self, output_dir: str = None, sample_rate: int = SAMPLE_RATE):
        if output_dir is None:
            self.output_dir = PROJECT_ROOT / "data" / "raw"
        else:
            self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.sr = sample_rate

        self.audio_chunks = []
        self.events = []
        self.is_recording = False
        self.start_time = None
        self._stream = None

    def _audio_callback(self, indata, frames, time_info, status):
        """Sounddevice streaming callback."""
        if self.is_recording:
            self.audio_chunks.append(indata.copy())

    def _on_press(self, key):
        """Pynput keypress listener callback."""
        if not self.is_recording:
            return

        t = time.perf_counter() - self.start_time
        try:
            if hasattr(key, 'char') and key.char:
                # Lowercase letters, but preserve symbols and digits as-is
                char = key.char.lower() if key.char.isalpha() else key.char
            elif key == keyboard.Key.space:
                char = "space"
            elif key == keyboard.Key.esc:
                print("\n[ESC pressed] Finishing session...")
                self.is_recording = False
                return False
            else:
                return  # ignore Shift, Ctrl, Alt, CapsLock, Enter, Backspace
        except Exception:
            return

        if char in CLASSES:
            self.events.append({"timestamp": t, "key": char})
            print(f"[{char}]", end=" ", flush=True)

    def start_session(self, session_name: str = "session_1"):
        """Runs an interactive recording session."""
        print("=" * 65)
        print(f"🎙️  KEYSTROKE RECORDER: {session_name}")
        print("=" * 65)
        print(f"Supported classes ({len(CLASSES)} total):")
        print("  - Letters: a-z")
        print("  - Digits:  0-9")
        print("  - Symbols: ! @ # $ % ^ & * ( ) _ + / ? < > . , space")
        print("-" * 65)
        print("Instructions:")
        print("  1. Keep microphone close to the keyboard (15-30 cm).")
        print("  2. Type letters, numbers, and symbols (~0.3s pause between keys).")
        print("  3. Press ESC at any time to finish and auto-process.")
        print("=" * 65)

        self.audio_chunks = []
        self.events = []
        self.is_recording = True

        self._stream = sd.InputStream(
            samplerate=self.sr,
            channels=1,
            dtype='float32',
            callback=self._audio_callback
        )
        self._stream.start()
        self.start_time = time.perf_counter()

        print("\n🔴 Recording STARTED! Type letters, digits, or symbols. Press ESC to stop.\n")

        with keyboard.Listener(on_press=self._on_press) as listener:
            listener.join()

        self.is_recording = False
        self._stream.stop()
        self._stream.close()

        if len(self.audio_chunks) == 0:
            print("No audio recorded!")
            return None, None

        full_audio = np.concatenate(self.audio_chunks, axis=0).flatten()
        duration_sec = len(full_audio) / self.sr

        wav_path = self.output_dir / f"{session_name}.wav"
        sf.write(str(wav_path), full_audio, self.sr)

        csv_path = self.output_dir / f"{session_name}_keys.csv"
        df = pd.DataFrame(self.events)
        df.to_csv(str(csv_path), index=False)

        print("\n\n" + "=" * 65)
        print(f"✅ Session Saved Successfully!")
        print(f"  - Audio file: {wav_path} ({duration_sec:.1f} seconds)")
        print(f"  - Keypress log: {csv_path} ({len(self.events)} keystrokes)")
        print("=" * 65)

        print("\n⚙️  Processing audio into 64x32 Mel-spectrograms...")
        spectrogram_out_dir = PROJECT_ROOT / "data" / "spectrograms"
        stats = process_session_to_dataset(str(wav_path), str(csv_path), output_dir=str(spectrogram_out_dir))
        print(f"✅ Extracted {stats.get('matched', 0)} / {len(self.events)} keystroke spectrograms into data/spectrograms/")
        print("=" * 65)

        return wav_path, csv_path


if __name__ == "__main__":
    collector = KeystrokeDataCollector()
    timestamp_str = time.strftime("%Y%m%d_%H%M%S")
    collector.start_session(session_name=f"session_{timestamp_str}")
