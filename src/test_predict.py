"""Offline attack test: decode a phone recording with the trained model.

Record a short clip on the phone while typing some of the keys you trained
(for example q w e r t), save it, drop it on the laptop, then run:

    python src/test_predict.py data/test.m4a

It finds each click, predicts the key, and prints the decoded sequence.
No network, no tunnel. This is the safe way to demo the attack.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

try:
    from src.signal_processing import detect_onsets, extract_click_slice, compute_melspectrogram, is_valid_keystroke_click
    from src.classifier import KeystrokePredictor
    from src.extract_phone import _load_audio
except ModuleNotFoundError:
    from signal_processing import detect_onsets, extract_click_slice, compute_melspectrogram, is_valid_keystroke_click
    from classifier import KeystrokePredictor
    from extract_phone import _load_audio

MIN_CONF = 0.0  # show everything; raise to 0.3 to hide low-confidence guesses


def main():
    if len(sys.argv) < 2:
        print("Usage: python src/test_predict.py <audio_file>")
        print("Example: python src/test_predict.py data/test.m4a")
        return

    path = Path(sys.argv[1])
    if not path.exists():
        print(f"File not found: {path}")
        return

    audio, sr = _load_audio(path)
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak < 0.01:
        print(f"That recording is basically silent (peak {peak:.4f}). Check the mic.")
        return
    audio = audio / (peak + 1e-9)

    predictor = KeystrokePredictor()
    onsets = detect_onsets(audio, sr=sr, min_delta=0.06)

    print(f"\nFound {len(onsets)} onsets in {path.name}\n")
    seq = []
    for i, on in enumerate(onsets, 1):
        sl = extract_click_slice(audio, on, sr=sr)
        if not is_valid_keystroke_click(sl, sr=sr):
            continue
        spec = compute_melspectrogram(sl, sr=sr)
        char, conf = predictor.predict_char(spec)
        if conf >= MIN_CONF:
            seq.append(char)
            label = "space" if char == "space" else char
            print(f"  click {i:>3}: {label:>6}   ({conf*100:4.1f}% confident)")

    text = "".join(" " if c == "space" else c for c in seq)
    print("\n" + "=" * 50)
    print("DECODED:", text)
    print("=" * 50)


if __name__ == "__main__":
    main()
