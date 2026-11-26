"""Offline attack test (single phone), with n-gram decoding.

    python src/test_predict.py data/test.m4a
    python src/test_predict.py data/test.m4a --lm 0.7

Prints the raw acoustic guess and the language-corrected text.
"""

import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

try:
    from src.signal_processing import detect_onsets, extract_click_slice, compute_melspectrogram, is_valid_keystroke_click
    from src.classifier import KeystrokePredictor, CLASSES
    from src.extract_phone import _load_audio
    from src.ngram_decoder import NgramDecoder
except ModuleNotFoundError:
    from signal_processing import detect_onsets, extract_click_slice, compute_melspectrogram, is_valid_keystroke_click
    from classifier import KeystrokePredictor, CLASSES
    from extract_phone import _load_audio
    from ngram_decoder import NgramDecoder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", help="recording to decode")
    ap.add_argument("--lm", type=float, default=0.7, help="language-model weight")
    args = ap.parse_args()

    path = Path(args.audio)
    if not path.exists():
        print(f"File not found: {path}")
        return

    audio, sr = _load_audio(path)
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak < 0.01:
        print(f"That recording is basically silent (peak {peak:.4f}).")
        return
    audio = audio / (peak + 1e-9)

    predictor = KeystrokePredictor()
    onsets = detect_onsets(audio, sr=sr, min_delta=0.06)
    print(f"\nFound {len(onsets)} onsets in {path.name}\n")

    prob_seq = []
    for s in onsets:
        sl = extract_click_slice(audio, s, sr=sr)
        if not is_valid_keystroke_click(sl, sr=sr):
            continue
        spec = compute_melspectrogram(sl, sr=sr)
        probs = predictor.predict_probs(spec)
        prob_seq.append(probs)
        top = int(np.argmax(probs))
        print(f"  click {len(prob_seq):>3}: {CLASSES[top]:>6}  ({probs[top]*100:4.1f}%)")

    if not prob_seq:
        print("No valid clicks decoded.")
        return

    dec = NgramDecoder(list(CLASSES), lm_weight=args.lm)
    print("\n" + "=" * 54)
    print("RAW  (acoustic only):", dec.decode_greedy(prob_seq))
    print("BEAM (language-fixed):", dec.decode(prob_seq))
    print("=" * 54)


if __name__ == "__main__":
    main()
