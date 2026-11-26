"""Offline attack test for the 3-channel (multi-view) model, with n-gram decoding.

Record your test sentence with all three phones at once (clap, then type slowly).
Name them -left/-front/-right and run either:

    python src/test_predict_mv.py --base data/test
or:
    python src/test_predict_mv.py --left ... --front ... --right ...

Prints both the raw acoustic guess (greedy) and the language-corrected text
(beam search over an English n-gram model). Tune --lm (0.5..0.8 usual).
"""

import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

try:
    from src.signal_processing import detect_onsets, extract_click_slice, compute_melspectrogram, is_valid_keystroke_click, SAMPLE_RATE
    from src.extract_multiview import _estimate_lag, POSITIONS, REF_POS
    from src.extract_phone import _load_audio
    from src.classifier_mv import KeystrokeCNN_MV, IDX_TO_CLASS, NUM_CLASSES
    from src.ngram_decoder import NgramDecoder
except ModuleNotFoundError:
    from signal_processing import detect_onsets, extract_click_slice, compute_melspectrogram, is_valid_keystroke_click, SAMPLE_RATE
    from extract_multiview import _estimate_lag, POSITIONS, REF_POS
    from extract_phone import _load_audio
    from classifier_mv import KeystrokeCNN_MV, IDX_TO_CLASS, NUM_CLASSES
    from ngram_decoder import NgramDecoder

AUDIO_EXTS = (".wav", ".flac", ".m4a", ".mp3", ".ogg")


def _find(base: Path, pos: str):
    for ext in AUDIO_EXTS:
        p = base.parent / f"{base.name}-{pos}{ext}"
        if p.exists():
            return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", help="finds <base>-left/-front/-right")
    ap.add_argument("--left")
    ap.add_argument("--front")
    ap.add_argument("--right")
    ap.add_argument("--lm", type=float, default=0.7, help="language-model weight (0 = acoustics only)")
    args = ap.parse_args()

    if args.base:
        base = Path(args.base)
        paths = {p: _find(base, p) for p in POSITIONS}
    else:
        paths = {"left": Path(args.left) if args.left else None,
                 "front": Path(args.front) if args.front else None,
                 "right": Path(args.right) if args.right else None}

    for pos in POSITIONS:
        if not paths.get(pos) or not paths[pos].exists():
            print(f"Missing {pos} recording. Provide --base or --{pos}.")
            return

    audio = {}
    for pos in POSITIONS:
        a, _ = _load_audio(paths[pos])
        peak = float(np.max(np.abs(a))) if len(a) else 0.0
        if peak < 0.01:
            print(f"The {pos} recording is silent (peak {peak:.4f}).")
            return
        audio[pos] = a / (peak + 1e-9)

    ref = audio[REF_POS]
    lags = {REF_POS: 0}
    for pos in POSITIONS:
        if pos != REF_POS:
            lags[pos] = _estimate_lag(ref, audio[pos], SAMPLE_RATE)
    print("lags vs front:", {p: lags[p] for p in POSITIONS})

    model_path = PROJECT_ROOT / "models" / "best_classifier_mv.pt"
    if not model_path.exists():
        print("No trained model at models/best_classifier_mv.pt. Train first.")
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = KeystrokeCNN_MV(NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(str(model_path), map_location=device))
    model.eval()

    onsets = detect_onsets(ref, sr=SAMPLE_RATE, min_delta=0.06)
    print(f"\nFound {len(onsets)} onsets in front\n")

    prob_seq = []
    for i, s in enumerate(onsets, 1):
        if not is_valid_keystroke_click(extract_click_slice(ref, s, sr=SAMPLE_RATE), sr=SAMPLE_RATE):
            continue
        chans, ok = [], True
        for pos in POSITIONS:
            idx = s + lags[pos]
            if idx < 0 or idx >= len(audio[pos]):
                ok = False
                break
            chans.append(compute_melspectrogram(extract_click_slice(audio[pos], idx, sr=SAMPLE_RATE), sr=SAMPLE_RATE))
        if not ok:
            continue
        x = torch.tensor(np.stack(chans, axis=0)[None]).float().to(device)
        with torch.no_grad():
            probs = F.softmax(model(x), dim=-1).cpu().numpy()[0]
        prob_seq.append(probs)
        top = int(np.argmax(probs))
        print(f"  click {len(prob_seq):>3}: {IDX_TO_CLASS[top]:>6}  ({probs[top]*100:4.1f}%)")

    if not prob_seq:
        print("No valid clicks decoded.")
        return

    classes = [IDX_TO_CLASS[i] for i in range(NUM_CLASSES)]
    dec = NgramDecoder(classes, lm_weight=args.lm)
    print("\n" + "=" * 54)
    print("RAW  (acoustic only):", dec.decode_greedy(prob_seq))
    print("BEAM (language-fixed):", dec.decode(prob_seq))
    print("=" * 54)


if __name__ == "__main__":
    main()
