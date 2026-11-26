"""Build 3-channel (left/front/right) keystroke spectrograms from 3 phones.

Record the SAME typing session with three phones at left, front, right.
Start each recording with ONE loud clap, then tap the key ~40 times, slowly,
in a quiet room. Put each phone's per-key files in its position folder:

    data/phones/left/a.m4a    data/phones/front/a.m4a    data/phones/right/a.m4a

Then run:
    python src/extract_multiview.py            # all keys
    python src/extract_multiview.py --key a    # one key, verbose (use this first)

How it works:
  1. The three recordings start at different times, so they are globally
     aligned by cross-correlating their onset-strength envelopes.
  2. The FRONT phone's clicks are the reference. For each front click, the
     same instant is sliced from all three channels.
  3. The three spectrograms are stacked into one (3, 64, 32) sample and saved
     to data/spectrograms_mv/<key>/.

Output feeds a 3-channel CNN (channel 0 = left, 1 = front, 2 = right).
"""

import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import librosa

try:
    from src.signal_processing import (
        detect_onsets, extract_click_slice, compute_melspectrogram,
        is_valid_keystroke_click, get_safe_class_name, CLASSES, SAMPLE_RATE, HOP_LENGTH,
    )
    from src.extract_phone import _load_audio, VALID_STEMS, SAFE_TO_CHAR
except ModuleNotFoundError:
    from signal_processing import (
        detect_onsets, extract_click_slice, compute_melspectrogram,
        is_valid_keystroke_click, get_safe_class_name, CLASSES, SAMPLE_RATE, HOP_LENGTH,
    )
    from extract_phone import _load_audio, VALID_STEMS, SAFE_TO_CHAR

POSITIONS = ["left", "front", "right"]   # channel order in the saved array
REF_POS = "front"                        # reference channel for click timing


def _estimate_lag(ref: np.ndarray, other: np.ndarray, sr: int) -> int:
    """Samples to add to a ref index to get the matching index in `other`.
    Positive means `other`'s event appears later than ref's."""
    env_r = librosa.onset.onset_strength(y=ref, sr=sr, hop_length=HOP_LENGTH)
    env_o = librosa.onset.onset_strength(y=other, sr=sr, hop_length=HOP_LENGTH)
    a = env_r - env_r.mean()
    b = env_o - env_o.mean()
    if len(a) < 2 or len(b) < 2:
        return 0
    corr = np.correlate(b, a, mode="full")
    lag_frames = int(np.argmax(corr) - (len(a) - 1))
    return lag_frames * HOP_LENGTH


def _key_from_stem(stem: str):
    stem = stem.strip().lower()
    key_stem = stem if stem in VALID_STEMS else stem.split("-")[0]
    if key_stem not in VALID_STEMS:
        return None
    return SAFE_TO_CHAR.get(key_stem, key_stem)


def extract_key(key_char: str, in_root: Path, out_root: Path, verbose: bool = False) -> dict:
    """Builds 3-channel samples for one key from the three position recordings."""
    # find the file for this key in each position folder (match by stem)
    files = {}
    for pos in POSITIONS:
        folder = in_root / pos
        if not folder.exists():
            return {"key": key_char, "status": f"missing folder {folder}"}
        match = None
        for p in folder.iterdir():
            if p.suffix.lower() in (".wav", ".flac", ".m4a", ".mp3", ".ogg"):
                if _key_from_stem(p.stem) == key_char:
                    match = p
                    break
        if match is None:
            return {"key": key_char, "status": f"no file for '{key_char}' in {pos}"}
        files[pos] = match

    # load and normalize all three
    audio = {}
    for pos, p in files.items():
        a, _ = _load_audio(p)
        peak = float(np.max(np.abs(a))) if len(a) else 0.0
        if peak < 0.01:
            return {"key": key_char, "status": f"{pos} recording is silent (peak {peak:.4f})"}
        audio[pos] = a / (peak + 1e-9)

    ref = audio[REF_POS]
    # global lag of each channel relative to the front reference
    lags = {REF_POS: 0}
    for pos in POSITIONS:
        if pos == REF_POS:
            continue
        lags[pos] = _estimate_lag(ref, audio[pos], SAMPLE_RATE)
    if verbose:
        print(f"  lags (samples) vs front: " + ", ".join(f"{p}={lags[p]}" for p in POSITIONS))

    onsets = detect_onsets(ref, sr=SAMPLE_RATE, min_delta=0.06)
    safe = get_safe_class_name(key_char)
    out_dir = out_root / safe
    out_dir.mkdir(parents=True, exist_ok=True)
    start_idx = len(list(out_dir.glob("*.npy")))

    saved = 0
    for s in onsets:
        ref_slice = extract_click_slice(ref, s, sr=SAMPLE_RATE)
        if not is_valid_keystroke_click(ref_slice, sr=SAMPLE_RATE):
            continue
        chans = []
        ok = True
        for pos in POSITIONS:
            idx = s + lags[pos]
            if idx < 0 or idx >= len(audio[pos]):
                ok = False
                break
            sl = extract_click_slice(audio[pos], idx, sr=SAMPLE_RATE)
            spec = compute_melspectrogram(sl, sr=SAMPLE_RATE)   # (64, 32)
            chans.append(spec)
        if not ok:
            continue
        sample = np.stack(chans, axis=0).astype(np.float32)     # (3, 64, 32)
        np.save(out_dir / f"rec_{start_idx + saved:04d}.npy", sample)
        saved += 1

    return {"key": key_char, "status": "ok", "front_onsets": len(onsets), "saved": saved,
            "files": {p: files[p].name for p in POSITIONS}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(PROJECT_ROOT / "data" / "phones"),
                    help="Folder containing left/ front/ right/ subfolders")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "data" / "spectrograms_mv"),
                    help="Output root (use data/spectrograms_mv_valid for a 2nd session)")
    ap.add_argument("--key", help="Process only this key (verbose). Test one first.")
    args = ap.parse_args()

    in_root = Path(args.input)
    out_root = Path(args.out)

    for pos in POSITIONS:
        if not (in_root / pos).exists():
            print(f"Missing folder: {in_root / pos}")
            print("Create data/phones/left, data/phones/front, data/phones/right and put the recordings there.")
            return

    # which keys to do
    if args.key:
        kc = _key_from_stem(args.key)
        if kc is None:
            print(f"'{args.key}' is not a known key.")
            return
        keys = [kc]
    else:
        keys = []
        for p in (in_root / REF_POS).iterdir():
            if p.suffix.lower() in (".wav", ".flac", ".m4a", ".mp3", ".ogg"):
                kc = _key_from_stem(p.stem)
                if kc and kc not in keys:
                    keys.append(kc)

    if not keys:
        print(f"No recordings found in {in_root / REF_POS}.")
        return

    total = 0
    print(f"Building 3-channel samples for {len(keys)} key(s)\n")
    for kc in keys:
        r = extract_key(kc, in_root, out_root, verbose=bool(args.key))
        if r["status"] == "ok":
            total += r["saved"]
            print(f"  '{kc}': {r['saved']} 3-channel samples (of {r['front_onsets']} front clicks)")
        else:
            print(f"  '{kc}': {r['status']}")

    print(f"\nDone. {total} samples saved to data/spectrograms_mv/")
    if args.key:
        print("If the lags look stable and the saved count is close to how many times you tapped,")
        print("the alignment works. Then record the rest and run without --key.")


if __name__ == "__main__":
    main()
