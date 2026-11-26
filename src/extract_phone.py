"""Extract labeled keystroke spectrograms from per-key PHONE recordings.

Workflow:
  1. On the phone, record ONE key at a time. Tap the key ~40 times into a file.
  2. Name each file after the key and put them in data/phone_recordings/:
       a.wav       -> class 'a'
       space.wav   -> class 'space'   (use the word 'space', not a blank)
       1.wav       -> class '1'
       sym_dot.wav -> class '.'  (use the safe names from signal_processing.py
                                   for symbols: sym_dot, sym_comma, sym_semicolon, ...)
  3. Run:  python src/extract_phone.py
     Add --fresh to wipe old spectrograms first (recommended: the old laptop
     data was silent and must be removed).

WAV is easiest. M4A works only if ffmpeg is installed on this machine.
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from src.signal_processing import (
        CLASSES,
        SAMPLE_RATE,
        compute_melspectrogram,
        detect_onsets,
        extract_click_slice,
        get_safe_class_name,
        is_valid_keystroke_click,
    )
except ModuleNotFoundError:
    from signal_processing import (
        CLASSES,
        SAMPLE_RATE,
        compute_melspectrogram,
        detect_onsets,
        extract_click_slice,
        get_safe_class_name,
        is_valid_keystroke_click,
    )

# Accept either a raw character ('a', '1') or a safe folder name ('space', 'sym_dot')
SAFE_TO_CHAR = {get_safe_class_name(c): c for c in CLASSES}
VALID_STEMS = set(SAFE_TO_CHAR.keys()) | set(CLASSES)

SILENCE_PEAK = 0.01  # below this, the file is basically silent (dead mic)


def _find_ffmpeg():
    """System ffmpeg if on PATH, else the binary bundled with imageio-ffmpeg."""
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):  # not installed / no binary for this platform
        return None


def _load_audio(path: Path):
    """Loads wav/flac directly; decodes m4a/mp3/etc. through ffmpeg."""
    import soundfile as sf
    suffix = path.suffix.lower()

    if suffix in (".wav", ".flac", ".ogg"):
        audio, sr = sf.read(str(path))
    else:
        import subprocess
        import tempfile
        ff = _find_ffmpeg()
        if not ff:
            raise RuntimeError(
                f"Cannot read {path.name}: it is a {suffix} file and no ffmpeg was found.\n"
                "  Easiest fix (no admin, no PATH):  pip install imageio-ffmpeg\n"
                "  Then run this command again."
            )
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = str(Path(tmp_dir) / "decoded.wav")
            subprocess.run(
                [ff, "-y", "-i", str(path), "-ar", str(SAMPLE_RATE), "-ac", "1", tmp],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            audio, sr = sf.read(tmp)

    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
        sr = SAMPLE_RATE
    return audio, sr


def extract_file(path: Path, out_root: Path, prefix: str | None = None) -> dict:
    """Slices one single-key recording into labeled spectrograms.

    Without prefix, files are numbered rec_0000.npy, rec_0001.npy, ... after the
    files already in the class folder. With prefix, files are <prefix>__000.npy,
    <prefix>__001.npy, ... and an earlier run with the same prefix is replaced,
    so the spectrograms of one recording can be found and deleted together.
    """
    stem = path.stem.strip().lower()
    # Allow descriptive suffixes after a hyphen, e.g. 'e-noise' -> key 'e',
    # 'sym_dot-loud' -> key 'sym_dot'. Underscore is kept (safe names use it).
    key_stem = stem if stem in VALID_STEMS else stem.split("-")[0]
    if key_stem not in VALID_STEMS:
        return {"file": path.name, "status": f"skipped (name '{stem}' is not a known key)"}

    char = SAFE_TO_CHAR.get(key_stem, key_stem)
    safe = get_safe_class_name(char)

    audio, sr = _load_audio(path)
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak < SILENCE_PEAK:
        return {"file": path.name, "status": f"SILENT (peak {peak:.4f}) - check the mic, nothing saved"}

    audio = audio / (peak + 1e-9)  # normalize

    onsets = detect_onsets(audio, sr=sr, min_delta=0.06)
    class_dir = out_root / safe
    class_dir.mkdir(parents=True, exist_ok=True)
    if prefix:
        for old in class_dir.glob(f"{prefix}__*.npy"):
            old.unlink()
        start_idx = 0
    else:
        start_idx = len(list(class_dir.glob("*.npy")))

    saved = 0
    for on in onsets:
        sl = extract_click_slice(audio, on, sr=sr)
        if not is_valid_keystroke_click(sl, sr=sr):
            continue
        spec = compute_melspectrogram(sl, sr=sr)
        name = f"{prefix}__{saved:03d}.npy" if prefix else f"rec_{start_idx + saved:04d}.npy"
        np.save(class_dir / name, spec)
        saved += 1

    return {"file": path.name, "key": char, "onsets": len(onsets), "saved": saved, "peak": round(peak, 3)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(PROJECT_ROOT / "data" / "phone_recordings"),
                        help="Folder of per-key recordings (filename = key)")
    parser.add_argument("--fresh", action="store_true",
                        help="Delete data/spectrograms before extracting (removes old silent data)")
    args = parser.parse_args()

    in_dir = Path(args.input)
    out_root = PROJECT_ROOT / "data" / "spectrograms"

    if not in_dir.exists():
        in_dir.mkdir(parents=True, exist_ok=True)
        print(f"Created {in_dir}. Put your per-key phone recordings there (a.wav, space.wav, ...).")
        return

    if args.fresh and out_root.exists():
        shutil.rmtree(out_root)
        print("Wiped old data/spectrograms.")
    out_root.mkdir(parents=True, exist_ok=True)

    audio_files = sorted([p for p in in_dir.iterdir()
                          if p.suffix.lower() in (".wav", ".flac", ".m4a", ".mp3", ".ogg")])
    if not audio_files:
        print(f"No audio files in {in_dir}. Add per-key recordings named like a.wav, space.wav.")
        return

    total = 0
    print(f"Processing {len(audio_files)} recordings from {in_dir}\n")
    for p in audio_files:
        r = extract_file(p, out_root)
        if "saved" in r:
            total += r["saved"]
            print(f"  {r['file']:>18} -> key '{r['key']}': {r['saved']} clicks saved "
                  f"(of {r['onsets']} onsets, peak {r['peak']})")
        else:
            print(f"  {r['file']:>18} -> {r['status']}")

    print(f"\nDone. {total} labeled spectrograms saved to data/spectrograms/")
    print("Now train:  python src/classifier.py --train")


if __name__ == "__main__":
    main()
