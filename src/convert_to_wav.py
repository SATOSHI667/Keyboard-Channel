"""Convert all recordings under a folder to WAV (44100 Hz, mono).

Walks the folder recursively, converts every m4a/mp3/ogg/aac/flac/wma to a .wav
next to it (same name). Skips files that already have a .wav. Uses the ffmpeg
bundled with imageio-ffmpeg, so no system install needed.

    python src/convert_to_wav.py                 # convert everything under data/
    python src/convert_to_wav.py --input data/phones
    python src/convert_to_wav.py --delete        # also remove the originals
"""

import sys
import argparse
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SR = 44100
CONVERT_EXTS = (".m4a", ".mp3", ".ogg", ".aac", ".flac", ".wma")


def find_ffmpeg():
    import shutil
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(PROJECT_ROOT / "data"),
                    help="Folder to scan (recursively). Default: data/")
    ap.add_argument("--delete", action="store_true",
                    help="Delete the original file after a successful convert")
    args = ap.parse_args()

    root = Path(args.input)
    if not root.exists():
        print(f"Folder not found: {root}")
        return

    ff = find_ffmpeg()
    if not ff:
        print("No ffmpeg found. Run: pip install imageio-ffmpeg")
        return

    files = [p for p in root.rglob("*") if p.suffix.lower() in CONVERT_EXTS]
    if not files:
        print(f"No convertible audio under {root}.")
        return

    done, skipped, failed = 0, 0, 0
    print(f"Converting {len(files)} file(s) under {root}\n")
    for p in sorted(files):
        out = p.with_suffix(".wav")
        if out.exists():
            print(f"  skip  {p.relative_to(root)} (wav already exists)")
            skipped += 1
            continue
        try:
            subprocess.run(
                [ff, "-y", "-i", str(p), "-ar", str(SR), "-ac", "1", str(out)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            done += 1
            print(f"  ok    {p.relative_to(root)} -> {out.name}")
            if args.delete:
                p.unlink()
        except Exception as e:
            failed += 1
            print(f"  FAIL  {p.relative_to(root)}: {e}")

    msg = f"\nConverted {done}, skipped {skipped}, failed {failed}."
    if args.delete and done:
        msg += " Originals deleted."
    print(msg)


if __name__ == "__main__":
    main()
