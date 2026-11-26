"""Sort dumped recordings into position folders by their filename.

Name each recording  <key>-<position>  where position is left, front or right:
    a-left.m4a       -> data/phones/left/a.m4a
    q-front.wav      -> data/phones/front/q.wav
    sym_dot-right.m4a-> data/phones/right/sym_dot.m4a
    space-left.m4a   -> data/phones/left/space.m4a

Put all those files in one folder (default: data/phone-dual) and run:
    python src/sort_recordings.py                 # copies them
    python src/sort_recordings.py --move          # moves them instead
    python src/sort_recordings.py --input data/whatever
"""

import sys
import shutil
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
POSITIONS = {"left", "front", "right"}
AUDIO_EXTS = (".wav", ".flac", ".m4a", ".mp3", ".ogg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(PROJECT_ROOT / "data" / "phone-dual"),
                    help="Folder holding the <key>-<position> recordings")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "data" / "phones"),
                    help="Destination root (use data/phones_valid for a 2nd session)")
    ap.add_argument("--move", action="store_true", help="Move files instead of copying")
    args = ap.parse_args()

    src = Path(args.input)
    out = Path(args.out)

    if not src.exists():
        print(f"Input folder not found: {src}")
        print("Create it and drop your <key>-<position> recordings there, or pass --input.")
        return

    files = [p for p in src.iterdir() if p.suffix.lower() in AUDIO_EXTS]
    if not files:
        print(f"No audio files in {src}.")
        return

    done = 0
    skipped = 0
    for p in sorted(files):
        stem = p.stem.strip().lower()
        if "-" not in stem:
            print(f"  skip {p.name}: no dash. Expected <key>-<position>, e.g. a-left")
            skipped += 1
            continue
        key, pos = stem.rsplit("-", 1)   # split on the LAST dash
        key = key.strip()
        pos = pos.strip()
        if pos not in POSITIONS:
            print(f"  skip {p.name}: '{pos}' is not left/front/right")
            skipped += 1
            continue
        if not key:
            print(f"  skip {p.name}: empty key before the dash")
            skipped += 1
            continue

        dest_dir = out / pos
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / (key + p.suffix.lower())

        if args.move:
            shutil.move(str(p), str(dest))
        else:
            shutil.copy2(str(p), str(dest))
        print(f"  {p.name:>20}  ->  {pos}/{dest.name}")
        done += 1

    verb = "Moved" if args.move else "Copied"
    print(f"\n{verb} {done} file(s) into data/phones/. Skipped {skipped}.")
    if done:
        print("Now build the 3-channel samples:  python src/extract_multiview.py --key a")


if __name__ == "__main__":
    main()
