"""Type a phrase, and the model guesses what you typed from the sound.

How to use:
  1. Start the server and connect the one phone you trained on (phone2).
  2. In the control panel, click Start dataset session. Type a short phrase, using
     the keys the model knows (letters a d f g h j k l r s and space). You can ignore
     the prompt and type your own words. Click Stop.
  3. Run this:
         python src/type_test.py
     It takes the newest session, finds every key press in the phone's audio, runs the
     model, and prints what you typed next to what the model heard.

Options:
  python src/type_test.py <session-dir>   use a specific session
  --phone phone2                          which phone to listen to (default: the one
                                          the model was trained on, else the first)
  --model <path>                          another checkpoint
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# These imports need the sys.path line above.
from src.classifier import CLASSES, KeystrokePredictor
from src.keystroke_dataset import SESSIONS_DIR
from src.language_decoder import LanguageDecoder

SPEC_DIR = PROJECT_ROOT / "data" / "spectrograms"
GREEN, RED, DIM, BOLD, OFF = "\033[32m", "\033[31m", "\033[90m", "\033[1m", "\033[0m"


def newest_session(root: Path) -> Path | None:
    cands = [p for p in root.iterdir() if (p / "events.csv").is_file()] if root.is_dir() else []
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def show(char: str) -> str:
    return "space" if char == " " else char


def reconstruct(session_dir: Path, model_path: str | None = None, phone: str | None = None) -> dict:
    predictor = KeystrokePredictor(model_path=model_path)
    known = set(predictor.classes) if predictor.classes else None

    rows = []
    with (session_dir / "events.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    phones = sorted({r["phone"] for r in rows})
    if phone is None:
        phone = next((p for p in phones if known and p), None) or (phones[0] if phones else None)
    rows = sorted((r for r in rows if r["phone"] == phone), key=lambda r: int(r["press"]))
    if not rows:
        raise ValueError(f"No key presses for {phone} in this session.")

    typed, heard, marks = [], [], []
    heard_probs = []
    hits = total = 0
    for r in rows:
        true_c = " " if r["label"] == "space" else r["label"]
        typed.append(true_c)
        if not r["spectrogram"]:
            heard.append("·")                       # not found in the audio
            marks.append(DIM + "?" + OFF)
            continue
        spec = np.load(SPEC_DIR / r["spectrogram"]).astype(np.float32)
        probs = predictor.predict_probs(spec)
        heard_probs.append(probs)
        pred_c = CLASSES[int(np.argmax(probs))]
        pred_c = " " if pred_c == "space" else pred_c
        heard.append(pred_c)
        if known is not None and r["label"] not in known:
            marks.append(DIM + "-" + OFF)           # the model was not trained on this key
            continue
        total += 1
        if pred_c == true_c:
            hits += 1
            marks.append(GREEN + "^" + OFF)
        else:
            marks.append(RED + "x" + OFF)

    decoder = LanguageDecoder()
    repaired = decoder.decode_phrase(heard_probs, CLASSES, known_keys=known) if heard_probs else ""
    return {"phone": phone, "typed": "".join(typed), "heard": "".join(heard),
            "repaired": repaired, "marks": "".join(marks), "hits": hits, "total": total,
            "known": sorted(known) if known else None}


def main() -> None:
    ap = argparse.ArgumentParser(description="Type a phrase and let the model guess it from the sound.")
    ap.add_argument("session", nargs="?", type=Path, help="Session folder (default: the newest)")
    ap.add_argument("--phone", default=None, help="Which phone to listen to")
    ap.add_argument("--model", default=None, help="Checkpoint path")
    args = ap.parse_args()

    session = args.session or newest_session(SESSIONS_DIR)
    if not session or not (session / "events.csv").is_file():
        print("No session found. Record one first: Start dataset session, type a phrase, Stop.")
        return

    r = reconstruct(session, model_path=args.model, phone=args.phone)
    print(f"\nSession {session.name}  |  phone {r['phone']}")
    if r["known"]:
        print(f"The model knows these keys: {' '.join(show(c) for c in r['known'])}")
    print()
    print(f"  {BOLD}You typed:{OFF}     {r['typed']}")
    print(f"  {BOLD}Model heard:{OFF}   {r['heard']}")
    if r.get("repaired"):
        print(f"  {BOLD}Decoder fixed:{OFF} {GREEN}{r['repaired']}{OFF}")
    print(f"                 {r['marks']}")
    acc = r["hits"] / max(1, r["total"])
    print(f"\n  Correct: {r['hits']}/{r['total']} key presses = {acc*100:.0f}%"
          f"   ({GREEN}^{OFF} right  {RED}x{OFF} wrong  {DIM}?{OFF} not heard  {DIM}-{OFF} key not in the model)")


if __name__ == "__main__":
    main()
