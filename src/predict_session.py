"""Real-life test: run the trained model on a recorded session and score it.

Record a fresh session on your laptop, then:

    python src/predict_session.py data/sessions/<session>

It loads models/best_classifier.pt, predicts every key press that was found in the
session's audio, and compares it with the true key. Because the session is a new
recording, this measures how the model does on real, unseen audio. Use a session the
model was NOT trained on.

Options:
    --source laptop    score only this source's samples
    --model <path>     use another checkpoint
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# These imports need the sys.path line above.
from src.classifier import IDX_TO_CLASS, KeystrokePredictor

SPEC_DIR = PROJECT_ROOT / "data" / "spectrograms"


def evaluate(session_dir: Path, model_path: str | None = None, source: str | None = None) -> dict:
    events = session_dir / "events.csv"
    if not events.exists():
        raise FileNotFoundError(f"No events.csv in {session_dir}. Record and stop the session first.")

    predictor = KeystrokePredictor(model_path=model_path)
    trained = set(predictor.classes) if predictor.classes else None

    rows = []
    with events.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row_src = row.get("source") or row.get("phone")
            if row["spectrogram"] and (not source or row_src == source):
                rows.append(row)
    if not rows:
        raise ValueError("No saved spectrograms in this session" + (f" for {source}." if source else "."))

    total = correct = skipped = 0
    per_key = defaultdict(lambda: [0, 0])     # label -> [correct, total]
    confused = Counter()                       # (true, predicted) -> count
    top3_hits = 0
    for row in rows:
        label = row["label"]
        spec = np.load(SPEC_DIR / row["spectrogram"]).astype(np.float32)
        probs = predictor.predict_probs(spec)
        pred, _ = predictor.predict_char(spec)
        if trained is not None and label not in trained:
            skipped += 1   # the model was never trained on this key; not a fair test
            continue
        total += 1
        per_key[label][1] += 1
        order = np.argsort(probs)[::-1]
        top3 = {IDX_TO_CLASS[int(i)] for i in order[:3]}
        if label in top3:
            top3_hits += 1
        if pred == label:
            correct += 1
            per_key[label][0] += 1
        else:
            confused[(label, pred)] += 1

    return {"total": total, "correct": correct, "skipped": skipped, "top3": top3_hits,
            "per_key": dict(per_key), "confused": confused,
            "trained_keys": sorted(trained) if trained else None}


def main() -> None:
    ap = argparse.ArgumentParser(description="Test the trained model on a recorded session.")
    ap.add_argument("session", type=Path, help="Session folder, e.g. data/sessions/s20261126-131332")
    ap.add_argument("--source", default=None, help="Score only this source (e.g. laptop)")
    ap.add_argument("--model", default=None, help="Checkpoint path (default models/best_classifier.pt)")
    args = ap.parse_args()

    r = evaluate(args.session, model_path=args.model, source=args.source)
    if r["trained_keys"]:
        print(f"Model trained on {len(r['trained_keys'])} keys: {''.join(r['trained_keys'])}")
    acc = r["correct"] / max(1, r["total"])
    top3 = r["top3"] / max(1, r["total"])
    print(f"\nReal-life test on {r['total']} key presses: {r['correct']} correct = {acc*100:.1f}%  "
          f"(top-3: {top3*100:.1f}%)")
    if r["skipped"]:
        print(f"Skipped {r['skipped']} presses of keys the model was not trained on.")

    print("\nPer-key accuracy:")
    for key in sorted(r["per_key"], key=lambda k: -r["per_key"][k][1]):
        hit, tot = r["per_key"][key]
        name = "space" if key == " " else key
        bar = "#" * int(np.rint(20 * hit / max(1, tot)))
        print(f"  {name:>6} : {hit:3d}/{tot:<3d} {100*hit/max(1,tot):5.0f}%  {bar}")

    if r["confused"]:
        print("\nMost common mistakes (true -> predicted):")
        for (t, p), n in r["confused"].most_common(8):
            tn = "space" if t == " " else t
            pn = "space" if p == " " else p
            print(f"  {tn:>6} -> {pn:<6} {n} times")


if __name__ == "__main__":
    main()
