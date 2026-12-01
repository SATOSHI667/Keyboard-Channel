"""Labeled keystroke dataset from natural typing (dataset sessions of laptop_recorder.py).

In a dataset session, laptop_recorder.py records raw audio from the laptop
microphone alongside every key press on the laptop keyboard.
This module finds each key press in the audio and saves one spectrogram per press:

    data/sessions/<session>/session.json          audio source, typist, results
    data/sessions/<session>/input.jsonl           key presses from the control page (raw)
    data/sessions/<session>/<source>.wav          raw audio (<source>-2.wav after reconnect)
    data/sessions/<session>/<source>.chunks.csv   arrival time of each audio chunk
    data/sessions/<session>/keys.csv              each key press: physical key, label, time
    data/sessions/<session>/events.csv            each key press in each audio file
    data/spectrograms/<key>/<source>-<session>__<press>.npy

The label is the physical key (KeyboardEvent.code), so Shift+1 is labeled '1':
'!' and '1' are the same key and make the same sound. The same press number in
the file names of different audio channels is the same key press. load_multiview() puts
the views of one press together for a multi-input model.

Run the alignment again on a saved session (for example after a change here):
    python src/keystroke_dataset.py data/sessions/<session>
Show the key presses per key in all sessions:
    python src/keystroke_dataset.py --summary
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# These imports need the path above.
from src.signal_processing import (
    CLASSES,
    SAMPLE_RATE,
    compute_melspectrogram,
    detect_onsets,
    extract_click_slice,
    get_safe_class_name,
    is_valid_keystroke_click,
)

SESSIONS_DIR = PROJECT_ROOT / "data" / "sessions"
SPEC_DIR = PROJECT_ROOT / "data" / "spectrograms"

# Physical key (KeyboardEvent.code) -> class of the 68-class set. Keys without a class
# (Shift, Backspace, Enter, ...) are kept in keys.csv, but get no spectrogram.
CODE_TO_CLASS: dict[str, str] = {
    **{f"Key{c.upper()}": c for c in "abcdefghijklmnopqrstuvwxyz"},
    **{f"Digit{d}": d for d in "0123456789"},
    "Space": "space", "Minus": "-", "Equal": "=", "BracketLeft": "[", "BracketRight": "]",
    "Backslash": "\\", "Semicolon": ";", "Quote": "'", "Comma": ",", "Period": ".", "Slash": "/",
}
# Classes that natural typing cannot give: they share a physical key with another class.
SHIFTED_CLASSES = [c for c in CLASSES if c != "space" and c not in CODE_TO_CLASS.values()]

ENV_HOP = 44                 # 1 ms frames at 44.1 kHz for the attack envelope
HIGH_PASS_HZ = 1000          # key clicks are loud above 1 kHz; desk thumps and hum are not
LATENCY_SEARCH_MS = (-100, 600)
MIN_RISE_DB = 8.0            # a click raises the energy above 1 kHz by at least this much
PASS1_TOL_MS = 25
PASS2_TOL_MS = 8
DRIFT_WINDOW_S = 20.0
OVERLAP_MS = 15              # two presses closer than this cannot be separated
MIN_PRESSES_TO_ALIGN = 20
GOOD_MATCH = 0.8             # warn below this part of found key presses


@dataclass
class Line:
    """y = intercept + slope * x"""
    slope: float
    intercept: float

    def __call__(self, x):
        return self.intercept + self.slope * np.asarray(x, dtype=np.float64)

    def inverse(self, y):
        return (np.asarray(y, dtype=np.float64) - self.intercept) / self.slope


def fit_lower_envelope(x: np.ndarray, y: np.ndarray, nominal_slope: float, window: float,
                       max_drift: float = 1e-3) -> Line:
    """Line under the points y(x) that have the smallest delay.

    Each y is a time of arrival: the true time plus a delay that is never negative
    (network, buffers). The smallest delay in each window of x is almost constant,
    so a line through these minimums gives the clock offset and the clock drift.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size == 0:
        return Line(nominal_slope, 0.0)
    d = y - nominal_slope * x
    bins = np.floor((x - x[0]) / window).astype(np.int64)
    px, pd = [], []
    for b in np.unique(bins):
        idx = np.flatnonzero(bins == b)
        j = idx[np.argmin(d[idx])]
        px.append(x[j])
        pd.append(d[j])
    px, pd = np.array(px), np.array(pd)
    if px.size < 3:
        return Line(nominal_slope, float(np.min(d)))
    keep = np.ones(px.size, dtype=bool)
    for _ in range(3):
        c, a = np.polyfit(px[keep], pd[keep], 1)
        res = pd - (a + c * px)
        mad = np.median(np.abs(res[keep] - np.median(res[keep]))) + 1e-9
        new_keep = res <= np.median(res[keep]) + 4 * 1.4826 * mad  # windows with only late chunks out
        if new_keep.sum() < 3 or np.array_equal(new_keep, keep):
            break
        keep = new_keep
    if abs(c) > max_drift * abs(nominal_slope):
        c, a = 0.0, float(np.median(pd[keep]))
    return Line(nominal_slope + c, float(a))


def attack_envelope(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Energy rise above 1 kHz in dB, one value for each 1 ms frame.

    A key click makes a sharp rise. Its maximum is at the attack of the click.
    """
    from scipy.signal import butter, sosfilt
    hp = sosfilt(butter(4, HIGH_PASS_HZ, "highpass", fs=sr, output="sos"), audio)
    n = hp.size // ENV_HOP
    if n < 20:
        return np.zeros(max(n, 0), dtype=np.float32)
    frames = hp[: n * ENV_HOP].reshape(n, ENV_HOP)
    e = 10 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    cs = np.concatenate([[0.0], np.cumsum(e)])
    rise = np.zeros(n, dtype=np.float32)
    i = np.arange(15, n)
    rise[15:] = e[15:] - (cs[i - 2] - cs[i - 15]) / 13  # against the mean of 13 ms before
    return rise


def _local_peaks(env: np.ndarray, lo: int, hi: int, min_value: float) -> np.ndarray:
    lo, hi = max(lo, 1), min(hi, env.size - 1)
    if hi <= lo:
        return np.zeros(0, dtype=np.int64)
    w = env[lo - 1: hi + 1]
    mid = w[1:-1]
    peaks = np.flatnonzero((mid >= w[:-2]) & (mid > w[2:]) & (mid >= min_value))
    return peaks + lo


def estimate_latency(env: np.ndarray, predicted: np.ndarray) -> tuple[int, float]:
    """The constant delay (frames) between the predicted frame of a key press and its click.

    Returns the delay and the part of the key presses that have a click there.
    """
    lo_ms, hi_ms = LATENCY_SEARCH_MS
    hist = np.zeros(hi_ms - lo_ms + 1)
    for p in predicted:
        peaks = _local_peaks(env, int(p) + lo_ms, int(p) + hi_ms, MIN_RISE_DB)
        hist[peaks - int(p) - lo_ms] += 1
    smooth = np.convolve(hist, np.ones(5), mode="same")
    best = int(np.argmax(smooth))
    support = smooth[best] / max(len(predicted), 1)
    return best + lo_ms, float(support)


def _strongest(env: np.ndarray, center: int, tol: int) -> tuple[int, float]:
    lo, hi = max(center - tol, 0), min(center + tol + 1, env.size)
    if hi <= lo:
        return -1, -np.inf
    j = lo + int(np.argmax(env[lo:hi]))
    return j, float(env[j])


def _rolling_median(t: np.ndarray, r: np.ndarray, at: np.ndarray, half: float) -> np.ndarray:
    out = np.zeros(at.size)
    glob = float(np.median(r)) if r.size else 0.0
    for i, x in enumerate(at):
        m = np.abs(t - x) <= half
        out[i] = float(np.median(r[m])) if m.sum() >= 5 else glob
    return out


def _onset_near(audio: np.ndarray, attack: int, sr: int) -> int:
    """The onset that detect_onsets (the live decoder) finds for this click.

    Thus the slices for training start at the same place as the slices at decoding time.
    """
    lo = max(attack - int(0.1 * sr), 0)
    window = audio[lo: attack + int(0.1 * sr)]
    best, best_d = None, None
    for o in detect_onsets(window, sr=sr, min_delta=0.05):
        d = attack - (lo + o)  # the onset is a little before the attack
        if -0.005 * sr <= d <= 0.020 * sr and (best_d is None or abs(d) < best_d):
            best, best_d = lo + o, abs(d)
    return best if best is not None else max(attack - int(0.003 * sr), 0)


# --------------------------------------------------------------------------
# Session files
# --------------------------------------------------------------------------

def read_input(session_dir: Path) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Key presses and the clock samples (browser time, server time) of a session."""
    presses: dict[int, dict] = {}
    sent, recv = [], []
    path = session_dir / "input.jsonl"
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    m = json.loads(line)
                except json.JSONDecodeError:
                    continue  # last line of a crashed session
                if isinstance(m.get("sent"), (int, float)) and isinstance(m.get("recv_s"), (int, float)):
                    sent.append(m["sent"] / 1000.0)
                    recv.append(m["recv_s"])
                if m.get("type") == "key" and isinstance(m.get("press"), int):
                    presses[m["press"]] = {
                        "press": m["press"], "code": str(m.get("code", "")), "key": str(m.get("key", "")),
                        "down_ms": float(m.get("down", 0.0)), "up_ms": None,
                        "shift": bool(m.get("shift")), "meta": bool(m.get("meta") or m.get("ctrl") or m.get("alt")),
                    }
                elif m.get("type") == "up" and m.get("press") in presses:
                    presses[m["press"]]["up_ms"] = float(m.get("up", 0.0))
    order = np.argsort(sent)
    return [presses[k] for k in sorted(presses)], np.array(sent)[order], np.array(recv)[order]


def _read_chunks(path: Path) -> tuple[np.ndarray, np.ndarray]:
    ends, arrivals = [], []
    with path.open(encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) == 2 and row[0].isdigit():
                ends.append(int(row[0]))
                arrivals.append(float(row[1]))
    return np.array(ends, dtype=np.float64), np.array(arrivals, dtype=np.float64)


def _delete_spectrograms(spec_root: Path, prefixes: list[str]) -> None:
    for c in CLASSES:
        folder = spec_root / get_safe_class_name(c)
        if folder.is_dir():
            for prefix in prefixes:
                for old in folder.glob(f"{prefix}__*.npy"):
                    old.unlink()


def delete_session(session_dir: Path, spec_root: Path = SPEC_DIR) -> int:
    """Deletes a session folder and its spectrograms. Returns the number of deleted files."""
    meta = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
    sources = meta.get("sources") or meta.get("phones") or []
    prefixes = [f"{p}-{meta['id']}" for p in sources]
    count = 0
    for c in CLASSES:
        folder = spec_root / get_safe_class_name(c)
        if folder.is_dir():
            for prefix in prefixes:
                for old in folder.glob(f"{prefix}__*.npy"):
                    old.unlink()
                    count += 1
    for path in sorted(session_dir.rglob("*"), reverse=True):
        if path.is_file():
            path.unlink()
            count += 1
        else:
            path.rmdir()
    session_dir.rmdir()
    return count


# --------------------------------------------------------------------------
# Alignment and spectrograms
# --------------------------------------------------------------------------

def align_session(session_dir: Path, spec_root: Path = SPEC_DIR,
                  progress: Callable[[str], None] | None = None) -> dict:
    """Finds each key press in each audio file, saves the spectrograms and the reports.

    1. Browser clock -> server clock: lower envelope of (send time, arrival time) of
       the messages from the control page.
    2. Server clock -> sample of an audio file: lower envelope of (last sample, arrival
       time) of the audio chunks. This also corrects hardware clock drift.
    3. The constant delay of the audio stream (buffers) is the most frequent
       distance from the predicted sample to a click (histogram over all key presses).
    4. Each key press snaps to the strongest click attack near the prediction, first
       +-25 ms, then +-8 ms after a correction with the rolling median of the error.
    5. The slice starts where detect_onsets puts the onset.
    """
    import librosa

    say = progress or (lambda _text: None)
    session_dir = Path(session_dir)
    meta = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
    sid = meta["id"]
    sources = meta.get("sources") or meta.get("phones") or []
    presses, sent, recv = read_input(session_dir)
    browser = fit_lower_envelope(sent, recv, 1.0, 5.0)
    for p in presses:
        p["label"] = CODE_TO_CLASS.get(p["code"], "")
        p["t_s"] = float(browser(p["down_ms"] / 1000.0))
        p["up_s"] = float(browser(p["up_ms"] / 1000.0)) if p["up_ms"] is not None else None
    labeled = [p for p in presses if p["label"]]

    with (session_dir / "keys.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["press", "code", "key", "label", "t_s", "up_s", "shift", "modifier"])
        for p in presses:
            w.writerow([p["press"], p["code"], p["key"], p["label"], f"{p['t_s']:.4f}",
                        "" if p["up_s"] is None else f"{p['up_s']:.4f}", int(p["shift"]), int(p["meta"])])

    key_counts: dict[str, int] = {}
    for p in labeled:
        stem = get_safe_class_name(p["label"])
        key_counts[stem] = key_counts.get(stem, 0) + 1
    times = np.array([p["t_s"] for p in labeled])

    _delete_spectrograms(spec_root, [f"{name}-{sid}" for name in sources])
    rows: list[dict] = []
    results: dict[str, dict] = {}
    for name in sources:
        segs = [s for s in meta.get("segments", []) if (s.get("source") or s.get("phone")) == name]
        res = {"presses": len(labeled), "found": 0, "spectrograms": 0, "latency_ms": None,
               "spread_ms": None, "drift_ppm": None, "valid_clicks": 0, "warnings": []}
        results[name] = res
        status = {p["press"]: "no_audio" for p in labeled}
        if not segs:
            res["warnings"].append("No audio from this source.")
        for seg in segs:
            say(f"{name}: reading {seg['file']}")
            audio, sr = sf.read(str(session_dir / seg["file"]), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            ends, arrivals = _read_chunks(session_dir / seg["chunks"])
            if audio.size == 0 or ends.size < 2:
                continue
            clock = fit_lower_envelope(ends, arrivals, 1.0 / sr, 2.0 * sr)
            res["drift_ppm"] = round((1.0 / (clock.slope * sr) - 1.0) * 1e6, 1)  # + : clock fast
            in_seg = (times >= arrivals[0] - 1.0) & (times <= arrivals[-1])
            idx = np.flatnonzero(in_seg)
            if idx.size == 0:
                continue
            pred_native = clock.inverse(times[idx])
            ok = (pred_native >= 0) & (pred_native < audio.size)
            idx, pred_native = idx[ok], pred_native[ok]
            for i in idx:
                status[labeled[i]["press"]] = "no_click"
            if idx.size < MIN_PRESSES_TO_ALIGN:
                res["warnings"].append(f"{seg['file']}: only {idx.size} key presses, at least "
                                       f"{MIN_PRESSES_TO_ALIGN} are necessary to find the delay.")
                continue

            say(f"{name}: finding {idx.size} key presses")
            audio44 = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE) if sr != SAMPLE_RATE else audio
            env = attack_envelope(audio44)
            pred = pred_native * SAMPLE_RATE / sr / ENV_HOP  # frames of 1 ms
            latency, support = estimate_latency(env, pred)
            res["latency_ms"] = latency
            q = np.round(pred).astype(np.int64) + latency

            first = [_strongest(env, int(c), PASS1_TOL_MS) for c in q]
            r_ok = np.array([v >= MIN_RISE_DB for _, v in first])
            resid = np.array([j - c for (j, _), c in zip(first, q)], dtype=np.float64)
            t_idx = times[idx]
            corr = (_rolling_median(t_idx[r_ok], resid[r_ok], t_idx, DRIFT_WINDOW_S / 2)
                    if r_ok.any() else np.zeros(q.size))
            if r_ok.sum() >= 5:
                spread = resid[r_ok] - corr[r_ok]
                res["spread_ms"] = round(float(np.median(np.abs(spread))), 1)
            second = [_strongest(env, int(np.rint(c + k)), PASS2_TOL_MS) for c, k in zip(q, corr)]
            attack = np.array([j for j, _ in second])
            rise = np.array([v for _, v in second])
            found = rise >= MIN_RISE_DB - 2

            # Two presses on the same click cannot be told apart: drop both.
            order = np.argsort(attack)
            for a_, b_ in itertools.pairwise(order):
                if found[a_] and found[b_] and attack[b_] - attack[a_] < OVERLAP_MS:
                    found[a_] = found[b_] = False
                    status[labeled[idx[a_]]["press"]] = status[labeled[idx[b_]]["press"]] = "overlap"

            say(f"{name}: making spectrograms")
            for k, i in enumerate(idx):
                p = labeled[i]
                row = {"press": p["press"], "source": name, "file": seg["file"], "label": p["label"],
                       "t_s": round(float(times[i]), 4), "rise_db": round(float(rise[k]), 1),
                       "onset_sample": "", "onset_s": "", "valid_click": "", "spectrogram": ""}
                if found[k]:
                    onset44 = _onset_near(audio44, int(attack[k]) * ENV_HOP, SAMPLE_RATE)
                    piece = extract_click_slice(audio44, onset44, sr=SAMPLE_RATE)
                    spec = compute_melspectrogram(piece, sr=SAMPLE_RATE)
                    stem = get_safe_class_name(p["label"])
                    folder = spec_root / stem
                    folder.mkdir(parents=True, exist_ok=True)
                    out = folder / f"{name}-{sid}__{p['press']:05d}.npy"
                    np.save(out, spec)
                    valid = bool(is_valid_keystroke_click(piece, sr=SAMPLE_RATE))
                    row.update({"onset_sample": int(np.rint(onset44 * sr / SAMPLE_RATE)),
                                "onset_s": round(onset44 / SAMPLE_RATE, 4), "valid_click": int(valid),
                                "spectrogram": out.relative_to(spec_root).as_posix()})
                    status[p["press"]] = "ok"
                    res["found"] += 1
                    res["spectrograms"] += 1
                    res["valid_clicks"] += int(valid)
                rows.append(row)
            if support < 0.5:
                res["warnings"].append(
                    f"{seg['file']}: the delay is not clear (only {support:.0%} of the key presses agree). "
                    "Type harder, or position the laptop microphone closer to the keyboard.")

        if labeled:
            share = res["found"] / len(labeled)
            res["found_share"] = round(share, 3)
            if share < GOOD_MATCH and segs:
                res["warnings"].append(f"Only {share:.0%} of the key presses were found in the audio.")
        res["status_counts"] = {s: list(status.values()).count(s) for s in sorted(set(status.values()))}

    with (session_dir / "events.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["press", "source", "file", "label", "t_s", "rise_db", "onset_sample", "onset_s",
                  "valid_click", "spectrogram"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in sorted(rows, key=lambda r: (r["press"], r["source"])):
            w.writerow(row)

    meta["presses"] = len(presses)
    meta["labeled_presses"] = len(labeled)
    meta["key_counts"] = key_counts
    meta["results"] = results
    meta["clock_browser_ppm"] = round((browser.slope - 1.0) * 1e6, 1)
    (session_dir / "session.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def load_multiview(session_dirs: list[Path], sources: tuple[str, ...] = ("laptop",),
                   spec_root: Path = SPEC_DIR) -> dict:
    """All audio views of each key press, for a model that uses multiple channels at once.

    Returns X (N, channels, 64, 32), y (N,) index in CLASSES, mask (N, channels) True where
    the view exists, groups (N,) session id (split train/test by session, not at random).
    """
    xs, ys, masks, groups = [], [], [], []
    for d in session_dirs:
        d = Path(d)
        sid = json.loads((d / "session.json").read_text(encoding="utf-8"))["id"]
        by_press: dict[int, dict[str, str]] = {}
        labels: dict[int, str] = {}
        with (d / "events.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["spectrogram"]:
                    src_name = row.get("source") or row.get("phone")
                    if src_name:
                        by_press.setdefault(int(row["press"]), {})[src_name] = row["spectrogram"]
                    labels[int(row["press"])] = row["label"]
        for press in sorted(by_press):
            views = np.zeros((len(sources), 64, 32), dtype=np.float32)
            mask = np.zeros(len(sources), dtype=bool)
            for k, src_name in enumerate(sources):
                rel = by_press[press].get(src_name)
                if rel:
                    views[k] = np.load(spec_root / rel)
                    mask[k] = True
            xs.append(views)
            ys.append(CLASSES.index(labels[press]))
            masks.append(mask)
            groups.append(sid)
    if not xs:
        return {"X": np.zeros((0, len(sources), 64, 32), np.float32), "y": np.zeros(0, np.int64),
                "mask": np.zeros((0, len(sources)), bool), "groups": np.array([]), "sources": list(sources)}
    return {"X": np.stack(xs), "y": np.array(ys), "mask": np.stack(masks), "groups": np.array(groups),
            "sources": list(sources)}


def list_sessions(root: Path = SESSIONS_DIR) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if (p / "session.json").is_file())


def summary(root: Path = SESSIONS_DIR) -> dict:
    """Key presses per key (stem) and minutes of typing in all sessions."""
    presses: dict[str, int] = {}
    minutes = 0.0
    sessions = 0
    for d in list_sessions(root):
        try:
            meta = json.loads((d / "session.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        sessions += 1
        minutes += float(meta.get("duration_s") or 0) / 60
        for stem, n in (meta.get("key_counts") or {}).items():
            presses[stem] = presses.get(stem, 0) + int(n)
    return {"sessions": sessions, "minutes": round(minutes, 1), "presses": presses}


def main() -> None:
    ap = argparse.ArgumentParser(description="Align the key presses of dataset sessions and make spectrograms.")
    ap.add_argument("sessions", nargs="*", type=Path, help="Session folders (data/sessions/<session>)")
    ap.add_argument("--all", action="store_true", help="Align all sessions again")
    ap.add_argument("--summary", action="store_true", help="Show the key presses per key in all sessions")
    args = ap.parse_args()

    if args.summary:
        s = summary()
        print(f"{s['sessions']} sessions, {s['minutes']} minutes of typing")
        for c in CLASSES:
            stem = get_safe_class_name(c)
            if stem in s["presses"]:
                print(f"  {c if c != 'space' else 'space':>6}  {s['presses'][stem]}")
        return
    dirs = list_sessions() if args.all else args.sessions
    if not dirs:
        ap.print_help()
        return
    for d in dirs:
        meta = align_session(d, progress=lambda text: print("  " + text))
        print(f"{meta['id']}: {meta['labeled_presses']} labeled key presses")
        for name, r in meta["results"].items():
            print(f"  {name}: {r['found']} found, delay {r['latency_ms']} ms, spread {r['spread_ms']} ms, "
                  f"drift {r['drift_ppm']} ppm {'; '.join(r['warnings'])}")


if __name__ == "__main__":
    main()
