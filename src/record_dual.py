"""Parallel two-microphone recorder for a dual-view laptop dataset.

Records the primary laptop mic and a secondary USB/external mic at the same
time, one key per run.

Step 1: see your input devices and their indices:
    python src/record_dual.py --list

Step 2: record one key from both mics (type that key ~40 times during the window):
    python src/record_dual.py --mic1 1 --mic2 3 --key a --seconds 20

It saves:
    data/keys-dual/mic1/a.wav
    data/keys-dual/mic2/a.wav

and prints the peak level of each mic. If one side is near 0, that mic is
muted or wrong, fix it before recording the rest.

NOTE: the two streams start within a few ms of each other but are NOT
sample-synchronized. This is for two-angle (dual-view) capture, matched by
click order, not for microsecond TDoA.
"""

import sys
import argparse
import threading
from pathlib import Path

import numpy as np

try:
    import sounddevice as sd
    import soundfile as sf
except Exception as e:
    print("Missing audio libs. Run: pip install sounddevice soundfile")
    raise

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SR = 44100


def list_devices():
    print("\nInput devices (use the number on the left as --mic1 / --mic2):\n")
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            print(f"  [{i}] {d['name']}  ({d['max_input_channels']} ch, {int(d['default_samplerate'])} Hz)")
    print()


def _record_one(device, seconds, sr, out, key):
    """Records one input device into out[key] as a mono float32 array."""
    frames = []

    def cb(indata, n, t, status):
        frames.append(indata.copy())

    try:
        with sd.InputStream(device=device, channels=1, samplerate=sr, dtype="float32", callback=cb):
            sd.sleep(int(seconds * 1000))
    except Exception as e:
        out[key] = ("error", str(e))
        return

    if frames:
        out[key] = ("ok", np.concatenate(frames, axis=0).flatten())
    else:
        out[key] = ("ok", np.zeros(1, dtype=np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="List input devices and exit")
    ap.add_argument("--mic1", type=int, help="Device index for primary laptop mic")
    ap.add_argument("--mic2", type=int, help="Device index for secondary mic")
    ap.add_argument("--key", help="Which key you will tap (a, q, space, sym_dot, ...)")
    ap.add_argument("--seconds", type=float, default=20, help="Recording length")
    args = ap.parse_args()

    if args.list or args.mic1 is None or args.mic2 is None or not args.key:
        list_devices()
        if not args.list:
            print("Give --mic1, --mic2 and --key. Example:")
            print("  python src/record_dual.py --mic1 1 --mic2 3 --key a --seconds 20")
        return

    out = {}
    t1 = threading.Thread(target=_record_one, args=(args.mic1, args.seconds, SR, out, "mic1"))
    t2 = threading.Thread(target=_record_one, args=(args.mic2, args.seconds, SR, out, "mic2"))

    print(f"\nRecording key '{args.key}' from both mics for {args.seconds:.0f}s.")
    print("Tap the key steadily now...\n")
    # start as close together as possible
    t1.start(); t2.start()
    t1.join(); t2.join()

    d1 = PROJECT_ROOT / "data" / "keys-dual" / "mic1"
    d2 = PROJECT_ROOT / "data" / "keys-dual" / "mic2"
    d1.mkdir(parents=True, exist_ok=True)
    d2.mkdir(parents=True, exist_ok=True)

    ok = True
    for name, folder in (("mic1", d1), ("mic2", d2)):
        status, data = out.get(name, ("error", "no data"))
        if status == "error":
            print(f"  {name} mic FAILED: {data}")
            ok = False
            continue
        peak = float(np.max(np.abs(data)))
        path = folder / f"{args.key}.wav"
        sf.write(str(path), data, SR)
        flag = "  <-- SILENT, check this mic" if peak < 0.01 else ""
        print(f"  {name} mic: peak {peak:.3f}  saved {path}{flag}")

    if ok:
        print("\nDone. Record the rest of your keys the same way (one key per run).")
        print("Both mics must stay in the same position for every key and for the demo.")


if __name__ == "__main__":
    main()
