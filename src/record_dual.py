"""Parallel two-microphone recorder for the dual-view dataset.

Records the PC mic and the phone mic (exposed as a PC input device via an app
like DroidCam or WO Mic) at the same time, one key per run.

Step 1: see your input devices and their indices:
    python src/record_dual.py --list

Step 2: record one key from both mics (type that key ~40 times during the window):
    python src/record_dual.py --pc 1 --phone 3 --key a --seconds 20

It saves:
    data/keys-dual/pc/a.wav
    data/keys-dual/phone/a.wav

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
    print("\nInput devices (use the number on the left as --pc / --phone):\n")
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
    ap.add_argument("--pc", type=int, help="Device index for the PC mic")
    ap.add_argument("--phone", type=int, help="Device index for the phone mic (virtual device)")
    ap.add_argument("--key", help="Which key you will tap (a, q, space, sym_dot, ...)")
    ap.add_argument("--seconds", type=float, default=20, help="Recording length")
    args = ap.parse_args()

    if args.list or args.pc is None or args.phone is None or not args.key:
        list_devices()
        if not args.list:
            print("Give --pc, --phone and --key. Example:")
            print("  python src/record_dual.py --pc 1 --phone 3 --key a --seconds 20")
        return

    out = {}
    tpc = threading.Thread(target=_record_one, args=(args.pc, args.seconds, SR, out, "pc"))
    tph = threading.Thread(target=_record_one, args=(args.phone, args.seconds, SR, out, "phone"))

    print(f"\nRecording key '{args.key}' from both mics for {args.seconds:.0f}s.")
    print("Tap the key steadily now...\n")
    # start as close together as possible
    tpc.start(); tph.start()
    tpc.join(); tph.join()

    pc_dir = PROJECT_ROOT / "data" / "keys-dual" / "pc"
    ph_dir = PROJECT_ROOT / "data" / "keys-dual" / "phone"
    pc_dir.mkdir(parents=True, exist_ok=True)
    ph_dir.mkdir(parents=True, exist_ok=True)

    ok = True
    for name, folder in (("pc", pc_dir), ("phone", ph_dir)):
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
