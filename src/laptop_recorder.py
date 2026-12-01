"""Laptop microphone audio recorder and dataset session builder.

Captures raw uncompressed microphone audio directly from the laptop via
``sounddevice`` alongside exact physical key-press timestamps on the local
control panel (``http://localhost:8000/control``). After each dataset session,
``src/keystroke_dataset.py`` aligns key presses with audio clicks and exports
``64 x 32`` Mel-spectrograms for ``src/classifier.py``:

    data/sessions/<session>/laptop.wav                     (24-bit raw PCM)
    data/sessions/<session>/laptop.chunks.csv              (chunk timing)
    data/sessions/<session>/input.jsonl                    (key-press log)
    data/spectrograms/<key>/laptop-<session>__<press>.npy  (64 x 32 spectrograms)

Usage:
    python src/laptop_recorder.py
    python src/laptop_recorder.py --mic 1        # pick a specific input device
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import socket
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO

import numpy as np
import soundfile as sf
import uvicorn
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# These imports need the path above.
from src.extract_clicks import extract_file
from src.keystroke_dataset import (
    CODE_TO_CLASS,
    SESSIONS_DIR,
    SHIFTED_CLASSES,
    align_session,
    delete_session,
)
from src.keystroke_dataset import summary as dataset_summary
from src.signal_processing import CLASSES, get_safe_class_name

DEFAULT_OUT = PROJECT_ROOT / "data" / "keys-dual"
DEFAULT_SPEC = PROJECT_ROOT / "data" / "spectrograms"
HTTP_PORT = 8000

CHUNK_SAMPLES = 2048          # samples per PortAudio callback (~46 ms at 44.1 kHz)
LEAD_IN_S = 0.5               # audio before this is not kept (sound of the Start click / Enter key)
MANUAL_STOP_TRIM_S = 0.3      # cut from the end on a manual Stop (sound of the Stop click)
MAX_TAKE_S = 600              # a take stops itself after 10 minutes
MIN_COVERAGE = 0.95           # less audio than this part of the take gives a warning
SILENCE_PEAK = 0.01           # same limit as extract_clicks.py
CLIP_PEAK = 0.999
LEVEL_HOLD_S = 0.3            # the control panel meter holds a peak this long
STALL_S = 1.0                 # no audio for this long: microphone stream stalled
PROGRESS_CACHE_S = 1.0
MAX_SESSION_S = 1800          # a dataset session stops itself after 30 minutes
PRESS_TARGET = 150            # key presses per key for letters and space (docs/DATASET.md)
PRESS_TARGET_OTHER = 50       # digits and punctuation
DATASET_CACHE_S = 2.0

TAG_RE = re.compile(r"^[a-z0-9_]{1,24}$")
SAFE_STEMS = {get_safe_class_name(c): c for c in CLASSES}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def parse_key(raw: str) -> tuple[str, str]:
    """Returns (file base name, class label) for a key typed in the control panel.

    Accepts a character ('a', '.', ' '), a safe name ('space', 'sym_dot') and an
    optional tag after a hyphen ('e-shield' -> e-shield.wav, class 'e').
    extract_clicks.py reads the class from the part before the first hyphen.
    """
    if raw == " ":
        raw = "space"
    raw = raw.strip()
    if not raw:
        raise ValueError("Type the key to record.")

    key, tag = raw, None
    if len(raw) > 1 and raw.lower() not in SAFE_STEMS:
        cut = raw.find("-", 1)
        if cut != -1:
            key, tag = raw[:cut], raw[cut + 1:].lower()

    if len(key) == 1:
        key = key.lower()
        if key not in CLASSES:
            raise ValueError(f"'{key}' is not one of the {len(CLASSES)} keys.")
        stem = get_safe_class_name(key)
    elif key.lower() in SAFE_STEMS:
        stem = key.lower()
    else:
        raise ValueError(f"'{key}' is not a key. Use a character or a name such as space or sym_dot.")

    if tag is None:
        return stem, SAFE_STEMS[stem]
    if not TAG_RE.match(tag):
        raise ValueError("The tag after '-' can contain only a-z, 0-9 and _.")
    return f"{stem}-{tag}", SAFE_STEMS[stem]


def key_of_file(path: Path) -> str | None:
    """Safe class name of a recording, with the same rule as extract_clicks.py."""
    stem = path.stem.strip().lower()
    if stem in CLASSES:
        return get_safe_class_name(stem)
    if stem in SAFE_STEMS:
        return stem
    head = stem.split("-")[0]
    return head if head in SAFE_STEMS else None


def next_free_path(folder: Path, base: str) -> Path:
    """folder/base.wav, or base-2.wav, base-3.wav, ... if it exists. Never overwrites."""
    path = folder / f"{base}.wav"
    n = 2
    while path.exists():
        path = folder / f"{base}-{n}.wav"
        n += 1
    return path


def display_path(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if os.name == "posix":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return True
    return False


def warm_up_spectrograms() -> None:
    """Runs the spectrogram code once, so the first real take is not slow (~2 s of JIT)."""
    try:
        sr = 48000
        t = np.arange(int(0.6 * sr)) / sr
        audio = np.zeros_like(t)
        start = int(0.2 * sr)
        audio[start:] = 0.5 * np.exp(-(t[start:] - t[start]) / 0.005) * np.sin(2 * np.pi * 3000 * t[start:])
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "a.wav"
            sf.write(str(wav), audio, sr, subtype="PCM_24")
            extract_file(wav, Path(tmp) / "spec")
    except Exception as e:  # noqa: BLE001 - only a warm-up; a real take shows the error
        log(f"Spectrogram warm-up failed: {e}")


def log(message: str) -> None:
    print(time.strftime("%H:%M:%S"), message, flush=True)


def _text_similarity_pct(actual: str, predicted: str) -> float | None:
    """Character-level similarity (0-100%) via edit distance, or None when actual is empty."""
    a, b = actual.lower(), predicted.lower()
    if not a:
        return None
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return round((1.0 - dp[m] / max(n, m)) * 100.0, 1)


# --------------------------------------------------------------------------
# Recorder state
# --------------------------------------------------------------------------

@dataclass(eq=False)
class AudioSource:
    """One active laptop microphone audio stream."""
    name: str
    sample_rate: int
    settings: dict
    device_label: str
    transport: str
    device_id: str = ""
    connected_at: float = field(default_factory=time.monotonic)
    last_audio_at: float = 0.0
    level: float = 0.0
    level_at: float = 0.0


def _default_input_index(sd) -> int | None:
    """Returns the active default input device index across sounddevice versions."""
    try:
        return int(sd.query_devices(kind="input")["index"])
    except Exception:  # noqa: BLE001
        pair = sd.default.device
        idx = pair[0] if hasattr(pair, "__getitem__") else pair
        return int(idx) if idx is not None and int(idx) >= 0 else None


def list_input_devices() -> list[dict]:
    """Lists available microphone input devices via sounddevice."""
    try:
        import sounddevice as sd
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()
        default_in = _default_input_index(sd)
    except Exception:  # noqa: BLE001
        return []

    out: list[dict] = []
    fallback: list[dict] = []
    for idx, dev in enumerate(devices):
        if int(dev.get("max_input_channels", 0)) <= 0:
            continue
        host_name = str(hostapis[int(dev["hostapi"])]["name"])
        item = {
            "index": int(idx),
            "name": str(dev["name"]),
            "hostapi": host_name,
            "sample_rate": int(round(float(dev.get("default_samplerate") or 44100))),
            "default": idx == default_in,
        }
        # Windows WDM-KS drivers often reject non-exclusive mono float32; keep as fallback only.
        if "WDM-KS" in host_name:
            fallback.append(item)
        else:
            out.append(item)
    chosen = out if out else fallback
    chosen.sort(key=lambda d: (not d["default"], d["index"]))
    return chosen


class LaptopMic:
    """Streams uncompressed mono PCM audio from the laptop's microphone into Recorder."""

    def __init__(self, recorder: "Recorder", device_idx: int | None = None, name: str = "laptop"):
        self.recorder = recorder
        self.device_idx = device_idx
        self.name = name
        self.source: AudioSource | None = None
        self.devices: list[dict] = []
        self.error: str | None = None
        self._stream = None
        self._loop: asyncio.AbstractEventLoop | None = None

    @staticmethod
    def _pick_sample_rate(sd, dev_idx: int) -> int:
        try:
            sd.check_input_settings(device=dev_idx, samplerate=44100, channels=1, dtype="float32")
            return 44100
        except Exception:  # noqa: BLE001
            info = sd.query_devices(dev_idx)
            return int(round(float(info.get("default_samplerate") or 44100)))

    async def start(self, device_idx: int | None = None) -> None:
        self._loop = asyncio.get_running_loop()
        self.devices = list_input_devices()
        self.stop()
        self.error = None

        try:
            import sounddevice as sd
        except Exception as e:  # noqa: BLE001
            self.error = f"sounddevice unavailable: {e}"
            log(f"Laptop mic error: {self.error}")
            return

        if device_idx is None:
            default_in = _default_input_index(sd)
            if default_in is not None and int(default_in) >= 0:
                device_idx = int(default_in)
            elif self.devices:
                device_idx = int(self.devices[0]["index"])
            else:
                self.error = "No input microphone found on this laptop."
                log(f"Laptop mic error: {self.error}")
                return

        try:
            info = sd.query_devices(device_idx)
            if int(info.get("max_input_channels", 0)) <= 0:
                raise ValueError(f"Device #{device_idx} ({info['name']}) has no input channels.")
            hostapis = sd.query_hostapis()
            host_name = str(hostapis[int(info["hostapi"])]["name"])
            sr = self._pick_sample_rate(sd, device_idx)
            dev_label = f"{info['name']} [{host_name}]"
            source = AudioSource(
                name=self.name,
                sample_rate=sr,
                settings={
                    "echoCancellation": False,
                    "noiseSuppression": False,
                    "autoGainControl": False,
                    "sampleRate": sr,
                    "channelCount": 1,
                },
                device_label=dev_label,
                transport="Laptop Mic",
                device_id=f"local:{device_idx}",
            )
            loop = self._loop

            def _audio_cb(indata, _frames, _time_info, _status) -> None:
                raw = np.ascontiguousarray(indata[:, 0], dtype="<f4").tobytes()
                try:
                    loop.call_soon_threadsafe(self.recorder.on_audio, source, raw)
                except RuntimeError:
                    pass

            stream = sd.InputStream(
                device=device_idx,
                samplerate=sr,
                channels=1,
                dtype="float32",
                blocksize=CHUNK_SAMPLES,
                callback=_audio_cb,
            )
            stream.start()
            self._stream = stream
            self.device_idx = int(device_idx)
            self.source = source
            self.recorder.register_source(source)
        except Exception as e:  # noqa: BLE001
            self.stop()
            self.error = f"Could not open microphone #{device_idx}: {e}"
            log(f"Laptop mic error: {self.error}")

    async def switch(self, device_idx: int) -> None:
        if self.recorder.take is not None or self.recorder.session is not None or self.recorder.live is not None:
            raise ValueError("Stop the active recording before switching the microphone.")
        await self.start(device_idx=int(device_idx))
        if self.error:
            raise ValueError(self.error)

    def stop(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:  # noqa: BLE001
                pass
        source, self.source = self.source, None
        if source is not None:
            self.recorder.unregister_source(source)


@dataclass(eq=False)
class Track:
    """Audio of one input source in one take."""
    source: AudioSource
    chunks: list = field(default_factory=list)
    samples: int = 0
    peak: float = 0.0
    lost_connection: bool = False


@dataclass(eq=False)
class Take:
    number: int
    base: str                 # file name without .wav, e.g. 'a' or 'e-shield'
    label: str                # class, e.g. 'a' or '.'
    seconds: float            # 0 = until Stop
    armed_at: float
    starts_at: float          # audio before this time is not kept
    tracks: dict[str, Track]


@dataclass(eq=False)
class Segment:
    """Audio of one stream segment in a dataset session."""
    source: AudioSource
    file: str
    writer: sf.SoundFile
    chunks: TextIO            # <file>.chunks.csv: last sample of each chunk, arrival time
    samples: int = 0
    peak: float = 0.0
    lost: bool = False

    def close(self) -> None:
        if not self.writer.closed:
            self.writer.close()
        if not self.chunks.closed:
            self.chunks.close()


@dataclass(eq=False)
class Session:
    """A dataset session: laptop microphone records, every key press is a label."""
    id: str
    folder: Path
    t0: float                 # monotonic time of the start; all times in the files count from here
    meta: dict
    sources: list[str]
    input: TextIO             # input.jsonl: key presses and clock samples from the control page
    segments: dict[str, list[Segment]] = field(default_factory=dict)
    presses: int = 0
    key_counts: dict[str, int] = field(default_factory=dict)
    down: dict[str, int] = field(default_factory=dict)   # physical key -> press number (for key up)
    last_key: str = ""
    focus_lost: int = 0


class Recorder:
    def __init__(self, out_root: Path, spec_root: Path, sessions_root: Path = SESSIONS_DIR):
        self.out_root = out_root
        self.spec_root = spec_root
        self.sessions_root = sessions_root
        self.session: Session | None = None
        self.last_session: dict | None = None
        self.processing: dict | None = None
        self._session_timer: asyncio.Task | None = None
        self._dataset: dict = {}
        self._dataset_at = -math.inf
        self.sources: dict[str, AudioSource] = {}
        self.take: Take | None = None
        self.last: dict | None = None
        self.take_count = 0
        self._last_files: list[Path] = []
        self._timer: asyncio.Task | None = None
        self._save_lock = asyncio.Lock()
        self._progress: dict = {}
        self._progress_at = -math.inf
        self.live: dict | None = None
        self.last_decode: dict | None = None
        self._live_task: asyncio.Task | None = None
        self.local_mic: LaptopMic | None = None

    # -- sources ------------------------------------------------------------

    def register_source(self, source: AudioSource) -> None:
        self.sources[source.name] = source
        log(f"{source.name} connected ({source.transport}, {source.sample_rate} Hz)")

    def unregister_source(self, source: AudioSource) -> None:
        if self.sources.get(source.name) is source:
            del self.sources[source.name]
            log(f"{source.name} disconnected")
        track = self._track_of(source)
        if track is not None:
            track.lost_connection = True
        seg = self._segment_of(source)
        if seg is not None:
            seg.lost = True
            seg.close()
            log(f"Session {self.session.id}: {source.name} stopped; file {seg.file} closed")

    def on_audio(self, source: AudioSource, data: bytes) -> None:
        if not data or len(data) % 4:
            return
        samples = np.frombuffer(data, dtype="<f4")
        peak = float(np.max(np.abs(samples)))
        now = time.monotonic()
        source.last_audio_at = now
        if peak >= source.level or now - source.level_at > LEVEL_HOLD_S:
            source.level, source.level_at = peak, now

        track = self._track_of(source)
        if track is not None and not track.lost_connection and now >= self.take.starts_at:
            track.chunks.append(samples)
            track.samples += samples.size
            track.peak = max(track.peak, peak)

        session = self.session
        if session is not None and source.name in session.sources:
            seg = self._segment_of(source)
            if seg is None:
                seg = self._open_segment(session, source)
            if not seg.lost:
                seg.writer.write(samples)
                seg.samples += samples.size
                seg.peak = max(seg.peak, peak)
                seg.chunks.write(f"{seg.samples},{now - session.t0:.6f}\n")

        live = self.live
        if live is not None and live["on"] and source.name == live["source"]:
            live["pending"].append(samples)
            live["fed"] += int(samples.size)

    def _segment_of(self, source: AudioSource) -> Segment | None:
        session = self.session
        if session is None:
            return None
        segs = session.segments.get(source.name)
        return segs[-1] if segs and segs[-1].source is source else None

    def _open_segment(self, session: Session, source: AudioSource) -> Segment:
        segs = session.segments[source.name]
        file = f"{source.name}.wav" if not segs else f"{source.name}-{len(segs) + 1}.wav"
        writer = sf.SoundFile(str(session.folder / file), "w", samplerate=source.sample_rate,
                              channels=1, subtype="PCM_24")
        chunks = (session.folder / f"{Path(file).stem}.chunks.csv").open("w", encoding="utf-8", newline="")
        seg = Segment(source, file, writer, chunks)
        segs.append(seg)
        if len(segs) > 1:
            log(f"Session {session.id}: {source.name} restarted; new file {file}")
        return seg

    def _track_of(self, source: AudioSource) -> Track | None:
        take = self.take
        if take is None:
            return None
        track = take.tracks.get(source.name)
        return track if track is not None and track.source is source else None

    # -- takes --------------------------------------------------------------

    async def start(self, key_raw: str, seconds: float) -> None:
        if self.take is not None:
            raise ValueError("A take is running. Click Stop first.")
        if self.session is not None:
            raise ValueError("A dataset session is running. Stop it first.")
        if self.live is not None:
            raise ValueError("The audio decoder is running. Stop it first.")
        base, label = parse_key(key_raw)
        if not math.isfinite(seconds) or not 0 <= seconds <= MAX_TAKE_S:
            raise ValueError(f"Seconds must be from 0 to {MAX_TAKE_S}.")
        if not self.sources:
            raise ValueError("No microphone is connected.")

        now = time.monotonic()
        self.take_count += 1
        take = Take(
            number=self.take_count, base=base, label=label, seconds=seconds,
            armed_at=now, starts_at=now + LEAD_IN_S,
            tracks={name: Track(src) for name, src in self.sources.items()},
        )
        self.take = take
        self._timer = asyncio.create_task(self._auto_stop(take, LEAD_IN_S + (seconds or MAX_TAKE_S)))
        log(f"Take {take.number}: recording '{base}' on {', '.join(take.tracks)}")

    async def _auto_stop(self, take: Take, delay: float) -> None:
        await asyncio.sleep(delay)
        if self.take is take:
            await self.stop(manual=False)

    async def stop(self, manual: bool = True) -> None:
        take = self.take
        if take is None:
            raise ValueError("Nothing is recording.")
        self.take = None
        ended_at = time.monotonic()
        if self._timer is not None and self._timer is not asyncio.current_task():
            self._timer.cancel()
        self._timer = None

        trim_s = MANUAL_STOP_TRIM_S if manual else 0.0
        duration = max(0.0, ended_at - take.starts_at - trim_s)
        async with self._save_lock:
            results, files = await run_in_threadpool(self._save, take, duration, trim_s)
        self._progress_at = -math.inf
        self._last_files = files
        self.last = {"number": take.number, "key": take.label, "base": take.base,
                     "results": results, "deleted": False}

    async def delete_last(self, number: int) -> None:
        """Deletes the WAV files and spectrograms of the last take."""
        last = self.last
        if last is None or last["number"] != number or last["deleted"]:
            raise ValueError("This take cannot be deleted any more.")
        files, self._last_files = self._last_files, []

        def remove() -> int:
            count = 0
            for path in files:
                try:
                    path.unlink()
                    count += 1
                except FileNotFoundError:
                    pass
            return count

        async with self._save_lock:
            count = await run_in_threadpool(remove)
        last["deleted"] = True
        self._progress_at = -math.inf
        log(f"Take {number}: deleted {count} files (WAV and spectrograms)")

    def _save(self, take: Take, duration: float, trim_s: float) -> tuple[list[dict], list[Path]]:
        results, files = [], []
        class_dir = self.spec_root / get_safe_class_name(take.label)
        for name, track in sorted(take.tracks.items()):
            sr = track.source.sample_rate
            result = {"source": name, "path": None, "seconds": 0.0, "sample_rate": sr,
                      "peak": round(track.peak, 4), "clicks": None, "sounds": None, "warnings": []}
            results.append(result)
            audio = np.concatenate(track.chunks) if track.chunks else np.zeros(0, dtype=np.float32)
            if trim_s and not track.lost_connection:
                audio = audio[:max(0, audio.size - int(trim_s * sr))]
            if audio.size == 0:
                result["warnings"].append("No audio arrived. Nothing saved.")
                log(f"Take {take.number}: {name} sent no audio, nothing saved")
                continue

            folder = self.out_root / name
            folder.mkdir(parents=True, exist_ok=True)
            path = next_free_path(folder, take.base)
            sf.write(str(path), audio, sr, subtype="PCM_24")
            files.append(path)
            result["path"] = display_path(path)
            result["seconds"] = round(audio.size / sr, 2)

            if track.peak >= SILENCE_PEAK:
                prefix = f"{name}-{path.stem}"
                try:
                    extracted = extract_file(path, self.spec_root, prefix=prefix)
                    result["clicks"] = int(extracted.get("saved", 0))
                    result["sounds"] = int(extracted.get("onsets", 0))
                    files.extend(sorted(class_dir.glob(f"{prefix}__*.npy")))
                    if not result["clicks"]:
                        result["warnings"].append(
                            "No sound passed the click filter, so there are no spectrograms. "
                            "Tap harder, or check the microphone gain.")
                except Exception as e:  # noqa: BLE001 - the control panel shows it; the WAV is kept
                    result["warnings"].append(f"Spectrograms failed: {e}")

            missing_s = duration - audio.size / sr
            if track.lost_connection:
                result["warnings"].append("The microphone stopped during the take. The file stops there.")
            elif duration > 0 and audio.size < MIN_COVERAGE * duration * sr and missing_s > 0.5:
                result["warnings"].append(
                    f"{missing_s:.1f} s of audio did not arrive. Check the microphone input.")
            if track.peak < SILENCE_PEAK:
                result["warnings"].append("Almost silent. Check the microphone selection and position.")
            elif track.peak >= CLIP_PEAK:
                result["warnings"].append("The audio clips. Lower the microphone gain.")
            extra = f" - {'; '.join(result['warnings'])}" if result["warnings"] else ""
            clicks = f", {result['clicks']} spectrograms" if result["clicks"] is not None else ""
            log(f"Take {take.number}: saved {result['path']} ({result['seconds']} s, "
                f"peak {track.peak:.3f}{clicks}){extra}")
        return results, files

    # -- dataset sessions ---------------------------------------------------

    async def start_session(self, typist: str, note: str, keys: list | None = None, target: int = 0) -> None:
        if self.take is not None:
            raise ValueError("A take is running. Click Stop first.")
        if self.session is not None:
            raise ValueError("A dataset session is running.")
        if self.live is not None:
            raise ValueError("The audio decoder is running. Stop it first.")
        if not self.sources:
            raise ValueError("No microphone is connected.")
        sid = "s" + time.strftime("%Y%m%d-%H%M%S")
        folder = self.sessions_root / sid
        n = 2
        while folder.exists():
            folder = self.sessions_root / f"{sid}-{n}"
            n += 1
        folder.mkdir(parents=True)
        sid = folder.name
        names = sorted(self.sources)
        meta = {
            "id": sid, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "typist": typist[:80], "note": note[:300],
            "sources": names,
            "source_info": {n_: {"sample_rate": s.sample_rate, "settings": s.settings, "device_label": s.device_label,
                                 "transport": s.transport} for n_, s in sorted(self.sources.items())},
            "segments": [], "duration_s": None,
        }
        if isinstance(keys, list) and keys:  # focused mini session: only these keys
            meta["focus_keys"] = [str(k)[:32] for k in keys][:68]
            meta["focus_target"] = int(target) if isinstance(target, (int, float)) else 0
        (folder / "session.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        session = Session(
            id=sid, folder=folder, t0=time.monotonic(), meta=meta, sources=names,
            input=(folder / "input.jsonl").open("a", encoding="utf-8", buffering=1),
            segments={name: [] for name in names},
        )
        self.session = session
        self._session_timer = asyncio.create_task(self._auto_stop_session(session))
        log(f"Session {sid}: dataset recording on {', '.join(names)}"
            + (f" (typist {meta['typist']})" if meta["typist"] else ""))

    async def _auto_stop_session(self, session: Session) -> None:
        await asyncio.sleep(MAX_SESSION_S)
        if self.session is session:
            log(f"Session {session.id}: {MAX_SESSION_S // 60} minutes reached, stopping")
            await self.stop_session()

    def on_input(self, message: dict, recv: float) -> None:
        """A message from the control page: key down, key up, ping or focus change."""
        session = self.session
        if session is None or not isinstance(message, dict):
            return
        kind = message.get("type")
        sent = message.get("sent")
        if not isinstance(sent, (int, float)) or isinstance(sent, bool) or not math.isfinite(sent):
            return
        row = {"type": kind, "sent": float(sent), "recv_s": round(recv - session.t0, 6)}
        if kind == "key":
            code = str(message.get("code", ""))[:32]
            down = message.get("down")
            if not isinstance(down, (int, float)) or isinstance(down, bool):
                return
            press = session.presses
            session.presses += 1
            session.down[code] = press
            label = CODE_TO_CLASS.get(code, "")
            if label:
                stem = get_safe_class_name(label)
                session.key_counts[stem] = session.key_counts.get(stem, 0) + 1
            session.last_key = label or code
            row.update({"press": press, "code": code, "key": str(message.get("key", ""))[:8], "down": float(down),
                        **{k: bool(message.get(k)) for k in ("shift", "ctrl", "alt", "meta")}})
        elif kind == "up":
            code = str(message.get("code", ""))[:32]
            up = message.get("up")
            press = session.down.pop(code, None)
            if press is None or not isinstance(up, (int, float)) or isinstance(up, bool):
                return
            row.update({"press": press, "code": code, "up": float(up)})
        elif kind == "focus":
            focused = bool(message.get("focused"))
            row["focused"] = focused
            if not focused:
                session.focus_lost += 1
        elif kind != "ping":
            return
        session.input.write(json.dumps(row) + "\n")

    async def stop_session(self) -> None:
        session = self.session
        if session is None:
            raise ValueError("No dataset session is running.")
        self.session = None
        duration = time.monotonic() - session.t0
        if self._session_timer is not None and self._session_timer is not asyncio.current_task():
            self._session_timer.cancel()
        self._session_timer = None

        segments = []
        for name in session.sources:
            for seg in session.segments[name]:
                seg.close()
                segments.append({"source": name, "file": seg.file, "chunks": f"{Path(seg.file).stem}.chunks.csv",
                                 "sample_rate": seg.source.sample_rate, "seconds": round(seg.samples / seg.source.sample_rate, 2),
                                 "peak": round(seg.peak, 4), "lost_connection": seg.lost})
        session.input.close()
        meta = session.meta
        meta.update({"duration_s": round(duration, 2), "segments": segments, "focus_lost": session.focus_lost})
        (session.folder / "session.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        log(f"Session {session.id}: stopped after {duration / 60:.1f} min, {session.presses} key presses. "
            "Finding them in the audio...")

        self.processing = {"id": session.id, "text": "Finding the key presses in the audio"}

        def run() -> dict:
            def progress(text: str) -> None:
                self.processing = {"id": session.id, "text": text}
            return align_session(session.folder, self.spec_root, progress=progress)

        report = {"id": session.id, "folder": display_path(session.folder), "duration_s": round(duration, 1),
                  "presses": session.presses, "labeled": None, "results": {}, "error": None, "deleted": False,
                  "segments": segments}
        try:
            meta = await run_in_threadpool(run)
            report["labeled"] = meta.get("labeled_presses")
            report["results"] = meta.get("results", {})
        except Exception as e:  # noqa: BLE001 - shown in the panel; the raw files stay for a second try
            report["error"] = (f"{type(e).__name__}: {e}. The raw files are kept. Try again with: "
                               f"python src/keystroke_dataset.py {display_path(session.folder)}")
            log(f"Session {session.id}: alignment failed: {report['error']}")
        finally:
            self.processing = None
        self.last_session = report
        self._dataset_at = -math.inf
        self._progress_at = -math.inf
        for name, r in report["results"].items():
            warn = f" - {'; '.join(r['warnings'])}" if r["warnings"] else ""
            log(f"Session {session.id}: {name}: {r['found']} of {r['presses']} key presses found, "
                f"delay {r['latency_ms']} ms{warn}")

    async def delete_last_session(self, sid: str) -> None:
        last = self.last_session
        if last is None or last["id"] != sid or last["deleted"] or self.processing:
            raise ValueError("This session cannot be deleted any more.")
        count = await run_in_threadpool(delete_session, self.sessions_root / sid, self.spec_root)
        last["deleted"] = True
        self._dataset_at = -math.inf
        self._progress_at = -math.inf
        log(f"Session {sid}: deleted {count} files (audio, labels and spectrograms)")

    def dataset(self) -> dict:
        now = time.monotonic()
        if now - self._dataset_at >= DATASET_CACHE_S:
            self._dataset = dataset_summary(self.sessions_root)
            self._dataset_at = now
        return self._dataset

    # -- live decoding ------------------------------------------------------

    async def start_live(self, source_name: str = "") -> None:
        """Starts batch audio recording from the laptop mic for full-clip decoding on submit."""
        if self.take is not None or self.session is not None:
            raise ValueError("Stop the recording first.")
        if self.live is not None:
            raise ValueError("An audio recording or decode is already running.")
        if not self.sources:
            raise ValueError("No microphone is connected.")
        name = source_name if source_name in self.sources else min(self.sources)
        model_path = PROJECT_ROOT / "models" / "best_classifier.pt"
        if not model_path.exists():
            raise ValueError("No trained model yet. Train one first: python src/classifier.py --train")
        self.last_decode = None
        self.live = {
            "on": True,
            "processing": False,
            "source": name,
            "loading": True,
            "predictor": None,
            "classes": None,
            "sr": self.sources[name].sample_rate,
            "pending": [],
            "fed": 0,
            "started_at": time.monotonic(),
            "error": None,
        }
        log(f"Batch decoder: loading the model, recording from {name}")
        self._live_task = asyncio.create_task(self._live_preload(self.live))

    async def stop_live(self, clear_result: bool = False) -> None:
        """Stops an active batch recording without decoding (or clears the last result)."""
        live, self.live = self.live, None
        if live is not None:
            live["on"] = False
        if clear_result:
            self.last_decode = None
        if self._live_task is not None and self._live_task is not asyncio.current_task():
            self._live_task.cancel()
        self._live_task = None
        log("Batch decoder: stopped")

    async def submit_live(self, typed_text: str = "") -> dict | None:
        """Stops recording the current clip and processes the full audio with predict_recording."""
        live = self.live
        if live is None:
            return self.last_decode
        if live.get("processing"):
            raise ValueError("Already processing the submitted audio.")
        live["on"] = False
        live["processing"] = True
        task = self._live_task
        if task is not None and not task.done():
            try:
                await task
            except asyncio.CancelledError:
                pass
        try:
            if live.get("error"):
                self.last_decode = {
                    "source": live["source"],
                    "classes": live.get("classes"),
                    "typed_text": typed_text,
                    "raw_text": "",
                    "decoded_text": "",
                    "raw_accuracy": None,
                    "decoded_accuracy": None,
                    "events": [],
                    "detected_clicks": 0,
                    "duration_sec": 0.0,
                    "error": live["error"],
                }
                return self.last_decode

            predictor = live["predictor"]
            if predictor is None:
                raise RuntimeError("Model failed to load.")
            sr = int(live["sr"])
            chunks = live["pending"]
            audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
            # Trim brief start/stop button click margins when clip is long enough.
            if audio.size > int(0.8 * sr):
                audio = audio[int(0.25 * sr):-int(0.20 * sr)]

            def _run_batch() -> dict:
                from src.classifier import predict_recording
                from src.language_decoder import LanguageDecoder
                return predict_recording(audio, sr, predictor, decoder=LanguageDecoder())

            result = await run_in_threadpool(_run_batch)
            raw_acc = _text_similarity_pct(typed_text, result["raw_text"])
            dec_acc = _text_similarity_pct(typed_text, result["decoded_text"])
            self.last_decode = {
                "source": live["source"],
                "classes": live.get("classes"),
                "typed_text": typed_text,
                "raw_text": result["raw_text"],
                "decoded_text": result["decoded_text"],
                "raw_accuracy": raw_acc,
                "decoded_accuracy": dec_acc,
                "events": result["events"],
                "detected_clicks": result["detected_clicks"],
                "duration_sec": result["duration_sec"],
                "error": None,
            }
            log(
                f"Batch decoder ({live['source']}): "
                f"{result['detected_clicks']} clicks ({result['duration_sec']:.1f}s) -> "
                f"{result['decoded_text'] or result['raw_text'] or '(none)'}"
                + (f" | typed={typed_text!r} (raw {raw_acc}%, dec {dec_acc}%)" if typed_text else "")
            )
            return self.last_decode
        except Exception as e:  # noqa: BLE001 - shown in the panel
            self.last_decode = {
                "source": live["source"],
                "classes": live.get("classes"),
                "typed_text": typed_text,
                "raw_text": "",
                "decoded_text": "",
                "raw_accuracy": None,
                "decoded_accuracy": None,
                "events": [],
                "detected_clicks": 0,
                "duration_sec": 0.0,
                "error": f"Processing failed: {e}",
            }
            log(f"Batch decoder error: {e}")
            return self.last_decode
        finally:
            self.live = None
            self._live_task = None

    async def _live_preload(self, live: dict) -> None:
        """Loads the classifier in the background while audio recording starts."""
        try:
            from src.classifier import KeystrokePredictor
            predictor = await run_in_threadpool(KeystrokePredictor)
            live["predictor"] = predictor
            live["classes"] = predictor.classes
            live["loading"] = False
            log(f"Batch decoder: model ready ({len(predictor.classes or [])} keys), recording {live['source']}")
        except Exception as e:  # noqa: BLE001 - shown in the panel
            live["error"] = f"Could not load the model: {e}"
            live["loading"] = False
            log(f"Batch decoder: {live['error']}")

    def _live_status(self) -> dict | None:
        live = self.live
        if live is not None:
            return {
                "on": bool(live["on"]),
                "processing": bool(live["processing"]),
                "source": live["source"],
                "loading": bool(live["loading"]),
                "error": live["error"],
                "connected": live["source"] in self.sources,
                "classes": live["classes"],
                "elapsed": round(time.monotonic() - live["started_at"], 1),
                "duration_sec": round(live["fed"] / max(1, int(live["sr"])), 1),
                "result": self.last_decode,
            }
        if self.last_decode is not None:
            res = self.last_decode
            return {
                "on": False,
                "processing": False,
                "source": res.get("source", ""),
                "loading": False,
                "error": res.get("error"),
                "connected": res.get("source", "") in self.sources,
                "classes": res.get("classes"),
                "elapsed": 0.0,
                "duration_sec": res.get("duration_sec", 0.0),
                "result": res,
            }
        return None

    # -- status -------------------------------------------------------------

    def progress(self) -> dict:
        """WAV files per source folder and key, and spectrograms per key (all sources)."""
        now = time.monotonic()
        if now - self._progress_at < PROGRESS_CACHE_S:
            return self._progress
        wavs: dict[str, dict[str, int]] = {}
        if self.out_root.is_dir():
            for folder in sorted(p for p in self.out_root.iterdir() if p.is_dir()):
                counts: dict[str, int] = {}
                for wav in folder.glob("*.wav"):
                    key = key_of_file(wav)
                    if key:
                        counts[key] = counts.get(key, 0) + 1
                wavs[folder.name] = counts
        specs: dict[str, int] = {}
        for stem in SAFE_STEMS:
            folder = self.spec_root / stem
            if folder.is_dir():
                n = sum(1 for _ in folder.glob("*.npy"))
                if n:
                    specs[stem] = n
        self._progress = {"wavs": wavs, "spectrograms": specs}
        self._progress_at = now
        return self._progress

    def status(self) -> dict:
        now = time.monotonic()
        sources = []
        for name in sorted(self.sources):
            s = self.sources[name]
            stalled = now - s.last_audio_at > STALL_S
            sources.append({
                "name": name,
                "transport": s.transport,
                "sample_rate": s.sample_rate,
                "settings": s.settings,
                "device_label": s.device_label,
                "level": 0.0 if stalled or now - s.level_at > 2 * LEVEL_HOLD_S else round(s.level, 4),
                "stalled": stalled,
                "silent_s": round(now - s.last_audio_at, 1) if s.last_audio_at else None,
                "in_take": self._track_of(s) is not None or self._segment_of(s) is not None,
            })
        take = None
        if self.take is not None:
            t = self.take
            take = {
                "number": t.number, "key": t.label, "base": t.base, "seconds": t.seconds,
                "lead_in": round(max(0.0, t.starts_at - now), 2),
                "elapsed": round(max(0.0, now - t.starts_at), 2),
                "sources": [{"name": n, "seconds": round(tr.samples / tr.source.sample_rate, 1),
                             "lost": tr.lost_connection} for n, tr in sorted(t.tracks.items())],
            }
        session = None
        if self.session is not None:
            s = self.session
            session = {
                "id": s.id, "elapsed": round(now - s.t0, 1), "max_s": MAX_SESSION_S, "presses": s.presses,
                "key_counts": s.key_counts, "last_key": s.last_key, "typist": s.meta["typist"],
                "sources": [{"name": n, "seconds": round(sum(g.samples / g.source.sample_rate for g in s.segments[n]), 1),
                             "files": len(s.segments[n]),
                             "lost": bool(s.segments[n]) and s.segments[n][-1].lost or n not in self.sources}
                            for n in s.sources],
            }
        return {
            "sources": sources,
            "take": take,
            "saving": self._save_lock.locked(),
            "last": self.last,
            "session": session,
            "processing": self.processing,
            "last_session": self.last_session,
            "live": self._live_status(),
            "has_model": (PROJECT_ROOT / "models" / "best_classifier.pt").exists(),
            "dataset": self.dataset(),
            "progress": self.progress(),
            "out_dir": display_path(self.out_root),
            "spec_dir": display_path(self.spec_root),
            "mic": {
                "active": self.local_mic.device_idx,
                "error": self.local_mic.error,
                "devices": self.local_mic.devices,
            } if self.local_mic is not None else None,
        }


# --------------------------------------------------------------------------
# Web app
# --------------------------------------------------------------------------

def build_app(recorder: Recorder) -> Starlette:
    targets = {c: 0 if c in SHIFTED_CLASSES else PRESS_TARGET if len(c) == 1 and c.isalpha() or c == "space"
               else PRESS_TARGET_OTHER for c in CLASSES}
    classes = [{"char": c, "stem": get_safe_class_name(c), "target": targets[c]} for c in CLASSES]
    control_html = CONTROL_HTML.replace("__CLASSES__", json.dumps(classes).replace("</", "<\\/"))

    async def control_page(request: Request):
        return HTMLResponse(control_html, headers={"Cache-Control": "no-store"})

    async def api_status(request: Request):
        return JSONResponse(recorder.status(), headers={"Cache-Control": "no-store"})

    def error(text: str) -> JSONResponse:
        return JSONResponse({"error": text}, status_code=400)

    async def api_start(request: Request):
        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return error("Bad request.")
        try:
            seconds = float(body.get("seconds", 20))
        except (TypeError, ValueError):
            return error(f"Seconds must be a number from 0 to {MAX_TAKE_S}.")
        try:
            await recorder.start(str(body.get("key", "")), seconds)
        except ValueError as e:
            return error(str(e))
        return JSONResponse(recorder.status())

    async def api_stop(request: Request):
        try:
            await recorder.stop(manual=True)
        except ValueError as e:
            return error(str(e))
        return JSONResponse(recorder.status())

    async def api_delete_last(request: Request):
        try:
            body = await request.json()
            await recorder.delete_last(int(body["number"]))
        except (ValueError, TypeError, KeyError) as e:
            return error(str(e) if isinstance(e, ValueError) and str(e) else "Bad request.")
        return JSONResponse(recorder.status())

    async def api_session_start(request: Request):
        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return error("Bad request.")
        keys = body.get("keys") if isinstance(body.get("keys"), list) else None
        try:
            target = int(body.get("target", 0))
        except (TypeError, ValueError):
            target = 0
        try:
            await recorder.start_session(str(body.get("typist", "")).strip(), str(body.get("note", "")).strip(),
                                         keys=keys, target=target)
        except ValueError as e:
            return error(str(e))
        return JSONResponse(recorder.status())

    async def api_session_stop(request: Request):
        try:
            await recorder.stop_session()
        except ValueError as e:
            return error(str(e))
        return JSONResponse(recorder.status())

    async def api_session_delete(request: Request):
        try:
            body = await request.json()
            await recorder.delete_last_session(str(body["id"]))
        except (ValueError, TypeError, KeyError) as e:
            return error(str(e) if isinstance(e, ValueError) and str(e) else "Bad request.")
        return JSONResponse(recorder.status())

    async def api_live_start(request: Request):
        try:
            body = await request.json()
        except ValueError:
            body = {}
        source = str(body.get("source", "")) if isinstance(body, dict) else ""
        try:
            await recorder.start_live(source)
        except ValueError as e:
            return error(str(e))
        return JSONResponse(recorder.status())

    async def api_live_submit(request: Request):
        try:
            body = await request.json()
        except ValueError:
            body = {}
        typed = str(body.get("typed", "")) if isinstance(body, dict) else ""
        try:
            await recorder.submit_live(typed_text=typed)
        except ValueError as e:
            return error(str(e))
        return JSONResponse(recorder.status())

    async def api_live_stop(request: Request):
        try:
            body = await request.json()
        except ValueError:
            body = {}
        clear = bool(body.get("clear", False)) if isinstance(body, dict) else False
        await recorder.stop_live(clear_result=clear)
        return JSONResponse(recorder.status())

    async def api_mic_select(request: Request):
        if recorder.local_mic is None:
            return error("Laptop microphone is not enabled.")
        try:
            body = await request.json()
            device = int(body["device"])
        except (ValueError, TypeError, KeyError):
            return error("Expected a microphone device id.")
        try:
            await recorder.local_mic.switch(device)
        except ValueError as e:
            return error(str(e))
        return JSONResponse(recorder.status())

    async def input_socket(ws: WebSocket):
        """Key presses of the control page. The page sends its own clock in each message."""
        await ws.accept()
        try:
            while True:
                text = await ws.receive_text()
                recv = time.monotonic()
                try:
                    recorder.on_input(json.loads(text), recv)
                except ValueError:
                    continue
        except (WebSocketDisconnect, RuntimeError, KeyError):
            pass

    return Starlette(routes=[
        Route("/", control_page),
        Route("/control", control_page),
        Route("/api/status", api_status),
        Route("/api/start", api_start, methods=["POST"]),
        Route("/api/stop", api_stop, methods=["POST"]),
        Route("/api/delete-last", api_delete_last, methods=["POST"]),
        Route("/api/session/start", api_session_start, methods=["POST"]),
        Route("/api/session/stop", api_session_stop, methods=["POST"]),
        Route("/api/session/delete", api_session_delete, methods=["POST"]),
        Route("/api/live/start", api_live_start, methods=["POST"]),
        Route("/api/live/submit", api_live_submit, methods=["POST"]),
        Route("/api/live/stop", api_live_stop, methods=["POST"]),
        Route("/api/mic/select", api_mic_select, methods=["POST"]),
        WebSocketRoute("/ws/input", input_socket),
    ])


async def serve(out_root: Path, spec_root: Path, sessions_root: Path, server_args: list[dict],
                mic_device: int | None = None, mic_name: str = "laptop") -> None:
    """Runs the web control server and streams audio directly from the laptop microphone."""
    threading.Thread(target=warm_up_spectrograms, daemon=True).start()
    recorder = Recorder(out_root, spec_root, sessions_root)
    recorder.local_mic = LaptopMic(recorder, device_idx=mic_device, name=mic_name)
    await recorder.local_mic.start(device_idx=mic_device)
    app = build_app(recorder)
    servers = [uvicorn.Server(uvicorn.Config(app, **kw)) for kw in server_args]
    tasks = [asyncio.create_task(s.serve()) for s in servers]
    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for s in servers:
            s.should_exit = True
        await asyncio.gather(*pending, return_exceptions=True)
        if recorder.live is not None:
            await recorder.stop_live()
        if recorder.session is not None:  # Ctrl+C during a dataset session: keep its files usable
            await recorder.stop_session()
        for task in done:
            task.result()
    finally:
        if recorder.local_mic is not None:
            recorder.local_mic.stop()


def main() -> None:
    ap = argparse.ArgumentParser(description="Record raw keystroke audio directly from the laptop microphone.")
    ap.add_argument("--port", type=int, default=HTTP_PORT, help="HTTP port for the control panel (default: 8000)")
    ap.add_argument("--mic", type=int, default=None, help="Input microphone device index (default: system mic)")
    ap.add_argument("--mic-name", default="laptop", help="Folder/prefix name for the laptop mic (default: laptop)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Folder for the single-key WAV files")
    ap.add_argument("--spec-out", type=Path, default=DEFAULT_SPEC, help="Folder for the spectrograms")
    ap.add_argument("--sessions", type=Path, default=SESSIONS_DIR, help="Folder for the dataset sessions")
    args = ap.parse_args()

    if port_in_use(args.port):
        print(f"Port {args.port} is in use by another program. Close it, or start with --port.")
        sys.exit(1)

    out_root, spec_root, sessions_root = args.out.resolve(), args.spec_out.resolve(), args.sessions.resolve()
    common = {"host": "127.0.0.1", "log_level": "warning",
              "ws_ping_interval": 10, "ws_ping_timeout": 10, "timeout_graceful_shutdown": 2}
    server_args = [{"port": args.port, **common}]

    devices = list_input_devices()
    selected = next((d for d in devices if d["index"] == args.mic), None) if args.mic is not None else (devices[0] if devices else None)

    line = "=" * 72
    print(line)
    print("  LAPTOP RECORDER  -  laptop microphone -> dataset & classifier")
    print(line)
    print(f"  Control panel:    http://localhost:{args.port}/control")
    if selected:
        print(f"  Microphone:       #{selected['index']} {selected['name']} [{selected['hostapi']}] ({selected['sample_rate']} Hz)")
    else:
        print("  Microphone:       default system input (check panel if missing)")
    print()
    print(f"  Dataset sessions: {display_path(sessions_root)}/<session>/")
    print(f"  Spectrograms:     {display_path(spec_root)}/<key>/{args.mic_name}-<session>__NNN.npy")
    print(f"  Single-key WAVs:  {display_path(out_root)}/{args.mic_name}/<key>.wav")
    print(line, flush=True)

    try:
        asyncio.run(serve(out_root, spec_root, sessions_root, server_args,
                          mic_device=args.mic, mic_name=args.mic_name))
    except KeyboardInterrupt:
        pass


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------

SHARED_CSS = """
:root {
  --bg: #0d1117; --card: #161b22; --card-2: #1c2128; --border: #30363d;
  --text: #c9d1d9; --bright: #f0f6fc; --muted: #8b949e;
  --accent: #58a6ff; --danger: #f85149; --success: #3fb950; --warn: #d29922;
  --danger-bg: rgba(248, 81, 73, 0.15); --success-bg: rgba(63, 185, 80, 0.15);
  --warn-bg: rgba(210, 153, 34, 0.15); --accent-bg: rgba(88, 166, 255, 0.15);
}
* { box-sizing: border-box; margin: 0; padding: 0; }
html { -webkit-text-size-adjust: 100%; }
body {
  background: var(--bg); color: var(--text); min-height: 100vh;
  font: 15px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}
h1 { font-size: 1.35rem; line-height: 1.25; color: var(--bright); font-weight: 650; }
h2 {
  font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted);
  font-weight: 600; margin-bottom: 12px; display: flex; align-items: center; gap: 8px;
}
code, .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.86em; }
.sub { color: var(--muted); font-size: 0.85rem; margin-top: 4px; }
.card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; min-width: 0; }
.pill {
  display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px; border-radius: 999px;
  font-size: 0.78rem; font-weight: 600; white-space: nowrap; background: var(--card-2);
  color: var(--muted); border: 1px solid var(--border);
}
.pill::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: currentColor; }
.pill.ok { color: var(--success); background: var(--success-bg); border-color: transparent; }
.pill.warn { color: var(--warn); background: var(--warn-bg); border-color: transparent; }
.pill.bad, .pill.rec { color: var(--danger); background: var(--danger-bg); border-color: transparent; }
.pill.rec::before { animation: blink 1s steps(2, start) infinite; }
@keyframes blink { to { visibility: hidden; } }
.btn {
  appearance: none; border: 1px solid var(--border); background: var(--card-2); color: var(--bright);
  border-radius: 10px; padding: 12px 18px; font: inherit; font-weight: 600; cursor: pointer;
  display: inline-flex; align-items: center; justify-content: center; gap: 8px; min-height: 46px;
  text-decoration: none;
}
.btn:hover:not(:disabled) { border-color: var(--muted); }
.btn:disabled { opacity: 0.45; cursor: not-allowed; }
.btn.primary { background: var(--accent); border-color: var(--accent); color: #05101f; }
.btn.danger { background: var(--danger); border-color: var(--danger); color: #fff; }
/* The meter shows the color scale; a dark cover hides the part above the level.
   Green up to -18 dBFS, yellow up to -6 dBFS, red above. */
.meter {
  position: relative; height: 10px; border-radius: 5px; overflow: hidden; border: 1px solid var(--border);
  background: linear-gradient(90deg, var(--success) 0 70%, var(--warn) 70% 90%, var(--danger) 90%);
}
.meter > div { position: absolute; inset: 0; background: #05070a; transform-origin: right center; transform: scaleX(1); }
.error { color: var(--danger); font-size: 0.88rem; margin-top: 10px; }
.error:empty { display: none; }
.facts { display: grid; grid-template-columns: auto 1fr; gap: 6px 16px; font-size: 0.88rem; }
.facts dt { color: var(--muted); }
.facts dd { text-align: right; font-weight: 600; font-variant-numeric: tabular-nums; }
.v-ok { color: var(--success); }
.v-bad { color: var(--danger); }
.v-muted { color: var(--muted); font-weight: 500; }
[hidden] { display: none !important; }
"""

CONTROL_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Laptop Recorder Control</title>
<style>
""" + SHARED_CSS + """
body { padding: 24px 16px 40px; }
.wrap { max-width: 1080px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }
.top { display: flex; align-items: flex-start; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
.grid { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 16px; align-items: start; }
@media (max-width: 760px) { .grid { grid-template-columns: minmax(0, 1fr); } }
.count { color: var(--bright); background: var(--card-2); border: 1px solid var(--border); border-radius: 999px; padding: 0 8px; font-size: 0.72rem; letter-spacing: 0; }
.fields { display: grid; grid-template-columns: minmax(0, 1fr) 110px; gap: 12px; }
.fields label { display: flex; flex-direction: column; gap: 6px; font-size: 0.8rem; color: var(--muted); }
.fields input {
  font: inherit; font-size: 1.05rem; color: var(--bright); background: #05070a; border: 1px solid var(--border);
  border-radius: 10px; padding: 10px 12px; min-height: 46px; width: 100%;
}
.fields input:focus { outline: 2px solid var(--accent); outline-offset: -1px; border-color: transparent; }
.fields input:disabled { color: var(--muted); background: var(--card-2); }
#key { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
.buttons { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 12px; }
.take {
  margin-top: 14px; border-radius: 10px; padding: 12px 14px; background: #05070a; border: 1px solid var(--border);
  display: flex; flex-direction: column; gap: 10px; font-size: 0.92rem;
}
.take.rec { border-color: var(--danger); background: var(--danger-bg); }
.take .line { display: flex; align-items: center; justify-content: space-between; gap: 10px; }
.take .big { font-size: 1.2rem; font-weight: 700; color: var(--bright); font-variant-numeric: tabular-nums; }
.take .key { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background: rgba(0,0,0,0.35); padding: 1px 8px; border-radius: 6px; }
.bar { height: 6px; border-radius: 3px; background: rgba(255,255,255,0.08); overflow: hidden; }
.bar > div { height: 100%; background: var(--danger); width: 0; }
.hint { color: var(--muted); font-size: 0.82rem; margin-top: 12px; }
.empty { color: var(--muted); font-size: 0.9rem; }
.source-card + .source-card { margin-top: 12px; padding-top: 12px; border-top: 1px solid var(--border); }
.source-card .head { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; margin-bottom: 8px; }
.source-card .name { font-weight: 650; color: var(--bright); font-size: 1rem; }
.source-card .meta { color: var(--muted); font-size: 0.8rem; margin-top: 2px; }
.source-card .meter-line { display: grid; grid-template-columns: minmax(0, 1fr) 72px; gap: 10px; align-items: center; }
.source-card .db { text-align: right; font-size: 0.8rem; color: var(--muted); font-variant-numeric: tabular-nums; }
.flags { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 8px; }
.flag { font-size: 0.74rem; padding: 2px 8px; border-radius: 6px; background: var(--card-2); border: 1px solid var(--border); color: var(--muted); }
.flag.ok { color: var(--success); border-color: transparent; background: var(--success-bg); }
.flag.bad { color: var(--danger); border-color: transparent; background: var(--danger-bg); }
.result + .result { margin-top: 10px; padding-top: 10px; border-top: 1px solid var(--border); }
.result .head { display: flex; justify-content: space-between; gap: 8px; font-weight: 650; color: var(--bright); }
.result .head span:last-child { color: var(--muted); font-weight: 500; font-size: 0.85rem; font-variant-numeric: tabular-nums; }
.result .path { color: var(--accent); word-break: break-all; margin-top: 2px; display: block; }
.result ul { list-style: none; margin-top: 6px; display: flex; flex-direction: column; gap: 4px; }
.result li { color: var(--warn); font-size: 0.85rem; padding-left: 14px; position: relative; }
.result li::before { content: "!"; position: absolute; left: 2px; font-weight: 700; }
.result .ok-line { color: var(--success); font-size: 0.85rem; margin-top: 6px; }
.result .clicks { font-size: 0.85rem; margin-top: 6px; }
.result .clicks b { color: var(--bright); }
.last-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 12px; color: var(--bright); font-weight: 600; }
.last-head .key-name { background: var(--card-2); border: 1px solid var(--border); border-radius: 6px; padding: 0 7px; }
.btn.small { min-height: 32px; padding: 5px 12px; font-size: 0.82rem; border-radius: 8px; }
.btn.danger-outline { color: var(--danger); background: transparent; border-color: rgba(248, 81, 73, 0.45); }
.btn.danger-outline:hover:not(:disabled) { border-color: var(--danger); background: var(--danger-bg); }
.deleted { opacity: 0.45; }
.deleted .path { text-decoration: line-through; }
.links { display: flex; flex-direction: column; gap: 12px; font-size: 0.88rem; }
.links .label { color: var(--muted); font-size: 0.78rem; margin-bottom: 4px; }
.links code { display: block; background: #05070a; border: 1px solid var(--border); border-radius: 8px; padding: 7px 10px; color: var(--bright); word-break: break-all; }
.links code + code { margin-top: 6px; }
.links p { color: var(--muted); font-size: 0.82rem; }
.keys { display: grid; grid-template-columns: repeat(auto-fill, minmax(42px, 1fr)); gap: 6px; }
.chip {
  appearance: none; font: inherit; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.95rem;
  height: 40px; border-radius: 8px; border: 1px solid var(--border); background: var(--card-2); color: var(--muted);
  cursor: pointer; display: flex; align-items: center; justify-content: center; position: relative;
}
.chip.wide { grid-column: span 3; font-size: 0.85rem; }
.chip:hover { border-color: var(--muted); color: var(--bright); }
.chip.some { color: var(--warn); background: var(--warn-bg); border-color: transparent; }
.chip.done { color: var(--success); background: var(--success-bg); border-color: transparent; }
.chip.selected { outline: 2px solid var(--accent); outline-offset: 1px; }
.chip .n { position: absolute; top: 2px; right: 4px; font-size: 0.6rem; opacity: 0.8; }
.legend { display: flex; gap: 16px; flex-wrap: wrap; margin-top: 12px; font-size: 0.8rem; color: var(--muted); align-items: center; }
.legend i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 6px; vertical-align: -1px; }
.chip.na { opacity: 0.3; }
.seg { margin-left: auto; display: inline-flex; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
.seg button {
  appearance: none; font: inherit; font-size: 0.78rem; text-transform: none; letter-spacing: 0; font-weight: 600;
  color: var(--muted); background: transparent; border: 0; padding: 4px 10px; cursor: pointer;
}
.seg button + button { border-left: 1px solid var(--border); }
.seg button.on { color: var(--bright); background: var(--card-2); }
.ds-intro { color: var(--text); font-size: 0.92rem; margin-bottom: 14px; max-width: 760px; }
.fields.ds-fields { grid-template-columns: minmax(0, 1fr) minmax(0, 2fr); }
@media (max-width: 760px) { .fields.ds-fields { grid-template-columns: minmax(0, 1fr); } }
.ds-start { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; margin-top: 12px; }
.ds-stats { display: flex; gap: 18px; flex-wrap: wrap; color: var(--muted); font-size: 0.88rem; }
.ds-stats b { color: var(--bright); font-variant-numeric: tabular-nums; }
.typing {
  margin-top: 14px; border: 1px solid var(--accent); border-radius: 12px; background: #05070a;
  padding: 18px 18px 14px; box-shadow: 0 0 0 3px var(--accent-bg);
}
.typing.blurred { border-color: var(--border); box-shadow: none; opacity: 0.6; }
.prompt {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 1.45rem; line-height: 1.55;
  color: var(--muted); white-space: pre-wrap; word-break: break-word; min-height: 1.55em;
}
.prompt .ok { color: var(--bright); }
.prompt .bad { color: var(--danger); background: var(--danger-bg); border-radius: 3px; }
.prompt .cur { box-shadow: inset 0 -3px 0 var(--accent); color: var(--bright); }
.prompt-next {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 1rem; color: #6e7681;
  margin-top: 8px; white-space: pre-wrap; word-break: break-word;
}
.focus-warn {
  margin-top: 10px; padding: 10px 14px; border-radius: 10px; background: var(--warn-bg); color: var(--warn);
  font-weight: 600; cursor: pointer;
}
.ds-foot { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-top: 12px; flex-wrap: wrap; }
.ds-foot .hint { margin-top: 0; }
#ds-report:not(:empty) { margin-top: 16px; padding-top: 14px; border-top: 1px solid var(--border); }
.result .detail { color: var(--muted); font-size: 0.85rem; margin-top: 4px; font-variant-numeric: tabular-nums; }
.live-out {
  margin-top: 14px; border: 1px solid var(--accent); border-radius: 12px; background: #05070a; min-height: 120px;
  padding: 18px; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 1.35rem;
  line-height: 1.5; word-break: break-word; white-space: pre-wrap; box-shadow: 0 0 0 3px var(--accent-bg);
}
.live-out .lc { color: var(--bright); }
.live-out .sp { display: inline-block; width: 0.5em; }
.live-out .waiting { color: var(--muted); font-size: 1rem; }
.live-decoded-label { font-family: inherit; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin-bottom: 4px; display: flex; justify-content: space-between; align-items: center; }
.live-acc { color: var(--accent); font-weight: 600; font-size: 0.72rem; }
.live-actual-text { color: var(--accent); font-size: 1.35rem; font-weight: 600; margin-bottom: 12px; }
.live-decoded-text { color: var(--success); font-size: 1.55rem; font-weight: 700; margin-bottom: 12px; }
.live-raw-text { color: var(--bright); font-size: 1.15rem; }
.live-confs { margin-top: 8px; font-size: 0.78rem; color: var(--muted); }
.live-model { color: var(--muted); font-size: 0.78rem; font-weight: 500; }
.btn.ok { background: var(--success); color: #05070a; border-color: transparent; }
.mic-picker { margin-bottom: 12px; }
.mic-picker label { display: block; font-size: 0.78rem; color: var(--muted); margin-bottom: 4px; }
.mic-select {
  width: 100%; font: inherit; font-size: 0.9rem; color: var(--bright); background: #05070a;
  border: 1px solid var(--border); border-radius: 10px; padding: 9px 10px;
}
.mic-select:focus { outline: 2px solid var(--accent); outline-offset: -1px; border-color: transparent; }
.mic-select:disabled { color: var(--muted); opacity: 0.65; }
</style>
</head>
<body>
<div class="wrap">
  <header class="top">
    <div>
      <h1>Laptop Recorder</h1>
      <p class="sub">Records raw keystroke audio directly from the laptop microphone.</p>
    </div>
    <span id="server" class="pill">Connecting</span>
  </header>

  <section id="ds-card" class="card">
    <h2>Create dataset <span id="ds-total" class="count"></span></h2>
    <div id="ds-idle">
      <p class="ds-intro">Type normal text on this laptop while the laptop microphone records. Each key press becomes a
        labeled sample. The label is the physical key that you press, so typing mistakes are OK.</p>
      <div class="fields ds-fields">
        <label>Typist
          <input id="typist" maxlength="80" spellcheck="false" autocomplete="off" placeholder="Name of the person who types">
        </label>
        <label>Note (optional)
          <input id="note" maxlength="300" spellcheck="false" autocomplete="off" placeholder="For example: quiet room, built-in laptop mic">
        </label>
      </div>
      <div class="fields ds-fields">
        <label>Only these keys (optional, for a mini test)
          <input id="focus-keys" maxlength="200" spellcheck="false" autocomplete="off" placeholder="empty = full text. Example: a s d f g h j k l space">
        </label>
        <label>Target each
          <input id="focus-target" type="number" min="1" max="1000" step="1" value="40">
        </label>
      </div>
      <div class="ds-start">
        <button id="ds-start" class="btn danger" type="button">Start dataset session</button>
        <span id="ds-sources" class="empty"></span>
      </div>
      <p id="ds-error" class="error"></p>
    </div>
    <div id="ds-run" hidden>
      <div class="take rec">
        <div class="line"><span id="ds-time" class="big">0:00</span><span class="pill rec">REC dataset</span></div>
        <div class="ds-stats">
          <span><b id="ds-presses">0</b> key presses</span>
          <span>Last key <b id="ds-last" class="mono">-</b></span>
          <span id="ds-per"></span>
        </div>
      </div>
      <div id="typing" class="typing">
        <div id="prompt" class="prompt"></div>
        <div id="prompt-next" class="prompt-next"></div>
      </div>
      <div id="focus-warn" class="focus-warn" hidden>This window does not get the key presses now. Click here, then type again.</div>
      <div class="ds-foot">
        <span class="hint">Type the text at your normal speed. Enter: next line. Backspace: correct a mistake.</span>
        <button id="ds-stop" class="btn" type="button">Stop session</button>
      </div>
    </div>
    <div id="ds-report"></div>
  </section>

  <section id="live-card" class="card" hidden>
    <h2>Record &amp; decode audio <span id="live-model" class="live-model"></span></h2>
    <div id="live-idle">
      <p class="ds-intro">Click <b>Record audio</b>, type your keys on the keyboard while <b id="live-source-name">the laptop microphone</b> records, then click <b>Stop &amp; submit audio</b> to process the full clip with the model.</p>
      <div class="ds-start">
        <button id="live-start" class="btn danger" type="button">Record audio</button>
        <span id="live-hint" class="empty"></span>
      </div>
      <p id="live-error" class="error"></p>
    </div>
    <div id="live-run" hidden>
      <div id="live-banner" class="take rec">
        <div class="line"><span id="live-status-text" class="big">Recording from <span id="live-on-source" class="mono"></span></span><span id="live-pill" class="pill rec">REC</span></div>
      </div>
      <div id="live-out" class="live-out"></div>
      <div class="ds-foot">
        <span id="live-foot-hint" class="hint">Type the keys the model knows, then submit the recording.</span>
        <span style="display:flex; gap:8px; flex-wrap:wrap">
          <button id="live-again" class="btn danger" type="button" hidden>Record again</button>
          <button id="live-submit" class="btn ok" type="button" hidden>Stop &amp; submit audio</button>
          <button id="live-clear" class="btn small" type="button" hidden>Clear</button>
          <button id="live-stop" class="btn" type="button">Cancel</button>
        </span>
      </div>
    </div>
  </section>

  <div class="grid">
    <section class="card">
      <h2>Record a single key</h2>
      <form id="form" autocomplete="off">
        <div class="fields">
          <label>Key
            <input id="key" maxlength="40" spellcheck="false" autocapitalize="off" placeholder="a, 7, space, sym_dot, e-shield">
          </label>
          <label>Seconds
            <input id="seconds" type="number" min="0" max="600" step="1" value="20">
          </label>
        </div>
        <div class="buttons">
          <button id="start" class="btn danger" type="submit">Start</button>
          <button id="stop" class="btn" type="button" disabled>Stop</button>
        </div>
      </form>
      <p id="form-error" class="error"></p>
      <div id="take" class="take"><span class="empty">Waiting for the server.</span></div>
      <p class="hint">Recording starts 0.5 s after Start, so the click of the button is not in the file.
        Seconds 0 records until Stop. Esc also stops. Tap the key steadily, about 40 times.</p>
    </section>

    <section class="card">
      <h2>Microphone <span id="source-count" class="count">0</span></h2>
      <div id="mic-picker" class="mic-picker" hidden>
        <label for="mic-select">Input device</label>
        <select id="mic-select" class="mic-select"></select>
      </div>
      <div id="sources"><p class="empty">Waiting for the server.</p></div>
    </section>

    <section class="card">
      <h2>Last take</h2>
      <div id="last"><p class="empty">Nothing recorded yet.</p></div>
    </section>
  </div>

  <section class="card">
    <h2>Keys <span id="keys-done" class="count">0</span><span id="spec-total" class="count"></span>
      <span class="seg"><button type="button" data-view="dataset" class="on">Dataset</button><button type="button" data-view="takes">Single-key takes</button></span>
    </h2>
    <div id="keys" class="keys"></div>
    <div id="legend" class="legend"></div>
  </section>
</div>

<script>
const CLASSES = __CLASSES__;
const $ = (id) => document.getElementById(id);
const keyInput = $('key'), secondsInput = $('seconds'), startBtn = $('start'), stopBtn = $('stop');
let state = null, recording = false, busy = false, failures = 0, sessionActive = false, liveActive = false, liveBusy = false, liveTyped = '';

function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
function dbText(level) { return level > 0 ? (20 * Math.log10(level)).toFixed(0) + ' dBFS' : '-'; }
function meterScale(level) { return level > 0 ? Math.max(0, Math.min(1, (20 * Math.log10(level) + 60) / 60)) : 0; }
function flagHtml(label, value) {
  if (value === false) return '<span class="flag ok">' + label + ' off</span>';
  if (value === true) return '<span class="flag bad">' + label + ' ON</span>';
  return '<span class="flag" title="Setting not reported">' + label + ' ?</span>';
}

// ---- key grid ---------------------------------------------------------
const chips = {};
let keyView = 'dataset';
(function buildKeys() {
  const grid = $('keys');
  CLASSES.forEach((c) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'chip' + (c.stem === 'space' ? ' wide' : '');
    b.innerHTML = esc(c.stem === 'space' ? 'space' : c.char) + '<span class="n"></span>';
    b.addEventListener('click', () => { if (recording || sessionActive) return; keyInput.value = c.stem === 'space' ? 'space' : c.char; markSelected(); keyInput.focus(); });
    grid.appendChild(b);
    chips[c.stem] = b;
  });
  document.querySelectorAll('.seg [data-view]').forEach((b) => {
    b.addEventListener('click', () => {
      keyView = b.dataset.view;
      document.querySelectorAll('.seg [data-view]').forEach((o) => o.classList.toggle('on', o === b));
      if (state) renderKeys(state);
    });
  });
})();

function selectedStem() {
  const v = keyInput.value;
  const raw = v === ' ' ? 'space' : v.trim();
  if (!raw) return null;
  const k = raw.length === 1 ? raw.toLowerCase() : raw.toLowerCase().split('-')[0] || raw;
  const byChar = CLASSES.find((c) => c.char === k);
  if (byChar) return byChar.stem;
  const byStem = CLASSES.find((c) => c.stem === k);
  return byStem ? byStem.stem : null;
}
function markSelected() {
  const stem = selectedStem();
  Object.entries(chips).forEach(([s, el]) => el.classList.toggle('selected', s === stem));
}
keyInput.addEventListener('input', markSelected);

const LEGENDS = {
  dataset: '<span><i style="background: var(--success)"></i>Target reached</span>' +
    '<span><i style="background: var(--warn)"></i>Started</span>' +
    '<span><i style="background: var(--border)"></i>None yet</span>' +
    '<span><i style="background: var(--card-2)"></i>Not a physical key (shares a key, same sound)</span>' +
    '<span>Number: key presses typed for this key</span>',
  takes: '<span><i style="background: var(--success)"></i>Microphone has a take</span>' +
    '<span><i style="background: var(--warn)"></i>Partial takes</span>' +
    '<span><i style="background: var(--border)"></i>No take</span>' +
    '<span>Number: spectrograms of the key</span>',
};

function renderKeys(s) {
  $('legend').innerHTML = LEGENDS[keyView];
  const specs = (s.progress || {}).spectrograms || {};
  let totalSpecs = 0;
  CLASSES.forEach((c) => { totalSpecs += specs[c.stem] || 0; });
  if (keyView === 'dataset') {
    const presses = (s.dataset || {}).presses || {};
    const live = (s.session || {}).key_counts || {};
    const focus = focusStems.length ? new Set(focusStems) : null;  // mini session: only these keys
    let done = 0, nTargets = 0, haveSum = 0, targetSum = 0;
    CLASSES.forEach((c) => {
      const el = chips[c.stem];
      const target = focus ? (focus.has(c.stem) ? focusTarget : 0) : c.target;
      const n = (presses[c.stem] || 0) + (live[c.stem] || 0);
      el.classList.remove('done', 'some', 'na');
      el.querySelector('.n').textContent = target ? n : '';
      if (!target) { el.classList.add('na'); el.title = focus ? esc(c.char) + ': not in this mini session' : esc(c.char) + ': same physical key as another character, no separate sample'; return; }
      nTargets++; targetSum += target; haveSum += Math.min(n, target);
      if (n >= target) { el.classList.add('done'); done++; }
      else if (n > 0) el.classList.add('some');
      el.title = esc(c.stem === 'space' ? 'space' : c.char) + ': ' + n + ' / ' + target + ' key presses';
    });
    $('keys-done').textContent = done + ' / ' + nTargets + (focus ? ' mini keys at target' : ' keys at target');
    $('spec-total').textContent = Math.round(100 * haveSum / Math.max(targetSum, 1)) + '% of target';
  } else {
    const wavs = (s.progress || {}).wavs || {};
    const connected = s.sources.map((p) => p.name);
    const target = connected.length ? connected : Object.keys(wavs);
    let done = 0;
    CLASSES.forEach((c) => {
      const el = chips[c.stem];
      const have = target.filter((f) => (wavs[f] || {})[c.stem]);
      const n = specs[c.stem] || 0;
      el.classList.remove('done', 'some', 'na');
      el.classList.toggle('done', target.length > 0 && have.length === target.length);
      el.classList.toggle('some', have.length > 0 && have.length < target.length);
      if (target.length > 0 && have.length === target.length) done++;
      el.querySelector('.n').textContent = n ? n : '';
      el.title = target.map((f) => f + ': ' + ((wavs[f] || {})[c.stem] || 0) + ' WAV file(s)').concat([n + ' spectrogram(s)']).join('\\n');
    });
    $('keys-done').textContent = done + ' / ' + CLASSES.length + ' keys';
    $('spec-total').textContent = totalSpecs + ' spectrograms';
  }
}

// ---- audio input (laptop microphone) ----------------------------------
let micListSig = null;
function renderMicPicker(s) {
  const mic = s.mic;
  const wrap = $('mic-picker');
  const sel = $('mic-select');
  if (!mic || !mic.devices || !mic.devices.length) {
    wrap.hidden = true;
    return;
  }
  wrap.hidden = false;
  const sig = JSON.stringify({ devices: mic.devices, active: mic.active });
  if (sig !== micListSig) {
    micListSig = sig;
    sel.innerHTML = mic.devices.map((d) =>
      '<option value="' + d.index + '"' + (d.index === mic.active ? ' selected' : '') + '>' +
      esc(d.name) + ' [' + esc(d.hostapi) + ']' + (d.default ? ' (Default)' : '') + '</option>'
    ).join('');
  }
  sel.disabled = busy || recording || sessionActive || liveBusy;
}
$('mic-select').addEventListener('change', (e) => {
  const id = Number(e.target.value);
  if (Number.isFinite(id) && !busy) post('/api/mic/select', { device: id });
});
function renderSources(s) {
  renderMicPicker(s);
  $('source-count').textContent = s.sources.length ? s.sources.length + ' ready' : '0';
  const box = $('sources');
  const micErr = s.mic && s.mic.error ? '<p class="error">' + esc(s.mic.error) + '</p>' : '';
  if (!s.sources.length) {
    box.innerHTML = '<p class="empty">Laptop microphone is not connected yet.</p>' + micErr;
    return;
  }
  const existing = new Map([...box.querySelectorAll('.source-card')].map((el) => [el.dataset.name, el]));
  if (box.querySelector('.empty') || box.querySelector('.error')) box.innerHTML = '';
  s.sources.forEach((p, i) => {
    let el = existing.get(p.name);
    if (!el) {
      el = document.createElement('div');
      el.className = 'source-card';
      el.dataset.name = p.name;
      el.innerHTML = '<div class="head"><div><div class="name"></div><div class="meta"></div></div><span class="pill"></span></div>' +
        '<div class="meter-line"><div class="meter"><div></div></div><span class="db"></span></div><div class="flags"></div>';
    }
    if (box.children[i] !== el) box.insertBefore(el, box.children[i] || null);
    existing.delete(p.name);
    el.querySelector('.name').textContent = p.name;
    el.querySelector('.meta').textContent = (p.device_label || 'Laptop microphone') + ' \\u00b7 ' + p.transport + ' \\u00b7 ' + (p.sample_rate / 1000).toFixed(1) + ' kHz';
    const pill = el.querySelector('.pill');
    if (p.stalled) { pill.className = 'pill bad'; pill.textContent = p.silent_s ? 'No audio for ' + Math.round(p.silent_s) + ' s' : 'No audio'; }
    else if (p.in_take) { pill.className = 'pill rec'; pill.textContent = 'Recording'; }
    else { pill.className = 'pill ok'; pill.textContent = 'Active'; }
    el.querySelector('.meter > div').style.transform = 'scaleX(' + (1 - meterScale(p.level)).toFixed(3) + ')';
    el.querySelector('.db').textContent = dbText(p.level);
    const st = p.settings || {};
    el.querySelector('.flags').innerHTML = flagHtml('Echo cancel', st.echoCancellation) +
      flagHtml('Noise supp.', st.noiseSuppression) + flagHtml('Auto gain', st.autoGainControl);
  });
  existing.forEach((el) => el.remove());
  if (micErr) box.insertAdjacentHTML('beforeend', micErr);
}

// ---- take and results -------------------------------------------------
function renderTake(s) {
  const box = $('take');
  const t = s.take;
  if (t) {
    box.className = 'take rec';
    const total = t.seconds > 0 ? ' / ' + t.seconds.toFixed(0) + ' s' : '';
    const head = t.lead_in > 0
      ? '<span class="big">Get ready...</span><span class="pill warn">starts in ' + t.lead_in.toFixed(1) + ' s</span>'
      : '<span class="big">' + t.elapsed.toFixed(1) + ' s' + total + '</span><span class="pill rec">REC <span class="key">' + esc(t.key) + '</span></span>';
    const width = t.seconds > 0 ? Math.min(100, 100 * t.elapsed / t.seconds) : 0;
    const per = t.sources.map((p) => esc(p.name) + ': ' + p.seconds.toFixed(1) + ' s' + (p.lost ? ' (stopped)' : '')).join(' \\u00b7 ');
    box.innerHTML = '<div class="line">' + head + '</div>' +
      (t.seconds > 0 ? '<div class="bar"><div style="width:' + width.toFixed(1) + '%"></div></div>' : '') +
      '<div class="line"><span class="empty">File: ' + esc(t.base) + '.wav \\u00b7 ' + per + '</span></div>';
  } else if (s.saving) {
    box.className = 'take';
    box.innerHTML = '<span class="empty">Saving...</span>';
  } else {
    box.className = 'take';
    box.innerHTML = s.sources.length
      ? '<span class="empty">Ready. Type a key or select one below, then click Start.</span>'
      : '<span class="empty">Waiting for the laptop microphone.</span>';
  }
}

let lastShown = null;
function renderLast(s) {
  const last = s.last;
  const sig = JSON.stringify(last);  // take numbers start again after a server restart
  if (sig === lastShown) return;
  lastShown = sig;
  if (!last) { $('last').innerHTML = '<p class="empty">Nothing recorded yet.</p>'; return; }
  const head = '<div class="last-head"><span>Take ' + last.number + ' · key <span class="mono key-name">' + esc(last.key) + '</span></span>' +
    (last.deleted
      ? '<span class="pill">Deleted</span>'
      : '<button class="btn small danger-outline" type="button" data-delete="' + last.number + '">Delete take</button>') + '</div>';
  $('last').innerHTML = head + '<div class="' + (last.deleted ? 'deleted' : '') + '">' + last.results.map((r) => {
    const info = r.path ? r.seconds.toFixed(1) + ' s · peak ' + r.peak.toFixed(3) : 'not saved';
    const clicks = r.clicks === null || r.clicks === undefined ? ''
      : '<div class="clicks"><b>' + r.clicks + '</b> spectrograms from ' + r.sounds + ' detected sounds</div>';
    const warn = r.warnings.length
      ? '<ul>' + r.warnings.map((w) => '<li>' + esc(w) + '</li>').join('') + '</ul>'
      : '<div class="ok-line">OK</div>';
    return '<div class="result"><div class="head"><span>' + esc(r.source) + '</span><span>' + info + '</span></div>' +
      (r.path ? '<code class="path">' + esc(r.path) + '</code>' : '') + clicks + warn + '</div>';
  }).join('') + '</div>';
}
$('last').addEventListener('click', (e) => {
  const button = e.target.closest('[data-delete]');
  if (!button || busy) return;
  const number = Number(button.dataset.delete);
  if (confirm('Delete take ' + number + '? This deletes its WAV files and spectrograms.')) {
    post('/api/delete-last', { number: number });
  }
});

// ---- dataset session --------------------------------------------------
const SENTENCES = [
  'the quick brown fox jumps over the lazy dog',
  'pack my box with five dozen liquor jugs',
  'how vexingly quick daft zebras jump',
  'the five boxing wizards jump quickly',
  'sphinx of black quartz judge my vow',
  'we promptly judged antique ivory buckles for the next prize',
  'a wizard job is to vex chumps quickly in fog',
  'jackdaws love my big sphinx of quartz',
  'the job requires extra pluck and zeal from every young wage earner',
  'bright vixens jump dozy fowl quack',
  'quick zephyrs blow vexing daft jim',
  'two driven jocks help fax my big quiz',
];
const RARE = [  // dense in the letters natural English almost never gives (j q x z k v w y)
  'jazzy foxes quiz vexed wizards quickly',
  'the lazy major vowed to fix my jinxed quartz box',
  'buzzing zebras vex quick jumpy jackals',
  'a quirky klutz waxed the jolly viking kayak',
  'vexing jackdaws zigzag by the quiet foxy wizard',
  'quack jinx vow zeal keg wyvern jazz',
  'exquisite jonquils vex the puzzled zookeeper',
  'kooky wizards juggle vivid quartz jigsaws',
];
const DIGITS = [
  'order 1024 units at 37 each by 09 05 2026',
  '7 times 8 is 56 and 6 times 9 is 54 and 3 times 4 is 12',
  'call 071 234 8890 then room 405 at 6 30 and 2 15',
  'items 1 2 3 4 5 6 7 8 9 and 0 are all ready to go',
];
const PUNCT = [
  "it's a well made plan; however, we must re check it.",
  'files: a.txt, b.log, c/data.csv - keep them all.',
  "don't forget: bread, eggs, milk; and more.",
  'use the path /home/user/work = done [ok]; next.',
];
// Which keys the current session still needs most, from the live counts and the targets.
function keyDeficit(group) {
  const live = (state && state.session && state.session.key_counts) || {};
  const done = (state && state.dataset && state.dataset.presses) || {};
  let worst = 0;
  CLASSES.forEach((c) => {
    if (!c.target || group.indexOf(c.stem) < 0) return;
    const have = (live[c.stem] || 0) + (done[c.stem] || 0);
    worst = Math.max(worst, (c.target - have) / c.target);
  });
  return worst;  // 0 = all reached, 1 = none yet
}
const DIGIT_STEMS = '0123456789'.split('');
const PUNCT_STEMS = ['sym_minus', 'sym_equal', 'sym_bracket_open', 'sym_bracket_close', 'sym_backslash',
  'sym_semicolon', 'sym_single_quote', 'sym_comma', 'sym_dot', 'sym_slash'];
const RARE_STEMS = 'jqxzkvwy'.split('');
let sinceSpecial = 0;
// Focused session: type only a chosen set of keys (for a quick mini dataset).
let focusChars = [], focusStems = [], focusTarget = 25;
function parseFocus(text) {
  const chars = [], stems = [];
  (text || '').replace(/,/g, ' ').split(/\\s+/).forEach((tok) => {
    if (!tok) return;
    const add = (c) => { const k = CLASSES.find((x) => x.char === c); if (k && chars.indexOf(c) < 0) { chars.push(c); stems.push(k.stem); } };
    const low = tok.toLowerCase();
    if (low === 'space') add(' ');
    else { const byStem = CLASSES.find((x) => x.stem === low); if (byStem) add(byStem.char); else for (const ch of tok) { if (CLASSES.find((x) => x.char === ch)) add(ch); } }
  });
  return { chars, stems };
}
function focusLine() {
  const letters = focusChars.filter((c) => c !== ' ');
  if (!letters.length) return focusChars.join(' ') || ' ';
  const words = [], n = 4 + ((Math.random() * 3) | 0);
  for (let i = 0; i < n; i++) {
    let w = ''; const L = 2 + ((Math.random() * 4) | 0);
    for (let k = 0; k < L; k++) w += letters[(Math.random() * letters.length) | 0];
    words.push(w);
  }
  return words.join(' ');
}
function nextPromptLine() {
  if (focusChars.length) return focusLine();  // mini session: only the chosen keys
  // Mostly natural sentences for flow; every few lines, serve the group that is most behind,
  // so rare letters, digits and punctuation reach their target instead of lagging forever.
  sinceSpecial++;
  if (sinceSpecial >= 2) {
    const groups = [[DIGIT_STEMS, DIGITS], [PUNCT_STEMS, PUNCT], [RARE_STEMS, RARE]];
    let best = null, bestD = 0.15;  // only break the flow if a group is clearly behind
    groups.forEach(([stems, lines]) => { const d = keyDeficit(stems); if (d > bestD) { bestD = d; best = lines; } });
    if (best) { sinceSpecial = 0; return best[(Math.random() * best.length) | 0]; }
  }
  return SENTENCES[(Math.random() * SENTENCES.length) | 0];
}
let promptLine = '', promptNext = '', typed = 0;
function setPrompt() {
  const line = promptLine;
  let html = '';
  for (let i = 0; i < line.length; i++) {
    const cls = i < typed ? 'ok' : i === typed ? 'cur' : '';
    const ch = line[i] === ' ' ? '\\u00a0' : esc(line[i]);
    html += cls ? '<span class="' + cls + '">' + ch + '</span>' : ch;
  }
  if (typed >= line.length) html += '<span class="cur">\\u21b5</span>';  // return symbol
  $('prompt').innerHTML = html || '&nbsp;';
  $('prompt-next').textContent = promptNext;
}
function newPrompt() { promptLine = nextPromptLine(); promptNext = nextPromptLine(); typed = 0; setPrompt(); }
function advancePrompt() { promptLine = promptNext; promptNext = nextPromptLine(); typed = 0; setPrompt(); }

// Key presses go to the server over a WebSocket, each stamped with this page's clock.
let inputWs = null, pingTimer = null;
function openInputWs() {
  try {
    inputWs = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws/input');
  } catch (e) { inputWs = null; return; }
  inputWs.onclose = () => { inputWs = null; };
}
function sendInput(obj) {
  if (!inputWs || inputWs.readyState !== 1) return;
  obj.sent = performance.now();
  try { inputWs.send(JSON.stringify(obj)); } catch (e) {}
}
function startPings() { stopPings(); pingTimer = setInterval(() => sendInput({ type: 'ping' }), 400); }
function stopPings() { if (pingTimer) { clearInterval(pingTimer); pingTimer = null; } }

function onSessionKeyDown(e) {
  if (e.key === 'Escape') { if (!busy) stopSession(); return; }
  if (e.metaKey || e.ctrlKey || e.altKey) return;  // let shortcuts (copy, reload) work
  e.preventDefault();
  if (e.repeat) return;  // a held key makes one sound, record it once
  sendInput({ type: 'key', code: e.code, key: e.key.length === 1 ? e.key : '', down: performance.now(),
              shift: e.shiftKey, ctrl: e.ctrlKey, alt: e.altKey, meta: e.metaKey });
  // Advance the prompt so the typist has something to follow. It never blocks typing.
  if (e.key === 'Backspace') { if (typed > 0) typed--; setPrompt(); return; }
  if (e.key === 'Enter') { advancePrompt(); return; }
  if (e.key.length === 1) {
    if (typed < promptLine.length && e.key === promptLine[typed]) { typed++; }
    else if (typed < promptLine.length) { typed++; }  // wrong key still moves on; the label is the real key
    if (typed >= promptLine.length) { /* wait for Enter or Space */ }
    if (e.key === ' ' && typed >= promptLine.length) { advancePrompt(); return; }
    setPrompt();
  }
}
function onSessionKeyUp(e) {
  if (!sessionActive) return;
  if (e.key.length === 1 || ['Enter', 'Backspace', 'Space', 'Tab'].includes(e.key) || e.code) {
    sendInput({ type: 'up', code: e.code, up: performance.now() });
  }
}
function reportFocus(focused) { if (sessionActive) sendInput({ type: 'focus', focused: focused }); }

function startSession() {
  if (busy || sessionActive) return;
  const f = parseFocus($('focus-keys').value);
  focusChars = f.chars; focusStems = f.stems;
  focusTarget = Math.max(1, Math.min(1000, Number($('focus-target').value) || 40));
  openInputWs();
  startPings();
  sinceSpecial = 0; newPrompt();
  post('/api/session/start', { typist: $('typist').value, note: $('note').value,
    keys: focusStems, target: focusChars.length ? focusTarget : 0 });
}
function stopSession() {
  stopPings();
  if (inputWs) { try { inputWs.close(); } catch (e) {} inputWs = null; }
  post('/api/session/stop');
}
$('ds-start').addEventListener('click', startSession);
$('ds-stop').addEventListener('click', stopSession);
$('typing').addEventListener('click', () => { if (sessionActive) window.focus(); });
$('focus-warn').addEventListener('click', () => window.focus());
window.addEventListener('blur', () => reportFocus(false));
window.addEventListener('focus', () => reportFocus(true));
$('ds-report').addEventListener('click', (e) => {
  const b = e.target.closest('[data-del-session]');
  if (!b || busy) return;
  if (confirm('Delete session ' + b.dataset.delSession + '? This deletes its audio, labels and all its spectrograms.')) {
    post('/api/session/delete', { id: b.dataset.delSession });
  }
});

function fmtTime(s) { const m = Math.floor(s / 60); return m + ':' + String(Math.floor(s % 60)).padStart(2, '0'); }
let dsRunShown = false;
function renderDataset(s) {
  const ds = s.session, proc = s.processing;
  $('ds-total').textContent = ((s.dataset || {}).sessions || 0) + ' sessions';
  $('ds-sources').textContent = s.sources.length
    ? 'Recording from ' + s.sources.map((p) => p.name).join(', ') + '.'
    : 'Waiting for the laptop microphone.';
  $('ds-start').disabled = busy || !s.sources.length || !!s.take || !!s.live || s.saving || !!proc;
  $('ds-idle').hidden = !!ds;
  $('ds-run').hidden = !ds;
  if (ds) {
    if (!dsRunShown) { dsRunShown = true; window.focus(); }
    $('ds-time').textContent = fmtTime(ds.elapsed);
    $('ds-presses').textContent = ds.presses;
    $('ds-last').textContent = ds.last_key || '-';
    $('ds-per').innerHTML = ds.sources.map((p) => esc(p.name) + ' <b>' + p.seconds.toFixed(0) + 's</b>' + (p.lost ? ' (stopped)' : '')).join(' \\u00b7 ');
    $('focus-warn').hidden = document.hasFocus();
    $('typing').classList.toggle('blurred', !document.hasFocus());
  } else {
    dsRunShown = false;
  }
  renderSessionReport(s);
}

let reportShown = null;
function renderSessionReport(s) {
  const box = $('ds-report');
  if (s.processing) {
    reportShown = 'proc:' + s.processing.text;
    box.innerHTML = '<div class="result"><div class="head"><span>Processing session ' + esc(s.processing.id) +
      '</span></div><div class="detail">' + esc(s.processing.text) + '... Keep this page open.</div></div>';
    return;
  }
  const last = s.last_session;
  const sig = JSON.stringify(last);
  if (sig === reportShown) return;
  reportShown = sig;
  if (!last) { box.innerHTML = ''; return; }
  const head = '<div class="last-head"><span>Session ' + esc(last.id) + ' \\u00b7 ' + (last.labeled || 0) +
    ' labeled key presses \\u00b7 ' + fmtTime(last.duration_s) + '</span>' +
    (last.deleted ? '<span class="pill">Deleted</span>'
      : '<button class="btn small danger-outline" type="button" data-del-session="' + esc(last.id) + '">Delete session</button>') + '</div>';
  let body;
  if (last.error) {
    body = '<ul><li>' + esc(last.error) + '</li></ul>';
  } else {
    body = Object.entries(last.results || {}).map(([name, r]) => {
      const warn = (r.warnings || []).length ? '<ul>' + r.warnings.map((w) => '<li>' + esc(w) + '</li>').join('') + '</ul>'
        : '<div class="ok-line">OK</div>';
      return '<div class="result"><div class="head"><span>' + esc(name) + '</span><span>' + r.found + ' / ' + r.presses +
        ' found</span></div><div class="detail">delay ' + (r.latency_ms == null ? '?' : r.latency_ms + ' ms') +
        ' \\u00b7 jitter ' + (r.spread_ms == null ? '?' : '\\u00b1' + r.spread_ms + ' ms') +
        ' \\u00b7 clock ' + (r.drift_ppm == null ? '?' : r.drift_ppm + ' ppm') +
        ' \\u00b7 ' + (r.valid_clicks || 0) + ' pass the click filter</div>' + warn + '</div>';
    }).join('');
  }
  box.innerHTML = head + '<div class="' + (last.deleted ? 'deleted' : '') + '">' + body + '</div>';
}

// ---- batch record & decode ---------------------------------------------
function liveCharHtml(ev) {
  const op = (0.45 + 0.55 * (ev.conf || 0)).toFixed(2);
  if (ev.char === 'space') return '<span class="sp"> </span>';
  return '<span class="lc" style="opacity:' + op + '">' + esc(ev.char) + '</span>';
}
function renderLive(s) {
  const lv = s.live;
  $('live-card').hidden = !(s.has_model || lv);
  const canStart = !busy && s.sources.length && !s.take && !s.session && s.has_model;
  if (!lv) {
    $('live-idle').hidden = false;
    $('live-run').hidden = true;
    $('live-start').disabled = !canStart;
    $('live-source-name').textContent = s.sources.length ? s.sources[0].name : 'the laptop microphone';
    $('live-hint').textContent = !s.has_model ? 'Train a model first (python src/classifier.py --train).'
      : s.sources.length ? '' : 'Waiting for the laptop microphone.';
    $('live-model').textContent = '';
    return;
  }
  $('live-idle').hidden = true;
  $('live-run').hidden = false;
  $('live-model').textContent = lv.classes ? 'knows: ' + lv.classes.map((c) => c === 'space' ? 'space' : c).join(' ') : '';
  const banner = $('live-banner');
  const pill = $('live-pill');
  const statusEl = $('live-status-text');
  const out = $('live-out');
  const btnAgain = $('live-again');
  const btnSubmit = $('live-submit');
  const btnClear = $('live-clear');
  const btnStop = $('live-stop');
  const footHint = $('live-foot-hint');

  if (lv.on) {
    banner.className = 'take rec';
    pill.className = 'pill rec';
    pill.textContent = 'REC';
    statusEl.innerHTML = 'Recording <span class="mono">' + esc(lv.source) + '</span>' +
      (lv.connected ? '' : ' (disconnected)') + ' &middot; ' + (lv.duration_sec || 0).toFixed(1) + 's';
    btnAgain.hidden = true;
    btnSubmit.hidden = false;
    btnSubmit.disabled = busy;
    btnClear.hidden = true;
    btnStop.hidden = false;
    btnStop.disabled = busy;
    footHint.textContent = lv.loading ? 'Loading model in background... Keep typing.' : 'Model ready. Click Stop & submit audio when finished.';
    if (lv.error) {
      out.innerHTML = '<span class="waiting" style="color:var(--danger)">' + esc(lv.error) + '</span>';
    } else {
      const typedPreview = liveTyped
        ? '<div class="live-decoded-label" style="margin-top:12px">Actually Typed (this keyboard)</div><div class="live-actual-text">' + esc(liveTyped) + '</div>'
        : '<div class="live-confs" style="margin-top:8px">Type on this laptop keyboard so it records what you really typed too.</div>';
      out.innerHTML = '<span class="waiting">Recording full audio clip (' + (lv.duration_sec || 0).toFixed(1) + 's)... Click Stop &amp; submit audio when finished.</span>' + typedPreview;
    }
    return;
  }

  if (lv.processing) {
    banner.className = 'take';
    pill.className = 'pill';
    pill.textContent = 'DECODING';
    statusEl.innerHTML = 'Processing audio from <span class="mono">' + esc(lv.source) + '</span>...';
    btnAgain.hidden = true;
    btnSubmit.hidden = false;
    btnSubmit.disabled = true;
    btnClear.hidden = true;
    btnStop.hidden = true;
    footHint.textContent = 'Running denoising, click alignment, CNN + TTA, and language decoder...';
    out.innerHTML = '<span class="waiting">Processing submitted audio with model...</span>' +
      (liveTyped ? '<div class="live-decoded-label" style="margin-top:12px">Actually Typed</div><div class="live-actual-text">' + esc(liveTyped) + '</div>' : '');
    return;
  }

  const res = lv.result || {};
  banner.className = 'take';
  pill.className = 'pill';
  pill.textContent = res.error ? 'ERROR' : 'DONE';
  statusEl.innerHTML = 'Decoded <span class="mono">' + esc(lv.source || res.source || '') + '</span> &middot; ' +
    Number(res.duration_sec || 0).toFixed(1) + 's &middot; ' + (res.detected_clicks || 0) + ' clicks';
  btnAgain.hidden = false;
  btnAgain.disabled = !canStart;
  btnSubmit.hidden = true;
  btnClear.hidden = false;
  btnClear.disabled = busy;
  btnStop.hidden = true;
  footHint.textContent = 'Full recording processed once without time-series slicing.';

  if (res.error) {
    out.innerHTML = '<span class="waiting" style="color:var(--danger)">' + esc(res.error) + '</span>';
    return;
  }
  const evs = res.events || [];
  const typedHtml = res.typed_text
    ? '<div class="live-decoded-label">Actually Typed <span>' + res.typed_text.length + ' chars</span></div><div class="live-actual-text">' + esc(res.typed_text) + '</div>'
    : '<div class="live-decoded-label">Actually Typed</div><div class="live-confs" style="margin:0 0 12px 0">(not captured from keyboard — focus this page while typing to compare)</div>';
  if (!evs.length) {
    out.innerHTML = typedHtml + '<span class="waiting">No valid keystroke clicks detected in this recording.</span>';
    return;
  }
  const rawHtml = evs.map(liveCharHtml).join('');
  const decoded = res.decoded_text || res.raw_text || '';
  const decAcc = res.decoded_accuracy != null ? '<span class="live-acc">' + res.decoded_accuracy + '% match</span>' : '';
  const rawAcc = res.raw_accuracy != null ? '<span class="live-acc">' + res.raw_accuracy + '% match</span>' : '';
  const confLine = evs.map((e) => (e.char === 'space' ? '[sp]' : esc(e.char)) + ' ' + Math.round((e.conf || 0) * 100) + '%').join(' · ');
  out.innerHTML =
    typedHtml +
    '<div class="live-decoded-label"><span>Decoded Text</span>' + decAcc + '</div>' +
    '<div class="live-decoded-text">' + esc(decoded) + '</div>' +
    '<div class="live-decoded-label"><span>Raw Model Keys</span>' + rawAcc + '</div>' +
    '<div class="live-raw-text">' + rawHtml + '</div>' +
    '<div class="live-confs">' + confLine + '</div>';
}
function startLive() {
  if (busy) return;
  liveTyped = '';
  if (document.activeElement) document.activeElement.blur();
  post('/api/live/start', { source: (state && state.sources[0] && state.sources[0].name) || '' });
}
function submitLive() {
  if (busy) return;
  if (document.activeElement) document.activeElement.blur();
  post('/api/live/submit', { typed: liveTyped });
}
function stopLive() { liveTyped = ''; post('/api/live/stop'); }
function clearLive() { liveTyped = ''; post('/api/live/stop', { clear: true }); }
$('live-start').addEventListener('click', startLive);
$('live-again').addEventListener('click', startLive);
$('live-submit').addEventListener('click', submitLive);
$('live-stop').addEventListener('click', stopLive);
$('live-clear').addEventListener('click', clearLive);

function render(s) {
  state = s;
  recording = !!s.take;
  sessionActive = !!s.session;
  liveActive = !!(s.live && s.live.on);
  liveBusy = !!(s.live && (s.live.on || s.live.processing));
  const blocked = recording || sessionActive || liveBusy || s.saving || !!s.processing;
  startBtn.disabled = busy || blocked || !s.sources.length;
  stopBtn.disabled = busy || !recording;
  keyInput.disabled = recording || sessionActive || liveBusy;
  secondsInput.disabled = recording || sessionActive || liveBusy;
  renderSources(s);
  renderTake(s);
  renderLast(s);
  renderDataset(s);
  renderLive(s);
  renderKeys(s);
}

function showError(text) { $('form-error').textContent = text || ''; }

async function post(url, body) {
  busy = true;
  if (state) render(state);
  try {
    const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
    const j = await r.json();
    if (!r.ok) { showError(j.error || 'Request failed.'); return; }
    showError('');
    busy = false;
    render(j);
  } catch (e) {
    showError('The server does not answer.');
  } finally {
    busy = false;
    if (state) render(state);
  }
}

$('form').addEventListener('submit', (e) => {
  e.preventDefault();
  if (recording || busy) return;
  if (document.activeElement) document.activeElement.blur();
  post('/api/start', { key: keyInput.value, seconds: Number(secondsInput.value || 0) });
});
stopBtn.addEventListener('click', () => post('/api/stop'));

// While recording, the keys you tap must not type into the page or scroll it.
window.addEventListener('keydown', (e) => {
  if (liveActive) {
    if (e.key === 'Escape') { if (!busy) stopLive(); return; }
    if (e.metaKey || e.ctrlKey || e.altKey) return;  // let shortcuts work
    e.preventDefault();  // the keys are for the microphone to hear, not to type into the page
    if (!e.repeat) {
      if (e.key === 'Backspace') {
        liveTyped = liveTyped.slice(0, -1);
      } else if (e.code === 'Space' || e.key === ' ') {
        liveTyped += ' ';
      } else if (e.key.length === 1) {
        liveTyped += e.key.toLowerCase();
      }
      if (state) renderLive(state);
    }
    return;
  }
  if (sessionActive) { onSessionKeyDown(e); return; }
  if (!recording) return;
  e.preventDefault();
  e.stopPropagation();
  if (e.key === 'Escape' && !e.repeat && !busy) post('/api/stop');
}, true);
window.addEventListener('keyup', (e) => { if (sessionActive) onSessionKeyUp(e); }, true);

async function poll() {
  try {
    const r = await fetch('/api/status', { cache: 'no-store' });
    render(await r.json());
    failures = 0;
    $('server').className = 'pill ok';
    $('server').textContent = 'Server connected';
  } catch (e) {
    if (++failures > 2) {
      $('server').className = 'pill bad';
      $('server').textContent = 'Server stopped';
      recording = false;
      if (sessionActive) { sessionActive = false; stopPings(); if (inputWs) { try { inputWs.close(); } catch (err) {} inputWs = null; } }
      $('ds-start').disabled = true;
      startBtn.disabled = stopBtn.disabled = true;
      keyInput.disabled = secondsInput.disabled = false;
      $('source-count').textContent = '0';
      $('sources').innerHTML = '<p class="empty">The server does not run. Start it again with python src/laptop_recorder.py.</p>';
      $('take').className = 'take';
      $('take').innerHTML = '<span class="empty">Waiting for the server.</span>';
    }
  }
  setTimeout(poll, 250);
}
markSelected();
poll();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
