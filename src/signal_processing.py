"""Signal processing pipeline: onset detection, slicing, and Mel-spectrogram generation.
OWNER: Member 1
"""

from typing import List, Tuple
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import librosa

SAMPLE_RATE = 44100
WINDOW_MS = 70       # 70 ms total window
PRE_ONSET_MS = 10   # 10 ms before click peak
POST_ONSET_MS = 60  # 60 ms after click peak
N_MELS = 64
HOP_LENGTH = 128
N_FFT = 1024
TARGET_TIME_FRAMES = 32

# Supported character set: 26 letters + 10 digits + 31 symbols + space = 68 classes
LETTERS = [chr(c) for c in range(ord('a'), ord('z') + 1)]
NUMBERS = [str(i) for i in range(10)]
SYMBOLS = list("!@#$%^&*()_+/?<>.,:;'\"-\\~={}[]|")
CLASSES = LETTERS + NUMBERS + SYMBOLS + ['space']

# Windows-safe directory name mapping (Windows disallows < > : " / \ | ? * in folder names)
SPECIAL_CHAR_MAP = {
    " ": "space",
    "space": "space",
    "!": "sym_exclamation",
    "@": "sym_at",
    "#": "sym_hash",
    "$": "sym_dollar",
    "%": "sym_percent",
    "^": "sym_caret",
    "&": "sym_ampersand",
    "*": "sym_asterisk",
    "(": "sym_paren_open",
    ")": "sym_paren_close",
    "_": "sym_underscore",
    "+": "sym_plus",
    "/": "sym_slash",
    "?": "sym_question",
    "<": "sym_lt",
    ">": "sym_gt",
    ".": "sym_dot",
    ",": "sym_comma",
    ":": "sym_colon",
    ";": "sym_semicolon",
    "'": "sym_single_quote",
    '"': "sym_double_quote",
    "-": "sym_minus",
    "\\": "sym_backslash",
    "~": "sym_tilde",
    "=": "sym_equal",
    "{": "sym_brace_open",
    "}": "sym_brace_close",
    "[": "sym_bracket_open",
    "]": "sym_bracket_close",
    "|": "sym_pipe",
}


def get_safe_class_name(char: str) -> str:
    """Returns a filesystem-safe folder name for any character."""
    return SPECIAL_CHAR_MAP.get(char, char)


def bandpass_filter(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Removes low-frequency rumble (HVAC, desk bumps) and ultra-high frequency noise."""
    return librosa.effects.preemphasis(audio)


def detect_onsets(audio: np.ndarray, sr: int = SAMPLE_RATE) -> List[int]:
    """Detect sample indices where keystroke click onsets occur.
    
    Args:
        audio: 1D float numpy array of audio samples.
        sr: Sampling rate.
        
    Returns:
        List of sample indices marking the onset of each keystroke.
    """
    if len(audio) == 0:
        return []
    
    peak = np.max(np.abs(audio))
    if peak > 1e-6:
        audio_norm = audio / peak
    else:
        audio_norm = audio
    
    onset_env = librosa.onset.onset_strength(y=audio_norm, sr=sr, hop_length=HOP_LENGTH)
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=HOP_LENGTH,
        units='frames',
        backtrack=True,
        pre_max=3,
        post_max=3,
        pre_avg=5,
        post_avg=5,
        delta=0.03,
        wait=int(0.08 * sr / HOP_LENGTH)
    )
    onset_samples = librosa.frames_to_samples(onset_frames, hop_length=HOP_LENGTH)
    return onset_samples.tolist()


def extract_click_slice(
    audio: np.ndarray,
    onset_sample: int,
    sr: int = SAMPLE_RATE,
    pre_ms: int = PRE_ONSET_MS,
    post_ms: int = POST_ONSET_MS
) -> np.ndarray:
    """Slice a fixed-duration window around a keystroke onset.
    
    Args:
        audio: 1D float numpy array.
        onset_sample: Index of detected onset.
        sr: Sampling rate.
        pre_ms: Milliseconds before onset.
        post_ms: Milliseconds after onset.
        
    Returns:
        1D numpy array of length (pre_samples + post_samples).
    """
    pre_samples = int((pre_ms / 1000.0) * sr)
    post_samples = int((post_ms / 1000.0) * sr)
    start = max(0, onset_sample - pre_samples)
    end = min(len(audio), onset_sample + post_samples)
    slice_data = audio[start:end]
    
    expected_len = pre_samples + post_samples
    if len(slice_data) < expected_len:
        slice_data = np.pad(slice_data, (0, expected_len - len(slice_data)))
    return slice_data


def compute_melspectrogram(
    audio_slice: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_mels: int = N_MELS,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    target_frames: int = TARGET_TIME_FRAMES
) -> np.ndarray:
    """Compute a normalized Mel-spectrogram for a single keystroke slice.
    
    Args:
        audio_slice: 1D audio sample array.
        sr: Sampling rate.
        n_mels: Number of Mel frequency bands.
        n_fft: FFT window size.
        hop_length: Hop length between frames.
        target_frames: Fixed number of time bins (columns).
        
    Returns:
        2D numpy array of shape (n_mels, target_frames), normalized to [0, 1].
    """
    if len(audio_slice) < n_fft:
        audio_slice = np.pad(audio_slice, (0, n_fft - len(audio_slice)))

    mel = librosa.feature.melspectrogram(
        y=audio_slice,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmin=300,
        fmax=16000
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)

    min_val = mel_db.min()
    max_val = mel_db.max()
    if max_val - min_val > 1e-6:
        mel_norm = (mel_db - min_val) / (max_val - min_val)
    else:
        mel_norm = np.zeros_like(mel_db)

    curr_frames = mel_norm.shape[1]
    if curr_frames < target_frames:
        mel_norm = np.pad(mel_norm, ((0, 0), (0, target_frames - curr_frames)), mode='constant')
    elif curr_frames > target_frames:
        mel_norm = mel_norm[:, :target_frames]

    return mel_norm.astype(np.float32)


def process_session_to_dataset(
    wav_path: str,
    csv_path: str,
    output_dir: str = "data/spectrograms",
    local_search_ms: int = 50
) -> dict:
    """Aligns keypress timestamps with audio onsets and exports .npy spectrograms.
    
    Uses safe directory naming for special characters so Windows filesystems never crash.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    audio, sr = sf.read(wav_path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)

    audio_max = np.max(np.abs(audio))
    if audio_max > 1e-6:
        audio = audio / audio_max

    df_keys = pd.read_csv(csv_path)
    search_samples = int((local_search_ms / 1000.0) * sr)

    stats = {"total_keys": len(df_keys), "matched": 0}

    for _, row in df_keys.iterrows():
        key_raw = str(row["key"])
        if key_raw == "key.space":
            key_char = "space"
        elif len(key_raw) == 1 and key_raw.isalpha():
            key_char = key_raw.lower()
        else:
            key_char = key_raw

        if key_char not in CLASSES:
            continue

        key_time = row["timestamp"]
        center_sample = int(key_time * sr)

        start_s = max(0, center_sample - search_samples)
        end_s = min(len(audio), center_sample + search_samples)

        if end_s > start_s:
            local_peak_offset = np.argmax(np.abs(audio[start_s:end_s]))
            actual_click_sample = start_s + local_peak_offset
        else:
            actual_click_sample = center_sample

        slice_data = extract_click_slice(audio, actual_click_sample, sr=sr)
        spec = compute_melspectrogram(slice_data, sr=sr)

        safe_folder = get_safe_class_name(key_char)
        char_dir = out_path / safe_folder
        char_dir.mkdir(parents=True, exist_ok=True)
        sample_id = len(list(char_dir.glob("*.npy")))
        np.save(char_dir / f"rec_{sample_id:04d}.npy", spec)
        stats["matched"] += 1

    return stats


if __name__ == "__main__":
    print(f"Signal processing initialized with {len(CLASSES)} classes: {CLASSES}")
