"""Signal processing pipeline: onset detection, slicing, and Mel-spectrogram generation.
OWNER: Member 1
"""

from typing import List, Tuple
import numpy as np


SAMPLE_RATE = 44100
WINDOW_MS = 70  # 70 ms total window
PRE_ONSET_MS = 10  # 10 ms before click peak
POST_ONSET_MS = 60  # 60 ms after click peak
N_MELS = 64
HOP_LENGTH = 128
N_FFT = 1024


def detect_onsets(audio: np.ndarray, sr: int = SAMPLE_RATE) -> List[int]:
    """Detect sample indices where keystroke clicks occur.
    
    Args:
        audio: 1D float numpy array of audio samples.
        sr: Sampling rate.
        
    Returns:
        List of sample indices marking the onset of each keystroke.
    """
    # Placeholder for Member 1 implementation using librosa.onset.onset_detect
    # or energy thresholding.
    # import librosa
    # return librosa.onset.onset_detect(y=audio, sr=sr, units='samples')
    return []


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
    hop_length: int = HOP_LENGTH
) -> np.ndarray:
    """Compute a normalized Mel-spectrogram for a single keystroke slice.
    
    Args:
        audio_slice: 1D audio sample array.
        sr: Sampling rate.
        n_mels: Number of Mel frequency bands.
        n_fft: FFT window size.
        hop_length: Hop length between frames.
        
    Returns:
        2D numpy array of shape (n_mels, time_frames), normalized [0, 1].
    """
    # Member 1 implementation:
    # mel = librosa.feature.melspectrogram(y=audio_slice, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
    # mel_db = librosa.power_to_db(mel, ref=np.max)
    # return (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-6)
    return np.zeros((n_mels, 32), dtype=np.float32)
