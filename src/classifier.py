"""Keystroke Mel-spectrogram Classifier (PyTorch).
OWNER: Member 2

Improved trainer for small, imbalanced datasets:
  - drops classes with too few samples
  - stratified train/val split (every kept class appears in both)
  - class-weighted loss (rare keys are not ignored)
  - light spectrogram augmentation (SpecAugment-style) to multiply data
  - early stopping on best validation accuracy
  - per-class validation report
Keeps KeystrokeCNN and KeystrokePredictor compatible with web_decoder.py and laptop_recorder.py.
"""

import sys
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

try:
    from src.signal_processing import CLASSES, get_safe_class_name
except ModuleNotFoundError:
    from signal_processing import CLASSES, get_safe_class_name

NUM_CLASSES = len(CLASSES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASSES)}

# Any class with fewer than this many recorded samples is skipped during training.
# It cannot be learned or validated from 1-3 examples.
MIN_SAMPLES_PER_CLASS = 6


class KeystrokeCNN(nn.Module):
    """Lightweight 2D CNN for 64x32 Mel-spectrogram classification."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)  # raised from 0.3 to fight overfitting
        # Input: 64x32 -> Pool 3 times: 8x4 -> 128 * 8 * 4 = 4096
        self.fc1 = nn.Linear(128 * 8 * 4, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


def _time_stretch_spec(spec: np.ndarray, rate: float) -> np.ndarray:
    """Stretches/compresses a (64, 32) spectrogram along time axis and pads/crops to 32."""
    n_mels, n_frames = spec.shape
    new_frames = max(4, int(round(n_frames * rate)))
    t = torch.from_numpy(spec).unsqueeze(0).unsqueeze(0)  # (1, 1, 64, 32)
    stretched = F.interpolate(t, size=(n_mels, new_frames), mode="bilinear", align_corners=False)[0, 0].numpy()
    if new_frames < n_frames:
        out = np.zeros((n_mels, n_frames), dtype=np.float32)
        out[:, :new_frames] = stretched
        return out
    return stretched[:, :n_frames].astype(np.float32)


def _augment(spec: np.ndarray) -> np.ndarray:
    """Audio-inspired SpecAugment + time-stretch + gain jitter (train only)."""
    spec = spec.copy()

    # 1. Time stretch (simulates faster/slower/harder/softer taps)
    if np.random.rand() < 0.65:
        rate = float(np.random.uniform(0.82, 1.22))
        spec = _time_stretch_spec(spec, rate)

    # 2. Brightness & contrast jitter (bridges different room/mic distances)
    gain = float(np.random.uniform(0.88, 1.12))
    bias = float(np.random.uniform(-0.03, 0.03))
    spec = spec * gain + bias + np.random.normal(0, 0.025, spec.shape).astype(np.float32)

    # 3. Random time shift (roll a few frames)
    shift = np.random.randint(-3, 4)
    if shift != 0:
        spec = np.roll(spec, shift, axis=1)

    # 4. Stacked SpecAugment (2 freq masks + 2 time masks)
    for _ in range(2):
        if np.random.rand() < 0.45:
            f = np.random.randint(1, 7)
            f0 = np.random.randint(0, max(1, spec.shape[0] - f))
            spec[f0:f0 + f, :] = 0.0
        if np.random.rand() < 0.45:
            t = np.random.randint(1, 5)
            t0 = np.random.randint(0, max(1, spec.shape[1] - t))
            spec[:, t0:t0 + t] = 0.0

    return np.clip(spec, 0.0, 1.0).astype(np.float32)


class KeystrokeDataset(Dataset):
    """Loads .npy spectrograms. Optional augmentation and explicit file list."""

    def __init__(self, samples: List[Tuple[Path, int]], augment: bool = False):
        self.samples = samples
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        file_path, label = self.samples[idx]
        spec = np.load(file_path).astype(np.float32)
        if self.augment:
            spec = _augment(spec)
        tensor = torch.tensor(spec).unsqueeze(0)  # (1, 64, 32)
        return tensor, torch.tensor(label, dtype=torch.long)


def _collect_samples(data_dir: Path, source: str = None, session: str = None, only: set = None):
    """Returns {class_idx: [filepaths]} for classes with any samples.

    Optional filters pick a subset of the saved spectrograms:
      source  -> only files from this mic/source (name starts with '<source>-')
      session -> only files from this session    (name contains '-<session>__')
      only    -> only these classes              (set of characters, e.g. {'a','s','d'})
    """
    per_class = {}
    for char in CLASSES:
        if only is not None and char not in only:
            continue
        folder = data_dir / get_safe_class_name(char)
        if folder.exists():
            files = sorted(folder.glob("*.npy"))
            if source:
                files = [f for f in files if f.name.startswith(f"{source}-")]
            if session:
                files = [f for f in files if f"-{session}__" in f.name]
            if files:
                per_class[CLASS_TO_IDX[char]] = files
    return per_class


def parse_key_set(text: str) -> set:
    """Parses '10 keys' text like 'a s d f g h j k l space' or 'asdfghjkl' into characters."""
    out = set()
    for token in text.replace(",", " ").split():
        t = token.strip()
        low = t.lower()
        if low in ("space", " "):
            out.add("space" if "space" in CLASSES else " ")
        elif low in SAFE_TO_CHAR:
            out.add(SAFE_TO_CHAR[low])
        elif len(t) == 1 and t in CLASS_TO_IDX:
            out.add(t)
        elif len(t) == 1 and low in CLASS_TO_IDX:
            out.add(low)
        else:
            for ch in t:  # a run like 'asdfghjkl'
                if ch in CLASS_TO_IDX:
                    out.add(ch)
    return out


SAFE_TO_CHAR = {get_safe_class_name(c): c for c in CLASSES}


def _stratified_split(per_class: dict, val_frac: float = 0.2, seed: int = 42):
    """Per-class split so every kept class appears in both train and val."""
    rng = np.random.default_rng(seed)
    train, val = [], []
    kept = []
    for idx, files in per_class.items():
        if len(files) < MIN_SAMPLES_PER_CLASS:
            continue
        kept.append(idx)
        files = list(files)
        rng.shuffle(files)
        n_val = max(1, int(round(len(files) * val_frac)))
        n_val = min(n_val, len(files) - 1)  # keep at least 1 in train
        val += [(f, idx) for f in files[:n_val]]
        train += [(f, idx) for f in files[n_val:]]
    return train, val, kept


def train_model(epochs: int = 60, batch_size: int = 16, lr: float = 1e-4, save_path: str = None,
                source: str = None, session: str = None, only: set = None):
    """Trains the KeystrokeCNN with stratified split, class weights, and augmentation.

    source/session/only limit the training data (see _collect_samples), for a focused
    test such as a single laptop mic, 10-key mini dataset.
    """
    save_path = Path(save_path or (PROJECT_ROOT / "models" / "best_classifier.pt"))
    save_path.parent.mkdir(parents=True, exist_ok=True)

    data_dir = PROJECT_ROOT / "data" / "spectrograms"
    per_class = _collect_samples(data_dir, source=source, session=session, only=only)
    total_raw = sum(len(v) for v in per_class.values())
    if source or session or only:
        print(f"Filter: source={source or 'any'}, session={session or 'any'}, "
              f"keys={''.join(sorted(only)) if only else 'any'}")

    train_samples, val_samples, kept = _stratified_split(per_class)
    dropped = [IDX_TO_CLASS[i] for i, f in per_class.items() if len(f) < MIN_SAMPLES_PER_CLASS]

    if not train_samples:
        print(f"Not enough data. Need at least {MIN_SAMPLES_PER_CLASS} samples in some class.")
        print("Record more with: python src/data_collector.py")
        return

    kept_chars = [IDX_TO_CLASS[i] for i in kept]
    print(f"Raw samples: {total_raw} across {len(per_class)} classes.")
    print(f"Training on {len(kept)} classes with >= {MIN_SAMPLES_PER_CLASS} samples: {kept_chars}")
    if dropped:
        print(f"Skipped {len(dropped)} classes with too few samples: {dropped}")
    print(f"Train: {len(train_samples)} | Val: {len(val_samples)}")

    # Class weights (inverse frequency), 0 for classes we are not training
    counts = np.zeros(NUM_CLASSES, dtype=np.float32)
    for _, idx in train_samples:
        counts[idx] += 1
    weights = np.zeros(NUM_CLASSES, dtype=np.float32)
    nonzero = counts > 0
    weights[nonzero] = counts[nonzero].sum() / (counts[nonzero] * nonzero.sum())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight_tensor = torch.tensor(weights, dtype=torch.float32, device=device)

    train_loader = DataLoader(KeystrokeDataset(train_samples, augment=True), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(KeystrokeDataset(val_samples, augment=False), batch_size=batch_size, shuffle=False)

    model = KeystrokeCNN(NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=0.06)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)

    best_val_acc = 0.0
    best_epoch = 0
    patience = 15
    since_best = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * inputs.size(0)
            correct += (outputs.argmax(dim=-1) == labels).sum().item()
            total += labels.size(0)
        train_acc = correct / max(1, total)
        scheduler.step()

        model.eval()
        v_correct, v_total = 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                preds = model(inputs).argmax(dim=-1)
                v_correct += (preds == labels).sum().item()
                v_total += labels.size(0)
        val_acc = v_correct / max(1, v_total)

        print(f"Epoch {epoch:02d}/{epochs} | Loss {total_loss/max(1,total):.3f} | Train {train_acc*100:4.1f}% | Val {val_acc*100:4.1f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            since_best = 0
            torch.save({"state_dict": model.state_dict(), "classes": kept_chars,
                        "num_classes": NUM_CLASSES, "source": source, "session": session}, str(save_path))
        else:
            since_best += 1
            if since_best >= patience:
                print(f"Early stop: no improvement for {patience} epochs.")
                break

    print(f"\nBest Val Acc: {best_val_acc*100:.1f}% (epoch {best_epoch}). Saved to {save_path}")
    _per_class_report(save_path, val_samples, device)


def load_checkpoint(path: Path, model: nn.Module, device) -> list:
    """Loads weights saved in either format. Returns the trained class list, or None.

    Old format: a raw state_dict. New format: {"state_dict", "classes", ...}.
    """
    obj = torch.load(str(path), map_location=device)
    if isinstance(obj, dict) and "state_dict" in obj:
        model.load_state_dict(obj["state_dict"])
        return obj.get("classes")
    model.load_state_dict(obj)
    return None


def _per_class_report(model_path: Path, val_samples, device):
    """Prints accuracy per key on the validation set."""
    if not val_samples:
        return
    model = KeystrokeCNN(NUM_CLASSES).to(device)
    load_checkpoint(model_path, model, device)
    model.eval()

    per = {}
    with torch.no_grad():
        for f, idx in val_samples:
            spec = np.load(f).astype(np.float32)
            t = torch.tensor(spec).unsqueeze(0).unsqueeze(0).to(device)
            pred = int(model(t).argmax(dim=-1).item())
            d = per.setdefault(idx, [0, 0])
            d[1] += 1
            if pred == idx:
                d[0] += 1

    print("\nPer-key validation accuracy:")
    for idx in sorted(per, key=lambda i: -per[i][1]):
        hit, tot = per[idx]
        print(f"  {IDX_TO_CLASS[idx]:>8} : {hit}/{tot} ({100*hit/max(1,tot):.0f}%)")


class KeystrokePredictor:
    """Wrapper for inference on single or batch spectrograms."""

    def __init__(self, model_path: str = None, device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = KeystrokeCNN(NUM_CLASSES).to(self.device)
        default_path = PROJECT_ROOT / "models" / "best_classifier.pt"
        target_path = Path(model_path) if model_path else default_path
        self.classes = None       # the keys the model was trained on (None = all 68)
        self._mask = None
        if target_path.exists():
            self.classes = load_checkpoint(target_path, self.model, self.device)
            if self.classes:
                self._mask = np.zeros(NUM_CLASSES, dtype=bool)
                for c in self.classes:
                    if c in CLASS_TO_IDX:
                        self._mask[CLASS_TO_IDX[c]] = True
            kept = f" ({len(self.classes)} keys: {''.join(self.classes)})" if self.classes else ""
            print(f"Loaded weights from {target_path}{kept}")
        self.model.eval()

    def predict_probs(self, mel_spectrogram: np.ndarray) -> np.ndarray:
        if mel_spectrogram.ndim == 2:
            tensor = torch.tensor(mel_spectrogram, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        else:
            tensor = torch.tensor(mel_spectrogram, dtype=torch.float32).unsqueeze(0)
        tensor = tensor.to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=-1).cpu().numpy()[0]
        if self._mask is not None:  # only predict among the keys the model was trained on
            probs = probs * self._mask
            total = probs.sum()
            probs = probs / total if total > 1e-9 else probs
        return probs

    def predict_char(self, mel_spectrogram: np.ndarray) -> Tuple[str, float]:
        probs = self.predict_probs(mel_spectrogram)
        idx = int(np.argmax(probs))
        return CLASSES[idx], float(probs[idx])


def predict_recording(
    audio: np.ndarray,
    sr: int,
    predictor: "KeystrokePredictor",
    decoder=None,
    min_peak: float = 0.004,
    min_gap_s: float = 0.10,
    min_conf: float = 0.12,
    use_tta: bool = True,
) -> dict:
    """Processes one complete submitted recording instead of small time-series chunks.

    Benefits over real-time chunk streaming:
      - Computes stable background noise floor and global normalization over full clip
      - Avoids boundary click slicing and settle-edge delays
      - Applies 3-shift Test-Time Augmentation (TTA) per click
      - Repairs whole words together via LanguageDecoder.decode_phrase
    """
    import librosa
    try:
        from src.signal_processing import (
            SAMPLE_RATE,
            compute_melspectrogram,
            denoise_spectral_gate,
            detect_onsets,
            extract_click_slice,
            is_valid_keystroke_click,
            refine_onset_center,
        )
        from src.language_decoder import LanguageDecoder
    except ModuleNotFoundError:
        from signal_processing import (
            SAMPLE_RATE,
            compute_melspectrogram,
            denoise_spectral_gate,
            detect_onsets,
            extract_click_slice,
            is_valid_keystroke_click,
            refine_onset_center,
        )
        from language_decoder import LanguageDecoder

    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE and audio.size > 0:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
        sr = SAMPLE_RATE

    duration_sec = round(float(audio.size) / float(sr), 2) if audio.size else 0.0
    chunk_peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
    if audio.size < int(0.08 * sr) or chunk_peak < min_peak:
        return {
            "raw_text": "",
            "decoded_text": "",
            "events": [],
            "detected_clicks": 0,
            "duration_sec": duration_sec,
        }

    cleaned = denoise_spectral_gate(audio, sr=sr)
    norm = cleaned / (float(np.max(np.abs(cleaned))) + 1e-9)
    onsets = detect_onsets(norm, sr=sr, min_delta=0.055)
    if not onsets:
        onsets = [int(np.argmax(np.abs(cleaned)))]

    min_gap_samples = int(min_gap_s * sr)
    last_peak = -min_gap_samples - 1
    events = []
    probs_list = []

    for o in onsets:
        o_peak = refine_onset_center(cleaned, o, sr=sr)
        if o_peak - last_peak < min_gap_samples:
            continue

        sl = extract_click_slice(cleaned, o_peak, sr=sr)
        if not is_valid_keystroke_click(sl, sr=sr, min_peak=min_peak):
            continue

        spec = compute_melspectrogram(sl, sr=sr)
        if use_tta:
            p0 = predictor.predict_probs(spec)
            p_left = predictor.predict_probs(np.roll(spec, -1, axis=1))
            p_right = predictor.predict_probs(np.roll(spec, 1, axis=1))
            probs = 0.60 * p0 + 0.20 * p_left + 0.20 * p_right
        else:
            probs = predictor.predict_probs(spec)

        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        if conf < min_conf:
            continue

        last_peak = o_peak
        char = CLASSES[idx]
        events.append({"char": char, "conf": round(conf, 3)})
        probs_list.append(probs)

    raw_text = "".join(" " if e["char"] == "space" else e["char"] for e in events)
    dec = decoder or LanguageDecoder()
    known = set(predictor.classes) if predictor.classes else None
    decoded_text = dec.decode_phrase(probs_list, CLASSES, known_keys=known) if probs_list else ""

    return {
        "raw_text": raw_text,
        "decoded_text": decoded_text,
        "events": events,
        "detected_clicks": len(events),
        "duration_sec": duration_sec,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Train the CNN model")
    parser.add_argument("--epochs", type=int, default=60, help="Max training epochs")
    parser.add_argument("--source", default=None, help="Train only on this source's samples (e.g. laptop)")
    parser.add_argument("--session", default=None, help="Train only on this session's samples (e.g. s20261126-131332)")
    parser.add_argument("--only", default=None, help="Train only on these keys (e.g. 'a s d f g h j k l space')")
    args = parser.parse_args()

    if args.train:
        only = parse_key_set(args.only) if args.only else None
        train_model(epochs=args.epochs, source=args.source, session=args.session, only=only)
    else:
        print(f"KeystrokePredictor ready. {NUM_CLASSES} classes.")
        print("Train with: python src/classifier.py --train")
