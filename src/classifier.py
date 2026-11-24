"""Keystroke Mel-spectrogram Classifier (PyTorch).
OWNER: Member 2

Improved trainer for small, imbalanced datasets:
  - drops classes with too few samples
  - stratified train/val split (every kept class appears in both)
  - class-weighted loss (rare keys are not ignored)
  - light spectrogram augmentation (SpecAugment-style) to multiply data
  - early stopping on best validation accuracy
  - per-class validation report
Keeps KeystrokeCNN and KeystrokePredictor compatible with mobile_server.py.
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


def _augment(spec: np.ndarray) -> np.ndarray:
    """Light SpecAugment-style augmentation for one 64x32 spectrogram (train only)."""
    spec = spec.copy()

    # Small additive noise
    spec = spec + np.random.normal(0, 0.02, spec.shape).astype(np.float32)

    # Random time shift (roll a few frames)
    shift = np.random.randint(-2, 3)
    if shift != 0:
        spec = np.roll(spec, shift, axis=1)

    # Frequency mask: zero out a small band
    if np.random.rand() < 0.5:
        f = np.random.randint(0, 8)
        f0 = np.random.randint(0, max(1, spec.shape[0] - f))
        spec[f0:f0 + f, :] = 0.0

    # Time mask: zero out a few frames
    if np.random.rand() < 0.5:
        t = np.random.randint(0, 4)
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


def _collect_samples(data_dir: Path):
    """Returns {class_idx: [filepaths]} for classes with any samples."""
    per_class = {}
    for char in CLASSES:
        folder = data_dir / get_safe_class_name(char)
        if folder.exists():
            files = sorted(folder.glob("*.npy"))
            if files:
                per_class[CLASS_TO_IDX[char]] = files
    return per_class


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


def train_model(epochs: int = 60, batch_size: int = 16, lr: float = 1e-3, save_path: str = None):
    """Trains the KeystrokeCNN with stratified split, class weights, and augmentation."""
    save_path = Path(save_path or (PROJECT_ROOT / "models" / "best_classifier.pt"))
    save_path.parent.mkdir(parents=True, exist_ok=True)

    data_dir = PROJECT_ROOT / "data" / "spectrograms"
    per_class = _collect_samples(data_dir)
    total_raw = sum(len(v) for v in per_class.values())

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
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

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
            torch.save(model.state_dict(), str(save_path))
        else:
            since_best += 1
            if since_best >= patience:
                print(f"Early stop: no improvement for {patience} epochs.")
                break

    print(f"\nBest Val Acc: {best_val_acc*100:.1f}% (epoch {best_epoch}). Saved to {save_path}")
    _per_class_report(save_path, val_samples, device)


def _per_class_report(model_path: Path, val_samples, device):
    """Prints accuracy per key on the validation set."""
    if not val_samples:
        return
    model = KeystrokeCNN(NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(str(model_path), map_location=device))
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
        if target_path.exists():
            self.model.load_state_dict(torch.load(str(target_path), map_location=self.device))
            print(f"Loaded weights from {target_path}")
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
        return probs

    def predict_char(self, mel_spectrogram: np.ndarray) -> Tuple[str, float]:
        probs = self.predict_probs(mel_spectrogram)
        idx = int(np.argmax(probs))
        return CLASSES[idx], float(probs[idx])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Train the CNN model")
    parser.add_argument("--epochs", type=int, default=60, help="Max training epochs")
    args = parser.parse_args()

    if args.train:
        train_model(epochs=args.epochs)
    else:
        print(f"KeystrokePredictor ready. {NUM_CLASSES} classes.")
        print("Train with: python src/classifier.py --train")
