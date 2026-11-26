"""3-channel (multi-view) keystroke classifier.

Trains on the (3, 64, 32) samples from data/spectrograms_mv/ produced by
extract_multiview.py. Channel 0 = left, 1 = front, 2 = right.

Run:
    python src/classifier_mv.py --train

Saves models/best_classifier_mv.pt. Same training recipe as the single-view
classifier (stratified split, class weights, gentle augmentation, early stop),
only the input has 3 channels instead of 1.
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
IN_CHANNELS = 3
MIN_SAMPLES_PER_CLASS = 6


class KeystrokeCNN_MV(nn.Module):
    """Same CNN as the single-view one, but the first layer takes 3 channels."""

    def __init__(self, num_classes: int = NUM_CLASSES, in_channels: int = IN_CHANNELS):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(128 * 8 * 4, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)


def _augment(sample: np.ndarray) -> np.ndarray:
    """Gentle augmentation on a (3,64,32) sample. Same time shift on all
    channels so the left/front/right alignment is preserved."""
    sample = sample.copy()
    sample = sample + np.random.normal(0, 0.01, sample.shape).astype(np.float32)
    if np.random.rand() < 0.5:
        shift = np.random.randint(-1, 2)
        if shift != 0:
            sample = np.roll(sample, shift, axis=2)   # axis 2 = time
    return np.clip(sample, 0.0, 1.0).astype(np.float32)


class MVDataset(Dataset):
    def __init__(self, samples: List[Tuple[Path, int]], augment: bool = False):
        self.samples = samples
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        arr = np.load(path).astype(np.float32)   # (3, 64, 32)
        if self.augment:
            arr = _augment(arr)
        return torch.tensor(arr), torch.tensor(label, dtype=torch.long)


def _collect(data_dir: Path):
    per_class = {}
    for char in CLASSES:
        folder = data_dir / get_safe_class_name(char)
        if folder.exists():
            files = sorted(folder.glob("*.npy"))
            if files:
                per_class[CLASS_TO_IDX[char]] = files
    return per_class


def _split(per_class, val_frac=0.2, seed=42):
    rng = np.random.default_rng(seed)
    train, val, kept = [], [], []
    for idx, files in per_class.items():
        if len(files) < MIN_SAMPLES_PER_CLASS:
            continue
        kept.append(idx)
        files = list(files)
        rng.shuffle(files)
        n_val = max(1, int(round(len(files) * val_frac)))
        n_val = min(n_val, len(files) - 1)
        val += [(f, idx) for f in files[:n_val]]
        train += [(f, idx) for f in files[n_val:]]
    return train, val, kept


def train_model(epochs: int = 60, batch_size: int = 16, lr: float = 2e-5, save_path: str = None,
                train_dir: str = None, val_dir: str = None):
    save_path = Path(save_path or (PROJECT_ROOT / "models" / "best_classifier_mv.pt"))
    save_path.parent.mkdir(parents=True, exist_ok=True)

    train_dir = Path(train_dir or (PROJECT_ROOT / "data" / "spectrograms_mv"))
    per_train = _collect(train_dir)
    if not per_train:
        print(f"No data in {train_dir}. Run extract_multiview.py first.")
        return

    if val_dir:
        # CROSS-SESSION: train on all of train_dir, validate on a separate session
        per_val = _collect(Path(val_dir))
        kept = [i for i in per_train if len(per_train[i]) >= MIN_SAMPLES_PER_CLASS and i in per_val]
        train_s = [(f, i) for i in kept for f in per_train[i]]
        val_s = [(f, i) for i in kept for f in per_val[i]]
        print("CROSS-SESSION validation (honest): train and val are different recordings.")
    else:
        train_s, val_s, kept = _split(per_train)

    if not train_s or not val_s:
        print(f"Not enough data (need >= {MIN_SAMPLES_PER_CLASS} per key, and val keys present).")
        return

    print(f"Training on {len(kept)} keys: {[IDX_TO_CLASS[i] for i in kept]}")
    print(f"Train: {len(train_s)} | Val: {len(val_s)} | input channels: {IN_CHANNELS}")

    counts = np.zeros(NUM_CLASSES, dtype=np.float32)
    for _, idx in train_s:
        counts[idx] += 1
    weights = np.zeros(NUM_CLASSES, dtype=np.float32)
    nz = counts > 0
    inv = 1.0 / np.sqrt(counts[nz])
    weights[nz] = inv / inv.mean()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wt = torch.tensor(weights, dtype=torch.float32, device=device)

    train_loader = DataLoader(MVDataset(train_s, augment=True), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(MVDataset(val_s, augment=False), batch_size=batch_size, shuffle=False)

    model = KeystrokeCNN_MV(NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss(weight=wt)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    best, best_ep, since = 0.0, 0, 0
    patience = 15
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * x.size(0)
            correct += (out.argmax(-1) == y).sum().item()
            total += y.size(0)
        tr = correct / max(1, total)

        model.eval()
        vc, vt = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                vc += (model(x).argmax(-1) == y).sum().item()
                vt += y.size(0)
        va = vc / max(1, vt)
        print(f"Epoch {epoch:02d}/{epochs} | Loss {loss_sum/max(1,total):.3f} | Train {tr*100:4.1f}% | Val {va*100:4.1f}%")

        if va > best:
            best, best_ep, since = va, epoch, 0
            torch.save(model.state_dict(), str(save_path))
        else:
            since += 1
            if since >= patience:
                print(f"Early stop (no improvement {patience} epochs).")
                break

    print(f"\nBest Val Acc: {best*100:.1f}% (epoch {best_ep}). Saved to {save_path}")
    _per_class_report(save_path, val_s, device)


def _per_class_report(model_path, val_s, device):
    if not val_s:
        return
    model = KeystrokeCNN_MV(NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(str(model_path), map_location=device))
    model.eval()
    per = {}
    with torch.no_grad():
        for f, idx in val_s:
            arr = np.load(f).astype(np.float32)
            t = torch.tensor(arr).unsqueeze(0).to(device)
            pred = int(model(t).argmax(-1).item())
            d = per.setdefault(idx, [0, 0])
            d[1] += 1
            if pred == idx:
                d[0] += 1
    print("\nPer-key validation accuracy:")
    for idx in sorted(per, key=lambda i: -per[i][1]):
        hit, tot = per[idx]
        print(f"  {IDX_TO_CLASS[idx]:>8} : {hit}/{tot} ({100*hit/max(1,tot):.0f}%)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--traindir", default=None, help="Training spectrogram root")
    ap.add_argument("--valdir", default=None,
                    help="Separate validation session root (e.g. data/spectrograms_mv_valid) for honest cross-session accuracy")
    args = ap.parse_args()
    if args.train:
        train_model(epochs=args.epochs, train_dir=args.traindir, val_dir=args.valdir)
    else:
        print(f"3-channel classifier. Train with: python src/classifier_mv.py --train")
