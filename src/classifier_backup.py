"""Keystroke Mel-spectrogram Classifier (PyTorch).
OWNER: Member 2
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
        self.dropout = nn.Dropout(0.3)
        # Input: 64x32 -> Pool 3 times: 8x4 -> 128 * 8 * 4 = 4096
        self.fc1 = nn.Linear(128 * 8 * 4, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, 1, 64, 32)
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


class KeystrokeDataset(Dataset):
    """Loads extracted .npy Mel-spectrogram files from data/spectrograms/."""

    def __init__(self, data_dir: str = None):
        self.data_dir = Path(data_dir or (PROJECT_ROOT / "data" / "spectrograms"))
        self.samples = []  # (filepath, label_idx)

        for char in CLASSES:
            safe_name = get_safe_class_name(char)
            char_folder = self.data_dir / safe_name
            if char_folder.exists():
                for f in char_folder.glob("*.npy"):
                    self.samples.append((f, CLASS_TO_IDX[char]))

        print(f"Loaded {len(self.samples)} samples across {len(CLASSES)} classes from {self.data_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        file_path, label = self.samples[idx]
        spec = np.load(file_path).astype(np.float32)
        # Add channel dimension: (1, 64, 32)
        tensor = torch.tensor(spec).unsqueeze(0)
        return tensor, torch.tensor(label, dtype=torch.long)


def train_model(epochs: int = 25, batch_size: int = 16, lr: float = 1e-3, save_path: str = None):
    """Trains the KeystrokeCNN on data/spectrograms/ and saves weights."""
    save_path = Path(save_path or (PROJECT_ROOT / "models" / "best_classifier.pt"))
    save_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = KeystrokeDataset()
    if len(dataset) == 0:
        print("No samples found! Record data with data_collector.py first.")
        return

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device} | Total: {len(dataset)} (Train: {train_size}, Val: {val_size})")

    model = KeystrokeCNN(NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * inputs.size(0)
            preds = outputs.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_acc = correct / max(1, total)

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                preds = outputs.argmax(dim=-1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct / max(1, val_total)
        print(f"Epoch {epoch:02d}/{epochs} | Train Loss: {total_loss/max(1,total):.4f} | Train Acc: {train_acc*100:.1f}% | Val Acc: {val_acc*100:.1f}%")

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), str(save_path))

    print(f"✅ Training Complete! Best Val Acc: {best_val_acc*100:.1f}%. Saved to {save_path}")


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
        """Returns probability distribution over CLASSES for one spectrogram."""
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
        """Returns the top predicted character and its confidence score."""
        probs = self.predict_probs(mel_spectrogram)
        idx = int(np.argmax(probs))
        return CLASSES[idx], float(probs[idx])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Train the CNN model")
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs")
    args = parser.parse_args()

    if args.train:
        train_model(epochs=args.epochs)
    else:
        print(f"KeystrokePredictor initialized with {NUM_CLASSES} classes: {CLASSES}")
        print("To train the model, run: python src/classifier.py --train")
