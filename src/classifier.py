"""Keystroke Mel-spectrogram Classifier (PyTorch).
OWNER: Member 2
"""

from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


CLASSES = [chr(c) for c in range(ord('a'), ord('z') + 1)] + ['space']
NUM_CLASSES = len(CLASSES)  # 27 classes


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


class KeystrokePredictor:
    """Wrapper for inference on single or batch spectrograms."""

    def __init__(self, model_path: str = None, device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = KeystrokeCNN(NUM_CLASSES).to(self.device)
        if model_path:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

    def predict_probs(self, mel_spectrogram: np.ndarray) -> np.ndarray:
        """Returns probability distribution over CLASSES for one spectrogram."""
        # mel_spectrogram: shape (64, 32) or (1, 64, 32)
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
