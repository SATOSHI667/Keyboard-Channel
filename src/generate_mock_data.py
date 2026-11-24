"""Generates synthetic Mel-spectrograms so Member 2 and Member 3 can develop immediately.
"""

from pathlib import Path
import numpy as np

CLASSES = [chr(c) for c in range(ord('a'), ord('z') + 1)] + ['space']
DATA_DIR = Path("data/spectrograms")

def generate_mock_spectrograms(samples_per_class: int = 15):
    """Generates synthetic 64x32 spectrograms for each character class."""
    for idx, c in enumerate(CLASSES):
        class_dir = DATA_DIR / c
        class_dir.mkdir(parents=True, exist_ok=True)
        for s in range(samples_per_class):
            # Base pattern with slight class variation
            spec = np.random.uniform(0.0, 0.2, (64, 32)).astype(np.float32)
            # Add a characteristic frequency band for this class
            center_bin = (idx * 2 + 5) % 60
            spec[center_bin:center_bin+4, 5:25] += np.random.uniform(0.5, 0.9)
            np.clip(spec, 0.0, 1.0, out=spec)
            np.save(class_dir / f"sample_{s:03d}.npy", spec)
            
    print(f"Generated {len(CLASSES) * samples_per_class} mock spectrograms across {len(CLASSES)} classes in {DATA_DIR}")

if __name__ == "__main__":
    generate_mock_spectrograms()
