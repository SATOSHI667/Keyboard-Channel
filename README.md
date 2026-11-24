# Acoustic Keystroke Side-Channel: Attack & Defense

Implementation of an acoustic side-channel attack on keyboard emissions and a software-based acoustic masking defense.

---

## 📁 Repository Structure

```
keyboard-sidechannel/
├── data/
│   ├── raw/                 # Continuous audio recordings and keystroke timestamp logs
│   └── spectrograms/        # 64x32 Mel-spectrogram tensors per character class (68 classes)
├── models/                  # Trained PyTorch model checkpoints (best_classifier.pt)
├── src/
│   ├── signal_processing.py # Onset detection, ADSR click validation, and Mel-spectrograms
│   ├── data_collector.py    # Automated keystroke audio recording tool
│   ├── classifier.py        # Keystroke CNN classifier model (PyTorch 2D-CNN)
│   ├── language_decoder.py  # Dictionary and beam search word decoder
│   ├── acoustic_shield.py   # Acoustic masking and keystroke jamming defense
│   ├── mobile_server.py     # Real-time mobile audio streaming server & web app
│   ├── app.py               # Streamlit live demonstration and benchmark dashboard
│   └── generate_mock_data.py# Test dataset generator for offline development
├── requirements.txt         # Project dependencies
├── ARCHITECTURE.md          # Technical specifications, model architectures, and algorithms
└── README.md                # Project documentation
```

---

## 📖 Architecture & Model Details
For full mathematical formulations, acoustic noise rejection filters, and paper references, see **[ARCHITECTURE.md](ARCHITECTURE.md)**.

---

## 🚀 Setup & Usage

### 1. Activate the Virtual Environment
On Windows (PowerShell):
```powershell
.\venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Record Keystroke Audio
Collect real keyboard sounds from your laptop microphone:
```powershell
python src/data_collector.py
```

### 4. Train the Neural Network
Train the PyTorch 2D-CNN model on the extracted spectrograms:
```powershell
python src/classifier.py --train
```

### 5. Run the Mobile Eavesdropper Web App
Start the live listening server for smartphones and browsers:
```powershell
python src/mobile_server.py
```
Open `http://localhost:8000` or scan your laptop's local IP on your phone!
