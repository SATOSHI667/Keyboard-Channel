# Acoustic Keystroke Side-Channel: Attack & Defense

Implementation of an acoustic side-channel attack on keyboard emissions and a software-based acoustic masking defense.

---

## 📁 Repository Structure

```
keyboard-sidechannel/
├── data/
│   ├── raw/                 # Continuous audio recordings and keystroke timestamp logs
│   └── spectrograms/        # 64x32 Mel-spectrogram tensors per character class
├── models/                  # Trained PyTorch model checkpoints
├── src/
│   ├── signal_processing.py # Onset detection and Mel-spectrogram extraction
│   ├── data_collector.py    # Automated keystroke audio recording tool
│   ├── classifier.py        # Keystroke CNN classifier model
│   ├── language_decoder.py  # Dictionary and beam search word decoder
│   ├── acoustic_shield.py   # Acoustic masking and keystroke jamming defense
│   ├── app.py               # Streamlit live demonstration and benchmark dashboard
│   └── generate_mock_data.py# Test dataset generator for offline development
├── requirements.txt         # Project dependencies
└── README.md                # Project documentation
```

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

### 3. Generate Test Data
Populate `data/spectrograms` with synthetic samples for testing:
```powershell
python src/generate_mock_data.py
```

### 4. Run the Demonstration Dashboard
Launch the interactive Streamlit dashboard:
```powershell
streamlit run src/app.py
```
