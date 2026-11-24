# Acoustic Keystroke Side-Channel: Attack & Defense

**ASCSS Hackathon Challenge: "The keyboard is leaking: decode typing from a phone microphone, then stop it"**

This repository contains the end-to-end implementation of an acoustic eavesdropping attack on keyboard emissions and its corresponding software acoustic defense.

---

## 📁 Repository Structure & Ownership

```
keyboard-sidechannel/
├── data/
│   ├── raw/                 # Continuous WAV recordings + keypress logs (Member 1)
│   └── spectrograms/        # 64x32 Mel-spectrogram tensors per class (Member 1)
├── models/                  # Trained PyTorch model checkpoints (Member 2)
├── src/
│   ├── signal_processing.py # Onset detection & Mel-spectrogram extraction (Member 1)
│   ├── data_collector.py    # Automated keystroke audio recorder (Member 1)
│   ├── classifier.py        # Keystroke CNN classifier (Member 2)
│   ├── language_decoder.py  # Dictionary & beam search decoder (Member 2)
│   ├── acoustic_shield.py   # Acoustic masking & jamming defense (Member 3)
│   ├── app.py               # Streamlit live demo & benchmark UI (Member 3)
│   └── generate_mock_data.py# Test data generator for rapid offline development
├── requirements.txt         # Core dependencies
└── README.md                # Quickstart and team guides
```

---

## 🚀 Quickstart for Team Members

### 1. Activate the Virtual Environment
On Windows (PowerShell):
```powershell
.\venv\Scripts\Activate.ps1
```

### 2. Install Requirements
```powershell
pip install -r requirements.txt
```

### 3. Generate Mock Data (to develop models offline before real audio recording)
```powershell
python src/generate_mock_data.py
```

### 4. Run the Streamlit Demonstration App
```powershell
streamlit run src/app.py
```

---

## 👥 Team Workstreams & Contracts

### Member 1: Audio Signal & Data
* **Files:** `src/data_collector.py`, `src/signal_processing.py`
* **Output Contract:**
  * Function `detect_onsets(audio: np.ndarray) -> list[int]`
  * Function `compute_melspectrogram(audio_slice: np.ndarray) -> np.ndarray` returning shape `(64, 32)` normalized `[0.0, 1.0]`.

### Member 2: Model & Language Decoder
* **Files:** `src/classifier.py`, `src/language_decoder.py`
* **Output Contract:**
  * Class `KeystrokePredictor`: method `predict_char(mel_spec) -> (char, conf)` and `predict_probs(mel_spec) -> ndarray`
  * Class `LanguageDecoder`: method `decode_word(probs_list, classes) -> str`

### Member 3: Acoustic Defense & Demo Dashboard
* **Files:** `src/acoustic_shield.py`, `src/app.py`
* **Output Contract:**
  * Class `AcousticShield`: methods `start(mode, volume)` and `stop()`
  * Streamlit app demonstrating real-time attack detection and defense degradation.
