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
│   ├── web_decoder.py       # Standalone browser web app & batch acoustic decoder
│   ├── laptop_recorder.py   # Records laptop microphone directly; dataset sessions, single-key takes, batch decode
│   ├── extract_clicks.py    # Extracts labeled click spectrograms from single-key WAV/M4A files
│   ├── keystroke_dataset.py # Aligns laptop key presses to recorded audio and exports spectrograms
│   ├── predict_session.py   # Runs the trained model on a recorded session and scores it (real-life test)
│   ├── type_test.py         # Type a phrase; the model guesses it from the sound (typed vs heard)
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

### 5. Run the Standalone Web Decoder App
Start the browser batch-decoding server:
```powershell
python src/web_decoder.py
```
Open `http://localhost:8000` in your browser.

### 6. Record Dataset Sessions & Single Keys (laptop mic -> spectrograms)
`src/laptop_recorder.py` records raw mono mic audio directly from your laptop microphone via `sounddevice`. After each take or dataset session, it saves the WAV file and creates `64x32` spectrograms for `classifier.py`:

- `data/keys-dual/laptop/<key>.wav` (a second take of `a` becomes `a-2.wav`)
- `data/sessions/<session>/laptop.wav` + `laptop.chunks.csv` + `input.jsonl`
- `data/spectrograms/<key>/laptop-<session>__000.npy`, ...

**You need**
- A laptop with Windows, macOS or Linux, and a built-in or USB microphone.
- Python 3.10 to 3.14 (64-bit). PyTorch has no package for Python 3.15 yet.

#### A. Set up the laptop (once)
```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```
(macOS/Linux: `python3.12 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt`)

#### B. Start the recorder server
Windows (PowerShell):
```powershell
.venv\Scripts\python.exe src\laptop_recorder.py
```
macOS / Linux:
```bash
.venv/bin/python src/laptop_recorder.py
```
Open `http://localhost:8000` (or `http://localhost:8000/control`) in your browser. The **Microphone** box shows your active laptop input device, live dBFS meter, and device selector.

#### C. Build the dataset by natural typing (recommended)
Full guide: **[docs/DATASET.md](docs/DATASET.md)**.
1. In the control panel, open **Create dataset**, enter the typist name (and optional key filter for mini tests), and click **Start dataset session**.
2. Type the prompt text at normal speed. Typing mistakes are fine (fix with Backspace or keep typing; labels use the physical key pressed).
3. Click **Stop session**. `keystroke_dataset.py` aligns key presses to `laptop.wav` and generates the `64x32` Mel-spectrograms automatically. Aim for `>85%` found presses.
4. Check totals anytime: `python src/keystroke_dataset.py --summary`.

#### D. Single-key take (quick per-key capture)
1. In **Record a single key**, click a key (e.g. `a`) and click **Start**.
2. Tap `a` steadily ~40 times during the 20 s take.
3. Read **Last take** (`N spectrograms from M detected sounds`) or click **Delete take** if needed.

#### E. Batch Decode Demo (`Record & decode audio`)
Once `models/best_classifier.pt` exists (`python src/classifier.py --train --source laptop`):
1. Click **Record audio** in **Record & decode audio**.
2. Type using trained keys, then click **Stop & submit audio**.
3. The panel shows **Actually Typed**, **Decoded Text**, and **Raw Model Keys** with character similarity scores.

**Tips**
- Recording starts `0.5 s` after Start and a manual Stop trims `0.3 s` to exclude button clicks.
- Do not run `extract_clicks.py` on `data/keys-dual/` (the recorder already exported those spectrograms).
- To record a tagged variant, use `<key>-<tag>`, e.g. `e-shield` -> `e-shield.wav` labeled as `e`.
