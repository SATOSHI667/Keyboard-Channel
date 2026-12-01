# Project: Acoustic Keystroke Side-Channel (Attack & Defense)

ASCS course hackathon, Team Portocale (5 members). Challenge: "The keyboard is
leaking. Decode typing from acoustic emissions, then stop it."

Read ARCHITECTURE.md for the full technical spec before changing anything.

## What it does

Two halves:
1. Attack: a laptop mic records keyboard clicks, the system detects each click,
   turns it into a 64x32 Mel-spectrogram, a 2D CNN classifies which key it was,
   and a language decoder stitches characters into words.
2. Defense (acoustic shield): plays masking sound so the attack stops working.

## Pipeline

raw audio (44.1 kHz)
  -> onset detection + ADSR click validation (reject speech / desk noise)
  -> 64x32 log-Mel spectrogram
  -> KeystrokeCNN (2D CNN, 68 classes: a-z, 0-9, symbols, space)
  -> beam-search language decoder
  -> reconstructed text

## Files and ownership

- src/signal_processing.py  (Member 1) onset detection, click validation, Mel-spectrogram, session->dataset. DONE.
- src/data_collector.py     (Member 1) sounddevice + pynput recorder. DONE.
- src/classifier.py         (Member 2) KeystrokeCNN + training loop + predictor. DONE, untrained.
- src/language_decoder.py   (Member 2) only greedy decode so far. Beam search TODO.
- src/acoustic_shield.py    (Member 3) plays shaped noise + fake click bursts via sounddevice.OutputStream (modes pink/clicks/mixed). Works; effect on the attack not measured yet.
- src/app.py                (Member 3) Streamlit dashboard. Accuracy numbers are hardcoded, not real.
- src/web_decoder.py        web app (Starlette) that records full clips and decodes them with CNN + language decoder.
- src/laptop_recorder.py    raw audio directly from the laptop microphone via sounddevice. Modes: dataset sessions (natural typing, every laptop key press labeled and aligned -> data/sessions/ + data/spectrograms/<key>/laptop-<session>__NNN.npy), single-key takes (-> data/keys-dual/laptop/<key>.wav), and full-clip batch decode with Actual Typed comparison. Dataset plan in docs/DATASET.md.
- src/keystroke_dataset.py  aligns laptop key presses to recorded audio (clock fit + click search), labels by physical key, writes spectrograms + reports.
- src/extract_clicks.py     slices single-key WAV/M4A files into spectrograms.
- src/generate_mock_data.py synthetic spectrograms for offline dev. DONE.

## Stack

librosa, soundfile, numpy (audio) | PyTorch (CNN) | Starlette + Uvicorn (web
server) | sounddevice (laptop mic & defense playback) | Streamlit + HTML5 Canvas (UI).

## Current state

Code runs cleanly on laptop microphone input and saves models/best_classifier.pt after training.

## How to run

1. pip install -r requirements.txt
2. python src/laptop_recorder.py          # record dataset sessions & decode on laptop mic
3. python src/classifier.py --train       # train the CNN, saves models/best_classifier.pt
4. python src/web_decoder.py              # standalone browser batch decoder at http://localhost:8000

## Priorities (most useful work left)

1. DONE: acoustic_shield.py plays pink noise / click jamming through
   sounddevice.OutputStream.
2. Wire the shield toggle in app.py and web_decoder.py cleanly with real benchmarks.
3. Replace hardcoded benchmark numbers in app.py with real measured values
   (shield off vs shield on).
4. Expand language_decoder.py vocabulary & multi-key beam search.

## Constraints

- Keep the 68-class set and the (1, 64, 32) spectrogram shape. Signal processing,
  classifier, and web decoder all depend on them. Do not change them without
  updating all three.
- Windows + PowerShell environment.
