# Project: Acoustic Keystroke Side-Channel (Attack & Defense)

ASCS course hackathon, Team Portocale (5 members). Challenge: "The keyboard is
leaking. Decode typing from a phone microphone, then stop it."

Read ARCHITECTURE.md for the full technical spec before changing anything.

## What it does

Two halves:
1. Attack: a phone mic records keyboard clicks, the system detects each click,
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
- src/mobile_server.py      phone web app (Starlette) that records and decodes live. DONE.
- src/phone_recorder.py     raw audio from several phones over Wi-Fi (HTTPS page + WebSocket, own local CA in certs/). Two modes: dataset sessions (natural typing, every laptop key press labeled and found in each phone's audio -> data/sessions/ + data/spectrograms/<key>/<phone>-<session>__NNN.npy) and single-key takes (-> data/keys-dual/<phone>/<key>.wav). Steps in README section 6, dataset plan in docs/DATASET.md.
- src/keystroke_dataset.py  aligns laptop key presses to each phone's audio (clock fit + click search), labels by physical key, writes spectrograms + reports; load_multiview() for a multi-phone model.
- src/generate_mock_data.py synthetic spectrograms for offline dev. DONE.

## Stack

librosa, soundfile, numpy (audio) | PyTorch (CNN) | Starlette + Uvicorn (mobile
server) | sounddevice (defense playback) | Streamlit + HTML5 Canvas (UI).

## Current state

Code runs but NO trained model exists yet (models/best_classifier.pt is missing).
Nothing predicts for real until someone records keystrokes and trains.

## How to run

1. pip install -r requirements.txt
2. python src/data_collector.py          # record real keystrokes, auto-builds spectrograms
3. python src/classifier.py --train       # train the CNN, saves models/best_classifier.pt
4. python src/mobile_server.py            # live phone decoder at http://<laptop-ip>:8000

## Priorities (most useful work left)

1. DONE: acoustic_shield.py plays pink noise / click jamming through
   sounddevice.OutputStream.
2. Wire the shield toggle in app.py and mobile_server.py to really start/stop sound.
3. Replace the hardcoded accuracy numbers in app.py with a real benchmark
   (shield off vs shield on).
4. Upgrade language_decoder.py from greedy to beam search over the vocabulary.

## Constraints

- Keep the 68-class set and the (1, 64, 32) spectrogram shape. Signal processing,
  classifier, and mobile server all depend on them. Do not change them without
  updating all three.
- Windows + PowerShell environment.
