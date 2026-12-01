# Build the keystroke dataset (Laptop Microphone)

This is the guide to record training data directly with the laptop microphone and natural typing.
You type normal text on the laptop while `sounddevice` records uncompressed `44,100 Hz` mono audio. The aligner labels every key press with its physical key and extracts one `64 × 32` spectrogram per press.

- Recorder UI: **Create dataset** card in `src/laptop_recorder.py` (`http://localhost:8000/control`).
- Aligner: `src/keystroke_dataset.py`.
- Output samples: `data/spectrograms/<key>/laptop-<session>__<press>.npy`.

---

## Quick Mini Test (10 keys)

Validate record -> align -> train -> predict end-to-end in a few minutes:

1. Open `http://localhost:8000/control` after starting:
   ```powershell
   .\venv\Scripts\python.exe src\laptop_recorder.py
   ```
2. Verify the **Microphone** card shows `laptop` **Active** with a moving `dBFS` meter.
3. In **Create dataset**, fill **Only these keys** with `a s d f g h j k l r` (or add `space`) and set **Target each** to `40`.
4. Click **Start dataset session**, type until the keys turn green, then click **Stop session**. Note the session ID (e.g. `s20261201-223314`).
5. Record a short second session for unseen validation, then train and score:
   ```powershell
   python src/classifier.py --train --source laptop --session <first-session-id>
   python src/predict_session.py data/sessions/<second-session-id> --source laptop
   ```

---

## Batch Decode Demo (`Record & decode audio`)

1. Click **Record audio** in **Record & decode audio**.
2. Type words using the keys the model knows, then click **Stop & submit audio**.
3. The panel compares **Actually Typed** against **Decoded Text** and **Raw Model Keys**.

---

## Type & Score Offline (`type_test.py`)

```powershell
python src/type_test.py
```
Evaluates the newest session, showing **You typed**, **Model heard**, and **Decoder fixed**.

---

## How Much Data to Record

- Record **4 to 6 sessions** of `8–12 minutes` across slightly different times/positions so the model learns key acoustics instead of one session's room fingerprint.
- Target `150` presses for letters/space, `50` for digits `0-9`, and `40` for unshifted punctuation (`- = [ ] \ ; ' , . /`).
- Check dataset totals anytime:
  ```bash
  python src/keystroke_dataset.py --summary
  ```
- Re-align a session if needed:
  ```bash
  python src/keystroke_dataset.py data/sessions/<session>
  ```

---

## Train Full Model

```bash
python src/classifier.py --train --source laptop
```
Filter options:
- `--source laptop`: use only laptop microphone spectrograms
- `--session <id>`: use only one session
- `--only "a s d f g h j k l r space"`: train on a specific key subset

---

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Microphone shows **No audio** | Select the active input device in the **Microphone** dropdown and check Windows privacy mic permissions. |
| Found presses `< 85%` | Check typing window focus and tap cleanly near normal volume. |
| Fewer `pass the click filter` | Normal quality hint; all matched presses are still saved. Speak less while typing. |
