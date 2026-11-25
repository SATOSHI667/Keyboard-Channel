# Keystroke Acoustic Side-Channel — Pipeline, Data, Results (Nekit)

Knowledge base of the attack data pipeline, the multi-microphone experiment,
the defense, and the results. Covers what was built, how to run it, and the
honest findings (including a validation caveat that matters for the report).

---

## 1. What this covers

- A working single-phone acoustic keystroke attack (record → spectrogram → CNN → decode).
- A 3-phone "multi-view" extension (left / front / right) and its results.
- The acoustic shield defense.
- All the data-collection lessons learned (which mics work and which do not).

---

## 2. Data collection (the key lessons)

The whole attack depends on capturing the faint keystroke click. We tested
several microphones and only one works well:

| Source | Keystroke peak | Verdict |
|---|---|---|
| Laptop built-in mic (via `data_collector.py`) | ~0.0002 | **Dead.** Records near-silence. Do not use. |
| Phone, native voice recorder (m4a) | ~0.29 | **Works.** This is the capture method. |
| Phone via WO Mic (streamed to PC) | ~0.002 | **Fails.** WO Mic applies voice noise-suppression that strips the clicks. |
| Logitech PRO X 2 headset mic | ~0.000 on typing | **Fails.** Noise-cancelling gaming mic, built to reject keyboard sound. |

**Conclusion:** record with the phone's **native recorder** (raw audio). Voice-chat
tools and gaming headsets remove exactly the sound we need.

**Recording rules that make it work:**
- One key per file, tap the key ~40 times.
- Quiet room, steady taps, small gap between presses.
- Keep the phone in the **same fixed position** for every key and for the demo.
- Change the mic or its position → retrain. One model per mic setup.

---

## 3. Spectrogram representation

Each keystroke = 70 ms of audio → a **64 × 32 log-Mel spectrogram**:
- X axis (32) = time (~2.9 ms per column)
- Y axis (64) = frequency (Mel bands, 300 Hz to 16 kHz)
- value (0–1) = loudness

Params (in `signal_processing.py`): SR 44100, n_fft 1024, hop 128, n_mels 64,
window 70 ms (10 ms pre-onset, 60 ms post). Pipeline: onset detection →
click-validation filter → slice → Mel-spectrogram → normalize 0–1.

---

## 4. Single-phone attack

**Flow:**
```
record per-key files (native recorder)  →  extract_phone.py  →  classifier.py --train
```

- `extract_phone.py` — slices each recording's clicks into labeled 64×32 spectrograms
  (filename = key; supports `key-suffix` names; m4a via bundled ffmpeg).
- `classifier.py` — KeystrokeCNN (3 conv blocks → FC), stratified split, class
  weights, gentle augmentation, early stopping, per-key report.

**Result:** ~**87% validation** accuracy on 9 keys.
Live fresh recording: ~41% clean, ~25% with background noise (attack degrades in noise).

**Test:** `python src/test_predict.py data/test.m4a` → decodes a recording.

---

## 5. Multi-view attack (3 phones: left / front / right)

Idea: three phones hear each keystroke from different angles. The differences
between angles add information, so the model can tell keys apart better.

**Flow:**
```
record key-position files (all 3 phones at once, one clap at start)
  →  sort_recordings.py   (files <key>-<position> → data/phones/left|front|right/)
  →  extract_multiview.py (aligns the 3, stacks into (3,64,32))
  →  classifier_mv.py --train
```

- Alignment: the three recordings start at different times, so they are aligned
  by cross-correlating their onset-strength envelopes. The **front** phone's
  clicks are the reference; each click is sliced from all three channels at the
  matching instant. Verified: the click lands in the same time column in all
  three channels (peak-col Left/Front/Right ≈ 5/5/6), and channels correlate
  0.91–0.93 (same press, but different angle = useful difference).
- One keystroke → **one 3-channel sample** = 3 spectrograms stacked
  (channel 0 left, 1 front, 2 right). E.g. key `a`: 147 samples = 441 spectrograms.

**Result:** 13 keys, 1842 samples, **99.0% validation** (vs 87% single-phone).
Live fresh recording: ~28%.

---

## 6. IMPORTANT caveat: the 99% is optimistic (read before reporting)

99% validation but 28% live is **not** classic overfitting (train ≈ val ≈ 99%,
no gap). The real cause is **data leakage from how data was recorded**:

- Each key = one continuous recording. A random train/val split puts clicks from
  the **same recording** in both train and val.
- So the model can cheat: it recognizes *which recording* a click came from
  (room tone, mic position, session acoustics), and recording-identity maps
  perfectly to the key. That cheat does not exist in a new recording → 28% live.
- Classic ML pitfall (like a model learning the scanner instead of the disease).

**Honest numbers to report (measured):**
- Same-session validation: 99% (multi-view) vs 87% (single-phone) — leaked, overstated.
- **Cross-session validation: 65% on 5 keys (a, o, q, r, t)** — the real generalization.
  Train 100% vs val 65% shows the true gap the naive split hid. Random = 20%, so 3.25x chance.
  Per-key cross-session: r 94%, a 88%, o 69%, q 56%, **t 20% (weak, re-check this key)**.
- Fresh live free-typing: ~28–42% (avg ~33%), continuous words, hardest case.

The honest story is **99% → 65% → 33%**: naive validation, cross-session validation,
live. Reporting all three (and why the 99% lies) is the rigorous way to present it.

**To get a trustworthy number:** validate **across sessions**. Record each key in
two separate sessions, train on session 1, test on session 2. That removes the
recording-identity cheat. If multi-view still beats single-phone there, the
result is solid. (This is a TODO.)

Framing this honestly in the report ("naive validation leaks session identity;
cross-session and live numbers are the real ones") is a strength, not a weakness.

---

## 7. Defense — acoustic shield

`acoustic_shield.py` plays masking audio through speakers to break the attack,
two ways at once:
1. Shaped noise in the keystroke band (~1–10 kHz) buries the click fingerprints.
2. Randomized fake click bursts trigger the attacker's onset detector, so it
   slices keystrokes that never happened and the decoded text desyncs.

Modes: `pink` (noise), `clicks` (fake keystrokes), `mixed` (both).
Test: `python src/acoustic_shield.py --mode mixed --volume 0.3 --duration 10`.
API for `app.py`: `AcousticShield().start() / .stop() / .set_volume() / .set_mode()`.

Demo story: attack reads typing → turn shield on → attack accuracy collapses.
(The manual version was already observed: ~41% quiet → ~25% with noise.)

---

## 8. File reference

| File | Purpose |
|---|---|
| `signal_processing.py` | onset detection, click filter, slicing, Mel-spectrogram |
| `extract_phone.py` | single-phone: recordings → labeled spectrograms |
| `classifier.py` | single-phone CNN training + predictor |
| `test_predict.py` | single-phone: decode a recording |
| `sort_recordings.py` | sort `<key>-<position>` files into left/front/right folders |
| `extract_multiview.py` | 3-phone: align + stack into (3,64,32) samples |
| `classifier_mv.py` | 3-channel CNN training + predictor |
| `test_predict_mv.py` | 3-phone: decode a recording (3 inputs) |
| `acoustic_shield.py` | the defense (masking + fake clicks) |
| `record_dual.py` | parallel 2-mic recorder (PC + phone) — note: both PC mics reject keystrokes, see §2 |

---

## 9. TODO / future work

- Cross-session validation (two sessions per key) for the honest multi-view number.
- Record more balanced keys with background noise matching the demo room.
- Wire the shield toggle into `app.py` for a one-screen attack-vs-defense demo.
- Beam-search language decoder to clean up word-level output.
- True multi-mic TDoA needs a single synced stereo device (not possible with
  separate phones or WO Mic) — described as future work only.
