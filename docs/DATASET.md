# How to build the keystroke dataset

This is the plan for the data that trains the attack model. Read it before you record.
The tool is the **Create dataset** card in the control panel of `src/phone_recorder.py`
(README section 6 has the setup). It records natural typing on the laptop with all
phones at the same time and labels every key press automatically.

## How it works

1. You click **Start dataset session** and type the text that the page shows.
2. Each phone records raw audio. Each key press on the laptop is sent to the laptop
   with its time and its physical key.
3. When you click **Stop**, the laptop finds each key press in the audio of each phone
   and saves one spectrogram per press and per phone:
   `data/spectrograms/<key>/<phone>-<session>__<press>.npy`.
4. The same press number in the files of the different phones is the same key press.
   So a model can use the 3 phones together, or you can pool all phones as more data.

One press of a key gives **one sample for each phone**. With 3 phones, one press gives
3 samples.

## What the sound can and cannot tell apart

The model hears the **physical key**, not the character. These pairs press the same key
and make the same sound, so the model cannot separate them by sound:

- `a` and `A` (Shift), `1` and `!`, `/` and `?`, `.` and `>`, and so on.

For this reason the dataset labels every press with its physical key. The shift state
and the case must come later from the language decoder and the context, not from the
sound. So aim to cover the **47 physical keys** that normal typing reaches (a-z, 0-9,
space, and the unshifted punctuation `- = [ ] \ ; ' , . /`). The shifted symbols
(`! @ # ... { } |`) share a key with one of these and get no separate sample. The key
grid greys them out.

## How much to record

Count by **key presses typed** (not by samples; the 3 phones multiply the samples).
The key grid (Dataset view) shows the count and the target for each key.

| Keys | Target presses per key | Samples per key with 3 phones |
| --- | --- | --- |
| Letters a-z and space | 150 | ~450 |
| Digits 0-9 | 50 | ~150 |
| Unshifted punctuation | 40 | ~120 |

This is about **5000 key presses in total**, or **40-60 minutes** of guided typing. The
common letters (e, t, a, ...) reach the target quickly. The rare letters (j, q, x, z),
the digits and the punctuation are rare in normal text, so the page gives you extra
drill lines for the keys that are behind. This is why the target takes time: it is not
the total text, it is the rarest key.

**Minimum for a working demo** (if you have little time): letters to **80**, digits and
punctuation to **30**, in **3 sessions**. About 25 minutes of typing. It still gives
~240 samples per letter across 3 phones and 3 sessions.

## The most important rule: use several sessions

Do **not** record everything in one session. One long recording has one acoustic
fingerprint (the exact phone position, the room, the mic state). A model learns that
fingerprint and looks good in a test, but fails on new audio. Our own test showed this:
a model told two recordings apart with 95% accuracy only from the fingerprint, not from
the keys.

So:

- Record **4 to 6 sessions**, each **8 to 12 minutes**. Different times, or different
  days, are better.
- Keep the phone positions on the tape marks (phone1, phone2, phone3 in the same place
  for the demo). Small natural differences between sessions actually help the model.
- Train with a **split by session**: some sessions for training, at least one kept only
  for the test. `src/keystroke_dataset.py` writes a `groups` value (the session id) for
  exactly this. Never split the samples of one session between train and test.

## How to do it well

1. **Fix the phones.** Put phone1, phone2, phone3 in their demo positions and mark each
   with tape. Do not move them. Give each phone the same name every time.
2. **Quiet the phones.** Turn on Do Not Disturb, connect the charger, keep the recorder
   page open with the screen on.
3. **Quiet the room.** Do not talk while you type. The click filter rejects most speech,
   but not all.
4. **Type naturally.** Normal speed. Fix mistakes with Backspace (this is realistic and
   the label is still the real key). Click the typing box if it loses focus.
5. **One typist is enough for a one-person demo.** Two or three typists make the model
   work for more people. Write the typist name in the box, so you can tell the sessions
   apart.
6. **Check each session.** After Stop, the page shows, for each phone, how many presses
   it found and how many pass the click filter. Aim for **more than 85% found** on each
   phone. If a phone is low, move it closer to the keyboard and record the session again
   (**Delete session**, then record).
7. **Watch the grid.** Dataset view: green keys reached the target. Keep typing until the
   rare keys are green too.

## After recording

Check the totals:
```bash
python src/keystroke_dataset.py --summary
```
Align a session again (for example after a change in the code):
```bash
python src/keystroke_dataset.py data/sessions/<session>
```
Train. The simplest strong model pools all phone spectrograms as more training data for
the existing `src/classifier.py`. For a model that uses the 3 phones together at the same
press, `keystroke_dataset.load_multiview()` returns the aligned views, the labels and the
session groups.

The sessions (audio and labels) and the spectrograms are not in git. To give the data to
a teammate, send `data/sessions/` and `data/spectrograms/` as one zip.
