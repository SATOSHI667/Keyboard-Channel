# Build the keystroke dataset

This is the full guide to record the training data with 3 phones and natural typing.
You type normal text on the laptop while all phones record. The tool labels every key
press with its physical key and finds it in the audio of each phone. One key press gives
one labeled sample for each phone.

- The tool is the **Create dataset** card in the control panel of `src/phone_recorder.py`.
- The aligner that finds the key presses in the audio is `src/keystroke_dataset.py`.
- The samples are saved as `data/spectrograms/<key>/<phone>-<session>__<press>.npy`.

---

## Quick start

On the laptop (the phones and the laptop on the same Wi-Fi):

```bash
.venv/bin/python src/phone_recorder.py
```
On Windows: `.venv\Scripts\python.exe src\phone_recorder.py`. First time on a laptop, see
README section 6, parts A to C, to install the packages and the phone certificate.

Then:
1. Open `http://localhost:8000/control` on the laptop.
2. Connect the 3 phones (README section 6). Give them the names `phone1`, `phone2`,
   `phone3`. Keep each phone in the same position for the whole demo.
3. **Keep every phone awake and the recorder page in the foreground.** This is the most
   common reason a session fails (see "Keep the phones streaming" below).
4. In the **Create dataset** card, write the typist name, click **Start dataset session**.
5. Type the text the page shows, at your normal speed.
6. Click **Stop session**. Read the per-phone report. Aim for **more than 85% found** on
   each phone.
7. Record 4 to 6 sessions. Watch the **Keys** grid (Dataset view) go green.

Check the totals any time:
```bash
python src/keystroke_dataset.py --summary
```

---

## Step 1: run the server

The server runs on the laptop. Use the Python of the `.venv` environment directly, so you
do not have to activate it.

macOS / Linux:
```bash
.venv/bin/python src/phone_recorder.py
```
Windows (PowerShell):
```powershell
.venv\Scripts\python.exe src\phone_recorder.py
```

The terminal prints the control-panel address and the phone address. The first time on a
laptop, the server makes its certificates and the computer asks to allow incoming
connections (allow **Private and Public** on Windows). Open `http://localhost:8000/control`
on the laptop. To stop the server, press Ctrl+C.

If you have not set up the laptop or the phones yet, do README section 6, parts A to C
first (install the packages, connect the phones, install the certificate on each phone).

## Step 2: connect the phones and keep them streaming

Connect `phone1`, `phone2`, `phone3` (README section 6, part C or D). In the control panel,
the **Phones** box shows each phone with a moving level meter, and *Echo cancel*,
*Noise supp.* and *Auto gain* must all show **off**.

**Keep the phones streaming (important).** A phone must send its audio to the laptop in
real time. If the screen dims, or the recorder tab goes to the background, or the Wi-Fi is
weak, Android slows the page down and the audio arrives late in bursts. The aligner then
cannot match the key presses to the sound, and most of that phone's samples are lost. In
our first real session, one phone did this and gave only 13% of the presses, while a
healthy phone on the same keyboard gave 97%.

So, for every phone:
- Keep the **screen on** and the **recorder page in the foreground**. Do not switch apps
  on the phone. Connect the charger.
- Use **strong Wi-Fi**. If a phone is far from the router or keeps failing, connect it by
  **USB** instead (README section 6: `adb reverse`, then open `http://localhost:8000`).
  USB does not drop.
- While you record, glance at the **Phones** meters. A healthy phone's meter moves all the
  time. A phone that shows "No audio for N s" or a frozen meter is not streaming.

## Step 3: record a session

1. Put the phones in their demo positions. Mark each one with tape and do not move it.
2. Turn on **Do Not Disturb** on each phone, so notification sounds do not go into the
   audio.
3. In the **Create dataset** card, write the **typist** name (and an optional note, for
   example "phones on the tape marks, quiet room").
4. Click **Start dataset session**. The single-key card is disabled while a session runs.
5. Type the text that the page shows, at your **normal speed**. Each key press becomes a
   labeled sample for each phone. Typing mistakes are OK, because the label is the physical
   key; fix them with **Backspace**. **Enter** goes to the next line.
   - If the typing box turns grey ("This window does not get the key presses now"), click
     it, then type again.
   - The prompt adapts: when the rare letters, the digits or the punctuation are behind, it
     gives you drill lines for them.
6. Record for **8 to 12 minutes**, then click **Stop session**. The laptop finds the key
   presses in the audio and makes the spectrograms. This takes a few seconds. Keep the page
   open.

## Step 4: read the report

After Stop, the session report shows, for each phone:

- **found / presses**: how many key presses were found in that phone's audio. **Aim for
  more than 85%.**
- **delay**: the constant delay of the phone (mic buffer and network). Any value is fine.
- **jitter**: how steady the delay is. A few ms is good.
- **clock**: the clock drift of the phone, corrected automatically.
- **pass the click filter**: how many look like clean clicks. This is only a quality hint;
  all found presses are saved and labeled, because the label is known.

The **Keys** grid (Dataset view) shows the count and the target for each key. Green keys
reached the target. The number on a key is the key presses found for it so far.

**If a phone found less than about 85%,** it did not stream well (Step 2). Click **Delete
session** and record it again with that phone kept awake, in the foreground, on strong
Wi-Fi or USB. A good phone reaches more than 90%.

## Step 5: how much to record

Count by **key presses typed**. One press gives one sample per phone, so 3 phones triple
the samples.

| Keys | Target presses per key | Samples per key with 3 phones |
| --- | --- | --- |
| Letters a-z and space | 150 | ~450 |
| Digits 0-9 | 50 | ~150 |
| Unshifted punctuation `- = [ ] \ ; ' , . /` | 40 | ~120 |

This is about **5000 key presses in total**, or **40 to 60 minutes** of guided typing. The
common letters reach the target quickly; the rare keys take longer, so the prompt drills
them for you.

**Minimum for a working demo** (little time): letters to **80**, digits and punctuation to
**30**, in **3 sessions**. About 25 minutes of typing.

**Use several sessions, not one long one.** This is the most important rule for a model
that works on new audio. One recording has one acoustic fingerprint (the exact phone
position, the room). A model can learn the fingerprint instead of the keys, look good in a
test, and fail on real audio. Our own test showed a model telling two recordings apart with
95% accuracy only from the fingerprint. So:

- Record **4 to 6 sessions** of 8 to 12 minutes, at different times or on different days.
- Keep the phone positions on the tape marks. Small natural differences between sessions
  help the model.
- When you train, split **by session**: keep at least one whole session only for the test.
  The aligner writes a session id with every sample for exactly this.

## What the sound can and cannot tell apart

The model hears the **physical key**, not the character. `a` and `A`, `1` and `!`, `.` and
`>` press the same key and make the same sound. So the dataset labels every press with its
physical key, and the case or the shift must come later from the language decoder, not from
the sound. Aim to cover the **47 physical keys** that natural typing reaches (a-z, 0-9,
space, and the unshifted punctuation). The shifted symbols share a key with one of these and
get no separate sample; the grid greys them out.

## Step 6: form the final dataset and train

Show the totals over all sessions:
```bash
python src/keystroke_dataset.py --summary
```

Align a session again (for example after you pull a code change):
```bash
python src/keystroke_dataset.py data/sessions/<session>
```

Train. The simplest strong model pools all the phone spectrograms as more training data for
the existing classifier:
```bash
python src/classifier.py --train
```
It reads `data/spectrograms/`. For a model that uses the 3 phones together at the same key
press, `keystroke_dataset.load_multiview()` returns the aligned views, the labels and the
session groups (use the groups for a split by session).

## Share and keep the data

Git does not keep the sessions (`data/sessions/`) or the spectrograms
(`data/spectrograms/`). To give the data to a teammate, send both folders as one zip. Do
not share the `certs/` folder: it holds the laptop's private keys.

## Troubleshooting

| What you see | What it means and what to do |
| --- | --- |
| One phone found far fewer presses than the others (for example 13% while another is 97%) | That phone did not stream in real time. Keep its screen on, the recorder page in the foreground, on strong Wi-Fi, or connect it by USB. Delete the session and record again. |
| "the delay is not clear (only N% of the key presses agree)" | The phone's audio arrived in bursts, so the alignment could not lock on. Same fix as above. |
| A phone's file is shorter than the session | The phone stopped sending (screen off, Wi-Fi drop, or app in the background). Keep it awake and in the foreground. |
| Many presses but few "pass the click filter" | This is only a quality hint, not an error. All found presses are saved and labeled. If you want louder clicks, move the phone closer to the keyboard. |
| The typing box is grey during a session | The browser window lost the key presses. Click the typing box, then type again. |
| Few presses found on every phone, "at least 20 are necessary" | The session was too short. Type at least a minute so the aligner can measure the delay. |
