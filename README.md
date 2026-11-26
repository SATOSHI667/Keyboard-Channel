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
│   ├── phone_recorder.py    # Records several phones over Wi-Fi; dataset sessions and single-key takes
│   ├── keystroke_dataset.py # Finds each key press in each phone's audio and labels the spectrograms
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

### 5. Run the Mobile Eavesdropper Web App
Start the live listening server for smartphones and browsers:
```powershell
python src/mobile_server.py
```
Open `http://localhost:8000` or scan your laptop's local IP on your phone!

### 6. Record with Two Phones (raw audio -> spectrograms)
`src/phone_recorder.py` records raw mic audio from several phones at the same time over Wi-Fi. The phone page turns off echo cancellation, noise suppression and automatic gain. After each take, the laptop saves one WAV file per phone and makes the 64x32 spectrograms for `classifier.py`:

- `data/keys-dual/<phone>/<key>.wav` (a second take of `a` becomes `a-2.wav`)
- `data/spectrograms/<key>/<phone>-<file>__000.npy`, `__001.npy`, ...

**You need**
- A laptop with Windows, macOS or Linux, and Git.
- Python 3.10 to 3.14 (64-bit). PyTorch has no package for Python 3.15 yet.
- Android phones with Chrome. The page also has the steps for an iPhone, but we tested only Android.
- One Wi-Fi network for the laptop and the phones. The hotspot of one of the phones is also OK.

#### A. Set up the laptop (once for each laptop, about 10 minutes)
1. Get the code. On a new laptop:
   ```bash
   git clone https://github.com/SATOSHI667/Keyboard-Channel.git
   cd Keyboard-Channel
   ```
   The repository is private. If Git asks you to sign in, use a GitHub account that has access to it.

   If you have the folder already, open a terminal in it and run `git pull`.
2. Make a Python environment in `.venv` and install the packages. PyTorch is a large download, thus this step can take some minutes.

   Windows (PowerShell):
   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
   If `py` is not found, or it has no Python 3.12, install Python 3.12 first with `winget install -e --id Python.Python.3.12` (or from python.org). Then open a new PowerShell window.

   macOS / Linux:
   ```bash
   python3.12 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt
   ```
   If `python3.12` is not found, install it first (macOS: `brew install python@3.12`, or from python.org).

   All commands in this section use the Python of `.venv` directly. Thus you do not have to activate the environment (PowerShell often blocks `Activate.ps1`).

#### B. Start the server (each time)
Windows (PowerShell):
```powershell
.venv\Scripts\python.exe src\phone_recorder.py
```
macOS / Linux:
```bash
.venv/bin/python src/phone_recorder.py
```
The terminal shows the addresses, for example:
```
  Control panel (open on this laptop):  http://localhost:8000/control

  Phones on Wi-Fi:  open  http://192.168.1.20:8000  on the phone.
                    The page shows the one-time setup. After it, use
                    https://192.168.1.20:8443
                    Chrome asks 'Connect to nearby devices?': tap Continue, then Allow.
```
The first time on a laptop, the server makes its certificates in `certs/`, and the computer asks if Python can accept incoming connections:
- Windows: select **Private networks** and **Public networks**, then click **Allow access**. Windows often puts a new Wi-Fi or a hotspot in the "Public" group. If you allow only "Private", the phones cannot connect.
- macOS: click **Allow**.

On the laptop, open the control panel at `http://localhost:8000/control`. To stop the server, push Ctrl+C in the terminal.

#### C. Set up each phone (once for each phone and each laptop)
Each laptop makes its own certificate. If a phone works with one laptop and you change to a different laptop, do these steps again with the new laptop. The phone keeps the old certificate too.
1. Connect the phone to the same Wi-Fi as the laptop.
2. In Chrome on the phone (not on the laptop), open the `http://<laptop-ip>:8000` address from the terminal. If Chrome asks **Connect to nearby devices?**, tap **Continue**, then **Allow**, and reload the page.
3. The page shows a one-time setup with 3 steps:
   1. Tap **Download certificate**.
   2. Open **Settings**, search for **CA certificate** and open it. Tap **Install anyway**, unlock the phone, and select `keyboard-channel-ca.crt` in Downloads. If the phone has no screen lock, Android asks you to set a PIN first.
   3. Tap **Open the recorder**, then **Start microphone**, and allow the microphone.
4. Bookmark the recorder page (`https://<laptop-ip>:8443`).

The page gives each phone its own name (`phone1`, `phone2`). In the control panel, the **Phones** box shows each phone with a moving level meter. For each phone, *Echo cancel*, *Noise supp.* and *Auto gain* must all show **off**.

#### D. Each time after that
1. Start the server (step B).
2. On each phone, open the bookmark and tap **Start microphone**.

If the laptop IP changed (for example, on a different Wi-Fi), the bookmark does not work. Open the new `http://<laptop-ip>:8000` address from the terminal and tap **Open the recorder**. You do not install the certificate again.

#### E. Build the dataset by natural typing (recommended)
This is the main way to make the training data. **Full guide: [docs/DATASET.md](docs/DATASET.md)** -
how to run it, how to keep the phones streaming, how much to record, and how to form and
train the dataset. Short version below.

1. Put the phones in their demo positions. Mark each one with tape and do not move it.
   Keep the names `phone1`, `phone2`, `phone3` in the same positions for the whole demo.
2. In the control panel, open the **Create dataset** card. Write the typist name. Click
   **Start dataset session**.
3. Type the text that the page shows, at your normal speed. Each key press becomes a
   labeled sample for each phone. Typing mistakes are OK; fix them with Backspace.
4. Click **Stop session**. The laptop finds each key press in the audio of each phone and
   makes the spectrograms. It shows, per phone, how many it found. Aim for more than 85%.
5. If a session is bad (a phone found few presses), click **Delete session** and record it
   again. Record 4 to 6 sessions of 8 to 12 minutes.
6. In the key grid, switch to **Dataset**. Green keys reached their target. The page gives
   you extra drill lines for the rare keys that are still behind.

Check the totals any time with `python src/keystroke_dataset.py --summary`.

#### F. Single-key take (for one key, or a quick check)
1. Put the phones near the keyboard. Keep them in the same place for all takes.
2. In the **Record a single key** card, click the key **a** in the key grid. Keep **Seconds** at 20. Click **Start**.
3. When the phones show **REC**, tap **a** steadily, about 40 times. The take stops after 20 s.
4. Read the **Last take** box. For each phone, it shows the WAV file and "N spectrograms from M detected sounds". Each tap must give one spectrogram. If N is much lower than the number of taps, tap harder or put the phone closer to the keyboard.
5. If a take is bad, click **Delete take**. This deletes its WAV files and spectrograms. Then record it again.
6. In the key grid, switch to **Single-key takes**. Green keys have a take from all connected phones.

When the new model is ready, train it with `python src/classifier.py --train`. It reads `data/spectrograms/`.

Git does not keep the recordings (`data/keys-dual/`), the sessions (`data/sessions/`) or the spectrograms (`data/spectrograms/`). To give them to a teammate, send the folders, for example as one zip file.

#### How the connection works
- Chrome gives the microphone only to a secure (HTTPS) page. Thus the server makes a small certificate authority of its own in `certs/`, and each phone installs it once. Each laptop makes its own. Do not copy or share the `certs/` folder, because it holds the private keys. Git ignores it.
- When the laptop IP changes, the server makes a new server certificate from the same authority. Thus the phones do not have to install anything again.
- The page turns off all voice processing in the browser and sends the raw samples (32-bit float, at the rate of the phone, usually 48 kHz) to the laptop over a WebSocket. Nothing is compressed.
- Port 8000 (HTTP) serves the control panel, the setup page and Android with USB. Port 8443 (HTTPS) serves the phones on Wi-Fi.

#### If something does not work
| Problem | Fix |
| --- | --- |
| `py` is not found, or `pip install` cannot find `torch` | Install 64-bit Python 3.12 (step A.2) and make `.venv` again with it. |
| `ERR_LOCAL_NETWORK_PERMISSION_MISSING`, or "Connect to nearby devices?" | Android blocks Chrome from the local network. Tap **Continue**, then **Allow**, and reload. Or: **Settings > Apps > Chrome > Permissions > Nearby devices > Allow**. |
| The phone cannot open the page, but `http://localhost:8000/control` opens on the laptop | The firewall of the laptop blocks the phones. Windows: open **Windows Security > Firewall & network protection > Allow an app through firewall > Change settings**, and select **Private** and **Public** for each **Python** line. macOS: open **System Settings > Network > Firewall > Options** and set Python to **Allow incoming connections**. |
| The phone cannot open the page (other error, or it keeps loading) | The Wi-Fi blocks devices from each other (usual on university Wi-Fi, for example eduroam). Turn on the hotspot of one phone. Connect the laptop and the other phone to it. The hotspot phone can also record. Then restart the server, because the laptop IP changes. |
| "Your connection is not private" | The certificate of this laptop is not installed on the phone. Do step C.3 again. |
| The laptop IP changed | Restart the server. It makes a new server certificate. You do not have to install anything on the phones again. |
| "Another phone is connected as phone1" | Change the name on the page, for example to `phone2`, and tap **Start microphone** again. |
| "No audio for N s" in the Phones box | The phone screen turned off, or the page is in the background. Open the page and keep the screen on. |
| "No sound passed the click filter" | Tap harder, or put the phone closer to the keyboard. |
| "Port 8000 is in use" | Close the other server (for example `mobile_server.py`), or start with other ports: `--port 8001 --https-port 8444`. |

Android with a USB cable also works, without a certificate: run `adb reverse tcp:8000 tcp:8000` on the laptop, then open `http://localhost:8000` on the phone.

After the project, remove the certificates from the phones: open **Settings**, search for **Trusted credentials** (Samsung: **View security certificates**), open the **User** tab, and remove each **Keyboard Channel local CA** (there is one for each laptop).

**Tips**
- Turn on Do Not Disturb, because notification sounds go into the recording.
- To record a variant, add a tag after a hyphen, for example `e-shield`. The file is `e-shield.wav`, and the key is still `e`.
- Recording starts 0.5 s after Start, and a manual Stop cuts the last 0.3 s. Thus the sounds of the button clicks are not in the files.
- Do not run `extract_phone.py` on `data/keys-dual/`. The recorder already made those spectrograms, and you would get each one twice.
- The files of the phones start within about 50 ms of each other. They are not sample-aligned.
