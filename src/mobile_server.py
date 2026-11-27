"""Mobile Web Server & Batch Acoustic Keystroke Decoder.
Records the full audio clip on the phone and submits the complete WAV once
for whole-clip denoising, TTA CNN inference, and dictionary phrase decoding.
"""

import sys
import io
import socket
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import soundfile as sf
import uvicorn
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route
from starlette.middleware.cors import CORSMiddleware

from src.classifier import KeystrokePredictor, predict_recording
from src.language_decoder import LanguageDecoder
from src.acoustic_shield import AcousticShield

# Initialize components
predictor = KeystrokePredictor()
decoder = LanguageDecoder()
shield = AcousticShield(mode="mixed", volume=0.25)


def _is_shield_active() -> bool:
    """Returns True when AcousticShield speaker output is actively running."""
    return bool(shield.is_on()) if hasattr(shield, "is_on") else bool(getattr(shield, "is_active", False))

# Minimum confidence required for a character to be printed (rejects random noise)
MIN_CONFIDENCE_THRESHOLD = 0.15


def _warmup_pipeline():
    """Pre-warms Librosa/Numba JIT and PyTorch so the first live keystroke has ~20ms latency."""
    try:
        for sr_test in (44100, 48000):
            dummy = np.zeros(int(sr_test * 0.15), dtype=np.float32)
            idx0 = int(sr_test * 0.04)
            decay = np.exp(-np.arange(len(dummy) - idx0) / (0.005 * sr_test))
            dummy[idx0:] = 0.2 * decay * np.sin(2 * np.pi * 2000 * np.arange(len(dummy) - idx0) / sr_test)
            buf = io.BytesIO()
            sf.write(buf, dummy, sr_test, format="WAV", subtype="PCM_16")
            _process_audio_sync(buf.getvalue(), 0.004)
    except Exception:
        predictor.predict_probs(np.zeros((64, 32), dtype=np.float32))


def get_local_ip() -> str:
    """Finds the local network IP of the laptop."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


# --- HTML / JS Mobile Frontend with Burst-Aware Transient Capture ---
HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
    <title>Acoustic Keystroke Eavesdropper</title>
    <style>
        :root {
            --bg: #0d1117;
            --card: #161b22;
            --border: #30363d;
            --accent: #58a6ff;
            --danger: #f85149;
            --success: #3fb950;
            --text: #c9d1d9;
            --text-bright: #ffffff;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
        body { background: var(--bg); color: var(--text); padding: 16px; display: flex; flex-direction: column; align-items: center; min-height: 100vh; }
        .container { width: 100%; max-width: 480px; display: flex; flex-direction: column; gap: 14px; }
        
        header { text-align: center; margin-bottom: 4px; }
        h1 { font-size: 1.35rem; color: var(--text-bright); display: flex; align-items: center; justify-content: center; gap: 8px; }
        p.subtitle { font-size: 0.8rem; color: #8b949e; margin-top: 2px; }

        .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px; }
        
        canvas { width: 100%; height: 50px; background: #000000; border-radius: 8px; margin-top: 6px; }

        .terminal { background: #05070a; border: 1px solid var(--border); border-radius: 8px; padding: 12px; min-height: 110px; font-family: monospace; font-size: 1.1rem; }
        .stream-title { font-size: 0.72rem; color: #8b949e; text-transform: uppercase; margin-bottom: 4px; display: flex; justify-content: space-between; }
        .raw-keys { color: var(--accent); font-weight: bold; letter-spacing: 2px; word-break: break-all; min-height: 26px; }
        .word-result { color: var(--success); font-size: 1.25rem; font-weight: bold; margin-top: 8px; border-top: 1px dashed var(--border); padding-top: 6px; word-break: break-word; min-height: 30px; }
        
        .btn { width: 100%; padding: 14px; border: none; border-radius: 10px; font-size: 1rem; font-weight: bold; cursor: pointer; display: flex; align-items: center; justify-content: center; gap: 8px; transition: 0.2s; }
        .btn-start { background: var(--danger); color: white; }
        .btn-start.listening { background: var(--success); animation: pulse 2s infinite; }
        .btn-clear { background: var(--card); border: 1px solid var(--border); color: #8b949e; margin-top: 8px; padding: 8px; font-size: 0.82rem; }
        .btn-shield { background: rgba(88, 166, 255, 0.15); border: 1px solid var(--accent); color: var(--accent); padding: 4px 10px; border-radius: 6px; font-size: 0.75rem; font-weight: bold; cursor: pointer; }
        
        .controls-row { display: flex; align-items: center; justify-content: space-between; font-size: 0.8rem; gap: 8px; margin-top: 8px; }
        .controls-row input[type="range"] { flex: 1; }

        .shield-banner { display: flex; align-items: center; justify-content: space-between; padding: 10px 12px; border-radius: 8px; background: rgba(88, 166, 255, 0.08); border: 1px solid var(--border); font-size: 0.82rem; gap: 8px; }
        .shield-badge { font-weight: bold; padding: 3px 8px; border-radius: 6px; font-size: 0.72rem; }
        .shield-off { background: rgba(248, 81, 73, 0.2); color: var(--danger); }
        .shield-on { background: rgba(63, 185, 80, 0.2); color: var(--success); }

        .status-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; background: #8b949e; margin-right: 4px; }
        .status-dot.active { background: var(--success); }

        @keyframes pulse {
            0% { box-shadow: 0 0 0 0 rgba(63, 185, 80, 0.6); }
            70% { box-shadow: 0 0 0 12px rgba(63, 185, 80, 0); }
            100% { box-shadow: 0 0 0 0 rgba(63, 185, 80, 0); }
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>📱 Keystroke Eavesdropper</h1>
            <p class="subtitle">Record &amp; Submit Acoustic Side-Channel Decoder</p>
        </header>

        <div class="shield-banner">
            <div>
                <span id="shield-status" class="shield-badge shield-off">SHIELD OFF</span>
            </div>
            <button class="btn-shield" onclick="toggleShield()">Toggle Defense</button>
        </div>

        <button id="toggle-btn" class="btn btn-start" onclick="toggleRecording()">
            🎙️ Record Audio
        </button>

        <div class="card">
            <div class="stream-title">
                <span>Mic Activity (<span id="sr-tag">-- kHz</span>)</span>
                <span id="mic-status"><span class="status-dot"></span>Idle</span>
            </div>
            <canvas id="waveform"></canvas>
            
            <div class="controls-row">
                <span>Noise Gate:</span>
                <input type="range" id="noise-gate" min="1" max="10" value="4" oninput="updateGateLabel()">
                <span id="gate-val" style="width: 52px; text-align: right;">Normal</span>
            </div>
        </div>

        <div class="card">
            <div class="stream-title">
                <span>Submitted Audio Result</span>
                <span id="latency-tag" style="color: #8b949e;"></span>
            </div>
            <div class="terminal">
                <div class="stream-title">
                    <span>Raw Predicted Keys</span>
                    <span id="confidence-tag" style="color: var(--accent);"></span>
                </div>
                <div id="raw-keys" class="raw-keys">_</div>
                <div class="stream-title" style="margin-top: 8px;">Decoded Text</div>
                <div id="decoded-word" class="word-result">[Record &amp; submit audio to decode]</div>
            </div>
            <button class="btn btn-clear" onclick="clearOutput()">Clear Result</button>
        </div>
    </div>

    <script>
        let isRecording = false;
        let isSubmitting = false;
        let audioContext = null;
        let mediaStream = null;
        let processor = null;
        let actualSampleRate = 44100;
        let recordedChunks = [];
        let recordStartMs = 0;

        const canvas = document.getElementById('waveform');
        const canvasCtx = canvas.getContext('2d');
        const rawKeysEl = document.getElementById('raw-keys');
        const decodedWordEl = document.getElementById('decoded-word');
        const toggleBtn = document.getElementById('toggle-btn');
        const shieldStatusEl = document.getElementById('shield-status');
        const micStatusEl = document.getElementById('mic-status');
        const noiseGateSlider = document.getElementById('noise-gate');
        const gateValEl = document.getElementById('gate-val');
        const confTag = document.getElementById('confidence-tag');
        const srTag = document.getElementById('sr-tag');
        const latencyTag = document.getElementById('latency-tag');

        function getGateThreshold() {
            // Range: ~0.001 (Low) to ~0.010 (Strict)
            return 0.001 * parseInt(noiseGateSlider.value);
        }

        function updateGateLabel() {
            const v = parseInt(noiseGateSlider.value);
            if (v <= 2) gateValEl.innerText = "Low";
            else if (v <= 5) gateValEl.innerText = "Normal";
            else if (v <= 8) gateValEl.innerText = "High";
            else gateValEl.innerText = "Strict";
        }

        async function toggleRecording() {
            if (isSubmitting) return;
            if (isRecording) await stopAndSubmit();
            else await startRecording();
        }

        async function toggleShield() {
            try {
                const res = await fetch("/api/shield/toggle", { method: "POST" });
                const data = await res.json();
                updateShieldBadge(data.shield_active);
            } catch (err) {
                console.error("Shield toggle failed", err);
            }
        }

        function updateShieldBadge(active) {
            if (active) {
                shieldStatusEl.className = "shield-badge shield-on";
                shieldStatusEl.innerText = "SHIELD ACTIVE (JAMMED)";
            } else {
                shieldStatusEl.className = "shield-badge shield-off";
                shieldStatusEl.innerText = "SHIELD OFF";
            }
        }

        async function startRecording() {
            try {
                mediaStream = await navigator.mediaDevices.getUserMedia({
                    audio: {
                        echoCancellation: false,
                        noiseSuppression: false,
                        autoGainControl: false,
                        channelCount: 1
                    }
                });

                const AudioCtx = window.AudioContext || window.webkitAudioContext;
                audioContext = new AudioCtx({ sampleRate: 44100 });
                if (audioContext.state === 'suspended') {
                    await audioContext.resume();
                }

                actualSampleRate = audioContext.sampleRate;
                srTag.innerText = (actualSampleRate / 1000).toFixed(1) + " kHz";
                recordedChunks = [];
                recordStartMs = performance.now();

                const source = audioContext.createMediaStreamSource(mediaStream);
                processor = audioContext.createScriptProcessor(2048, 1, 1);

                processor.onaudioprocess = (e) => {
                    if (!isRecording) return;
                    const inputData = e.inputBuffer.getChannelData(0);
                    const frameCopy = new Float32Array(inputData);
                    recordedChunks.push(frameCopy);
                    drawWaveform(frameCopy);
                    const sec = ((performance.now() - recordStartMs) / 1000).toFixed(1);
                    micStatusEl.innerHTML = `<span class="status-dot active"></span>Recording (${sec}s)...`;
                };

                source.connect(processor);
                processor.connect(audioContext.destination);

                isRecording = true;
                toggleBtn.classList.add('listening');
                toggleBtn.innerHTML = "⏹️ Stop &amp; Submit Audio";
                micStatusEl.innerHTML = '<span class="status-dot active"></span>Recording (0.0s)...';
            } catch (err) {
                alert("Microphone Access Error: " + err.message);
            }
        }

        async function stopAndSubmit() {
            isRecording = false;
            isSubmitting = true;
            if (mediaStream) mediaStream.getTracks().forEach(t => t.stop());
            if (processor) processor.disconnect();
            if (audioContext) await audioContext.close();

            toggleBtn.classList.remove('listening');
            toggleBtn.disabled = true;
            toggleBtn.innerHTML = "⏳ Processing Audio...";
            micStatusEl.innerHTML = '<span class="status-dot"></span>Submitting full recording...';

            try {
                const totalLen = recordedChunks.reduce((acc, c) => acc + c.length, 0);
                let merged = mergeBuffers(recordedChunks, totalLen);
                recordedChunks = [];

                // Trim brief tap noise from pressing Record / Stop when clip is > 0.7s
                if (merged.length > Math.floor(0.7 * actualSampleRate)) {
                    const headTrim = Math.floor(0.22 * actualSampleRate);
                    const tailTrim = Math.floor(0.18 * actualSampleRate);
                    merged = merged.subarray(headTrim, merged.length - tailTrim);
                }

                await submitFullAudio(merged, actualSampleRate, getGateThreshold());
            } finally {
                isSubmitting = false;
                toggleBtn.disabled = false;
                toggleBtn.innerHTML = "🎙️ Record Audio";
                micStatusEl.innerHTML = '<span class="status-dot"></span>Idle';
            }
        }

        function mergeBuffers(buffers, totalLen) {
            const result = new Float32Array(totalLen);
            let offset = 0;
            for (const b of buffers) {
                result.set(b, offset);
                offset += b.length;
            }
            return result;
        }

        function encodeWAV(samples, sampleRate) {
            const buffer = new ArrayBuffer(44 + samples.length * 2);
            const view = new DataView(buffer);
            const writeString = (view, offset, string) => {
                for (let i = 0; i < string.length; i++) view.setUint8(offset + i, string.charCodeAt(i));
            };

            writeString(view, 0, 'RIFF');
            view.setUint32(4, 36 + samples.length * 2, true);
            writeString(view, 8, 'WAVE');
            writeString(view, 12, 'fmt ');
            view.setUint32(16, 16, true);
            view.setUint16(20, 1, true);
            view.setUint16(22, 1, true);
            view.setUint32(24, sampleRate, true);
            view.setUint32(28, sampleRate * 2, true);
            view.setUint16(32, 2, true);
            view.setUint16(34, 16, true);
            writeString(view, 36, 'data');
            view.setUint32(40, samples.length * 2, true);

            let offset = 44;
            for (let i = 0; i < samples.length; i++) {
                let s = Math.max(-1, Math.min(1, samples[i]));
                view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
                offset += 2;
            }
            return new Blob([buffer], { type: 'audio/wav' });
        }

        async function submitFullAudio(samples, sr, gateThreshold) {
            const wavBlob = encodeWAV(samples, sr);
            const formData = new FormData();
            formData.append("audio_file", wavBlob, "recording.wav");
            formData.append("gate_threshold", gateThreshold.toString());

            try {
                const t0 = performance.now();
                const res = await fetch("/api/predict_audio", { method: "POST", body: formData });
                const data = await res.json();
                const rtt = Math.round(performance.now() - t0);
                latencyTag.innerText = `${rtt} ms · ${data.detected_clicks || 0} clicks`;

                if (data.detected_keys && data.detected_keys.length > 0) {
                    rawKeysEl.innerText = data.raw_text || data.detected_keys.map(k => k === "space" ? " " : k).join("");
                    decodedWordEl.innerText = data.decoded_text || rawKeysEl.innerText;
                    if (data.confidences && data.confidences.length > 0) {
                        const avgConf = Math.round(data.confidences.reduce((a, b) => a + b, 0) / data.confidences.length * 100);
                        confTag.innerText = `Avg Conf: ${avgConf}%`;
                    }
                } else {
                    rawKeysEl.innerText = "(no valid keystrokes detected)";
                    decodedWordEl.innerText = "[Try typing closer to the mic or lowering Noise Gate]";
                    confTag.innerText = "";
                }

                updateShieldBadge(data.shield_active);
            } catch (err) {
                console.error("Inference request failed", err);
                decodedWordEl.innerText = "[Upload failed — check server connection]";
            }
        }

        function drawWaveform(samples) {
            canvasCtx.fillStyle = "#000000";
            canvasCtx.fillRect(0, 0, canvas.width, canvas.height);
            canvasCtx.lineWidth = 2;
            canvasCtx.strokeStyle = isRecording ? "#3fb950" : "#58a6ff";
            canvasCtx.beginPath();

            const step = Math.max(1, Math.floor(samples.length / 128));
            const sliceWidth = canvas.width / (samples.length / step);
            let x = 0;
            for (let i = 0; i < samples.length; i += step) {
                const v = samples[i] * 3.0;
                const y = (canvas.height / 2) + (v * canvas.height / 2);
                if (i === 0) canvasCtx.moveTo(x, y);
                else canvasCtx.lineTo(x, y);
                x += sliceWidth;
            }
            canvasCtx.stroke();
        }

        function clearOutput() {
            rawKeysEl.innerText = "_";
            decodedWordEl.innerText = "[Record & submit audio to decode]";
            confTag.innerText = "";
            latencyTag.innerText = "";
        }
    </script>
</body>
</html>
"""


def _process_audio_sync(audio_bytes: bytes, gate_threshold: float) -> dict:
    """Synchronous full-clip DSP + PyTorch CNN inference run inside threadpool."""
    audio, sr = sf.read(io.BytesIO(audio_bytes))

    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)

    min_peak = max(0.002, gate_threshold * 0.9)
    res = predict_recording(
        audio,
        int(sr),
        predictor,
        decoder=decoder,
        min_peak=min_peak,
        min_gap_s=0.10,
        min_conf=MIN_CONFIDENCE_THRESHOLD,
        use_tta=True,
    )

    return {
        "detected_keys": [e["char"] for e in res["events"]],
        "confidences": [e["conf"] for e in res["events"]],
        "raw_text": res["raw_text"],
        "decoded_text": res["decoded_text"],
        "detected_clicks": res["detected_clicks"],
        "duration_sec": res["duration_sec"],
        "shield_active": _is_shield_active(),
    }


async def handle_home(request):
    """Serves the mobile web page."""
    return HTMLResponse(HTML_PAGE)


async def handle_predict_audio(request):
    """Receives phone audio burst and dispatches DSP + CNN inference to threadpool."""
    form = await request.form()
    audio_field = form.get("audio_file")
    if not audio_field:
        return JSONResponse({"error": "No audio file uploaded"}, status_code=400)

    try:
        gate_threshold = float(form.get("gate_threshold", 0.003))
    except (TypeError, ValueError):
        gate_threshold = 0.003

    audio_bytes = await audio_field.read()
    result = await run_in_threadpool(_process_audio_sync, audio_bytes, gate_threshold)
    return JSONResponse(result)


async def handle_shield_toggle(request):
    """Toggles acoustic shield on the laptop."""
    if _is_shield_active():
        shield.stop()
    else:
        shield.set_mode("mixed")
        shield.set_volume(0.25)
        shield.start()
    return JSONResponse({"shield_active": _is_shield_active()})


routes = [
    Route("/", handle_home, methods=["GET"]),
    Route("/api/predict_audio", handle_predict_audio, methods=["POST"]),
    Route("/api/shield/toggle", handle_shield_toggle, methods=["POST"]),
]

app = Starlette(routes=routes)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def start_server(port: int = 8000):
    print("🔥 Warming up DSP & PyTorch inference pipeline...")
    _warmup_pipeline()
    ip = get_local_ip()
    print("=" * 65)
    print("🚀  ACOUSTIC KEYSTROKE SERVER (RECORD & SUBMIT AUDIO)")
    print("=" * 65)
    print(f"📱 Direct local link:")
    print(f"    👉 http://{ip}:{port}")
    print(f"💻 Laptop test link:")
    print(f"    👉 http://localhost:{port}")
    print(f"🌐 For mobile HTTPS mic access, run in another terminal:")
    print(f"    👉 npx localtunnel --port {port}")
    print("=" * 65)
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")


if __name__ == "__main__":
    start_server(port=8000)
