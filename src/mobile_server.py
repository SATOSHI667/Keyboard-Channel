"""Mobile Web Server & Live Acoustic Keystroke Decoder.
Low-latency transient-triggered audio streaming with acoustic noise filtering
and hardware sample-rate normalization for iOS/Android/Desktop browsers.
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
import librosa
import uvicorn
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route
from starlette.middleware.cors import CORSMiddleware

from src.signal_processing import (
    compute_melspectrogram,
    extract_click_slice,
    detect_onsets,
    is_valid_keystroke_click,
    SAMPLE_RATE,
    CLASSES
)
from src.classifier import KeystrokePredictor
from src.language_decoder import LanguageDecoder
from src.acoustic_shield import AcousticShield

# Initialize components
predictor = KeystrokePredictor()
decoder = LanguageDecoder()
shield = AcousticShield()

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
            <p class="subtitle">Instant Acoustic Side-Channel Decoder</p>
        </header>

        <div class="shield-banner">
            <div>
                <span id="shield-status" class="shield-badge shield-off">SHIELD OFF</span>
            </div>
            <button class="btn-shield" onclick="toggleShield()">Toggle Defense</button>
        </div>

        <button id="toggle-btn" class="btn btn-start" onclick="toggleListening()">
            🎙️ Place Phone on Desk & Start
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
                <span>Live Intercepted Keystrokes</span>
                <span id="latency-tag" style="color: #8b949e;"></span>
            </div>
            <div class="terminal">
                <div class="stream-title">
                    <span>Raw Key Stream</span>
                    <span id="confidence-tag" style="color: var(--accent);"></span>
                </div>
                <div id="raw-keys" class="raw-keys">_</div>
                <div class="stream-title" style="margin-top: 8px;">Reconstructed Text</div>
                <div id="decoded-word" class="word-result">[Waiting for typing...]</div>
            </div>
            <button class="btn btn-clear" onclick="clearOutput()">Clear Text</button>
        </div>
    </div>

    <script>
        let isListening = false;
        let audioContext = null;
        let mediaStream = null;
        let processor = null;
        let actualSampleRate = 44100;

        // Burst-aware ring-buffer capture state (eliminates 800ms lag & click slicing)
        let preRollBuffer = [];
        let preRollSamplesCount = 0;
        let isCapturingBurst = false;
        let captureBuffer = [];
        let burstStartMs = 0;
        let lastSpikeMs = 0;

        const PRE_ROLL_MS = 60;
        const SILENCE_HANG_MS = 130;
        const MAX_BURST_MS = 550;

        // Upload queue prevents dropped frames on mobile connections
        const uploadQueue = [];
        let isUploading = false;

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

        let accumulatedKeys = "";
        let accumulatedText = "";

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

        async function toggleListening() {
            if (isListening) stopListening();
            else await startListening();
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

        async function startListening() {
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

                const maxPreRollSamples = Math.floor(actualSampleRate * (PRE_ROLL_MS / 1000));
                preRollBuffer = [];
                preRollSamplesCount = 0;
                isCapturingBurst = false;
                captureBuffer = [];

                const source = audioContext.createMediaStreamSource(mediaStream);
                // Smaller 1024-sample frames (~21-23ms) eliminate lag
                processor = audioContext.createScriptProcessor(1024, 1, 1);
                
                processor.onaudioprocess = (e) => {
                    if (!isListening) return;
                    const inputData = e.inputBuffer.getChannelData(0);
                    const frameCopy = new Float32Array(inputData);
                    drawWaveform(frameCopy);

                    const now = performance.now();
                    const peak = getPeak(frameCopy);
                    const gateThreshold = getGateThreshold();

                    if (!isCapturingBurst) {
                        // Maintain sliding pre-roll buffer
                        preRollBuffer.push(frameCopy);
                        preRollSamplesCount += frameCopy.length;
                        while (preRollSamplesCount > maxPreRollSamples && preRollBuffer.length > 1) {
                            const dropped = preRollBuffer.shift();
                            preRollSamplesCount -= dropped.length;
                        }

                        if (peak >= gateThreshold) {
                            // Spike detected: start instant burst capture including pre-roll
                            isCapturingBurst = true;
                            captureBuffer = [...preRollBuffer];
                            preRollBuffer = [];
                            preRollSamplesCount = 0;
                            burstStartMs = now;
                            lastSpikeMs = now;
                            micStatusEl.innerHTML = '<span class="status-dot active"></span>Capturing Click...';
                        }
                    } else {
                        captureBuffer.push(frameCopy);
                        if (peak >= gateThreshold) {
                            lastSpikeMs = now;
                        }

                        const silenceElapsed = now - lastSpikeMs;
                        const totalElapsed = now - burstStartMs;

                        if (silenceElapsed >= SILENCE_HANG_MS || totalElapsed >= MAX_BURST_MS) {
                            const totalLen = captureBuffer.reduce((acc, c) => acc + c.length, 0);
                            const merged = mergeBuffers(captureBuffer, totalLen);
                            captureBuffer = [];
                            isCapturingBurst = false;
                            micStatusEl.innerHTML = '<span class="status-dot"></span>Listening...';

                            enqueueUpload(merged, actualSampleRate, gateThreshold);
                        }
                    }
                };

                source.connect(processor);
                processor.connect(audioContext.destination);

                isListening = true;
                toggleBtn.classList.add('listening');
                toggleBtn.innerHTML = "⏹️ Stop Eavesdropping";
                micStatusEl.innerHTML = '<span class="status-dot"></span>Listening...';
            } catch (err) {
                alert("Microphone Access Error: " + err.message);
            }
        }

        function stopListening() {
            isListening = false;
            isCapturingBurst = false;
            captureBuffer = [];
            preRollBuffer = [];
            if (mediaStream) mediaStream.getTracks().forEach(t => t.stop());
            if (processor) processor.disconnect();
            if (audioContext) audioContext.close();
            toggleBtn.classList.remove('listening');
            toggleBtn.innerHTML = "🎙️ Place Phone on Desk & Start";
            micStatusEl.innerHTML = '<span class="status-dot"></span>Idle';
        }

        function getPeak(arr) {
            let m = 0;
            for (let i = 0; i < arr.length; i++) {
                const a = Math.abs(arr[i]);
                if (a > m) m = a;
            }
            return m;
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

        function enqueueUpload(samples, sr, gateThreshold) {
            uploadQueue.push({ samples, sr, gateThreshold });
            if (!isUploading) {
                processUploadQueue();
            }
        }

        async function processUploadQueue() {
            isUploading = true;
            while (uploadQueue.length > 0) {
                const job = uploadQueue.shift();
                await sendAudioChunk(job.samples, job.sr, job.gateThreshold);
            }
            isUploading = false;
        }

        async function sendAudioChunk(samples, sr, gateThreshold) {
            const wavBlob = encodeWAV(samples, sr);
            const formData = new FormData();
            formData.append("audio_file", wavBlob, "chunk.wav");
            formData.append("gate_threshold", gateThreshold.toString());

            try {
                const t0 = performance.now();
                const res = await fetch("/api/predict_audio", { method: "POST", body: formData });
                const data = await res.json();
                const rtt = Math.round(performance.now() - t0);
                latencyTag.innerText = `${rtt} ms`;

                if (data.detected_keys && data.detected_keys.length > 0) {
                    for (const k of data.detected_keys) {
                        accumulatedKeys += (k === "space" ? " " : k);
                    }
                    rawKeysEl.innerText = accumulatedKeys;

                    if (data.decoded_text) {
                        accumulatedText += (accumulatedText && !accumulatedText.endsWith(" ") ? " " : "") + data.decoded_text;
                        decodedWordEl.innerText = accumulatedText;
                    }
                    if (data.confidences && data.confidences.length > 0) {
                        const avgConf = Math.round(data.confidences.reduce((a,b)=>a+b, 0) / data.confidences.length * 100);
                        confTag.innerText = `Conf: ${avgConf}%`;
                    }
                }

                updateShieldBadge(data.shield_active);
            } catch (err) {
                console.error("Inference request failed", err);
            }
        }

        function drawWaveform(samples) {
            canvasCtx.fillStyle = "#000000";
            canvasCtx.fillRect(0, 0, canvas.width, canvas.height);
            canvasCtx.lineWidth = 2;
            canvasCtx.strokeStyle = isCapturingBurst ? "#3fb950" : "#58a6ff";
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
            accumulatedKeys = "";
            accumulatedText = "";
            rawKeysEl.innerText = "_";
            decodedWordEl.innerText = "[Waiting for typing...]";
            confTag.innerText = "";
            latencyTag.innerText = "";
        }
    </script>
</body>
</html>
"""


def _process_audio_sync(audio_bytes: bytes, gate_threshold: float) -> dict:
    """Synchronous DSP + PyTorch CNN inference run inside threadpool."""
    audio, sr = sf.read(io.BytesIO(audio_bytes))

    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)

    # Normalize mobile hardware sample rates (e.g., 48000 Hz on iOS/Android) to 44100 Hz
    if sr != SAMPLE_RATE and len(audio) > 0:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
        sr = SAMPLE_RATE

    min_peak = max(0.0015, gate_threshold * 0.85)
    chunk_peak = float(np.max(np.abs(audio))) if len(audio) > 0 else 0.0
    if chunk_peak < min_peak:
        return {"detected_keys": [], "confidences": [], "decoded_text": "", "shield_active": shield.is_active}

    # Detect onsets; if burst is very short around a single spike, fall back to peak index
    onsets = detect_onsets(audio, sr=sr, min_delta=0.05)
    if not onsets:
        onsets = [int(np.argmax(np.abs(audio)))]

    detected_keys = []
    confidences = []
    probs_list = []

    for onset_sample in onsets:
        slice_data = extract_click_slice(audio, onset_sample, sr=sr)

        if not is_valid_keystroke_click(slice_data, sr=sr, min_peak=min_peak):
            continue

        spec = compute_melspectrogram(slice_data, sr=sr)
        probs = predictor.predict_probs(spec)
        idx = int(np.argmax(probs))
        char = CLASSES[idx]
        conf = float(probs[idx])

        if conf < MIN_CONFIDENCE_THRESHOLD:
            continue

        detected_keys.append(char)
        confidences.append(round(conf, 3))
        probs_list.append(probs)

    decoded_text = ""
    if detected_keys:
        decoded_text = decoder.decode_word(probs_list, CLASSES)

    return {
        "detected_keys": detected_keys,
        "confidences": confidences,
        "decoded_text": decoded_text,
        "shield_active": shield.is_active,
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
    if shield.is_active:
        shield.stop()
    else:
        shield.start(mode="pink_noise", volume=0.25)
    return JSONResponse({"shield_active": shield.is_active})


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
    print("🚀  ACOUSTIC KEYSTROKE SERVER (LOW-LATENCY STREAMING)")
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
