"""Mobile Web Server & Live Acoustic Keystroke Decoder.
Allows any smartphone (iPhone/Android) or laptop browser to act as the listening microphone,
stream audio to the machine learning backend, and decode typing in real time.
"""

import sys
import io
import socket
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import soundfile as sf
import uvicorn
from starlette.applications import Starlette
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route
from starlette.middleware.cors import CORSMiddleware

from src.signal_processing import (
    compute_melspectrogram,
    extract_click_slice,
    detect_onsets,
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


# --- HTML / JS Mobile Frontend ---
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
        .container { width: 100%; max-width: 480px; display: flex; flex-direction: column; gap: 16px; }
        
        header { text-align: center; margin-bottom: 8px; }
        h1 { font-size: 1.4rem; color: var(--text-bright); display: flex; align-items: center; justify-content: center; gap: 8px; }
        p.subtitle { font-size: 0.85rem; color: #8b949e; margin-top: 4px; }

        .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
        
        /* Visualizer */
        canvas { width: 100%; height: 60px; background: #000000; border-radius: 8px; margin-top: 8px; }

        /* Output display */
        .terminal { background: #05070a; border: 1px solid var(--border); border-radius: 8px; padding: 14px; min-height: 110px; font-family: monospace; font-size: 1.1rem; }
        .stream-title { font-size: 0.75rem; color: #8b949e; text-transform: uppercase; margin-bottom: 6px; }
        .raw-keys { color: var(--accent); font-weight: bold; letter-spacing: 2px; word-break: break-all; min-height: 28px; }
        .word-result { color: var(--success); font-size: 1.3rem; font-weight: bold; margin-top: 8px; border-top: 1px dashed var(--border); padding-top: 8px; word-break: break-word; }
        
        /* Buttons */
        .btn { width: 100%; padding: 14px; border: none; border-radius: 10px; font-size: 1rem; font-weight: bold; cursor: pointer; display: flex; align-items: center; justify-content: center; gap: 8px; transition: 0.2s; }
        .btn-start { background: var(--danger); color: white; }
        .btn-start.listening { background: var(--success); animation: pulse 2s infinite; }
        .btn-clear { background: var(--card); border: 1px solid var(--border); color: #8b949e; margin-top: 8px; padding: 8px; font-size: 0.85rem; }
        
        /* Shield status */
        .shield-banner { display: flex; align-items: center; justify-content: space-between; padding: 10px 14px; border-radius: 8px; background: rgba(88, 166, 255, 0.1); border: 1px solid var(--border); font-size: 0.85rem; }
        .shield-badge { font-weight: bold; padding: 4px 8px; border-radius: 6px; font-size: 0.75rem; }
        .shield-off { background: rgba(248, 81, 73, 0.2); color: var(--danger); }
        .shield-on { background: rgba(63, 185, 80, 0.2); color: var(--success); }

        @keyframes pulse {
            0% { box-shadow: 0 0 0 0 rgba(63, 185, 80, 0.6); }
            70% { box-shadow: 0 0 0 14px rgba(63, 185, 80, 0); }
            100% { box-shadow: 0 0 0 0 rgba(63, 185, 80, 0); }
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>📱 Keystroke Eavesdropper</h1>
            <p class="subtitle">Acoustic Side-Channel Decoder (Phone Mic)</p>
        </header>

        <div class="shield-banner">
            <span>Laptop Defense Status:</span>
            <span id="shield-status" class="shield-badge shield-off">SHIELD OFF</span>
        </div>

        <button id="toggle-btn" class="btn btn-start" onclick="toggleListening()">
            🎙️ Place Phone on Desk & Start
        </button>

        <div class="card">
            <div class="stream-title">Microphone Live Audio Stream</div>
            <canvas id="waveform"></canvas>
        </div>

        <div class="card">
            <div class="stream-title">Live Intercepted Keystrokes</div>
            <div class="terminal">
                <div class="stream-title">Raw Key Stream:</div>
                <div id="raw-keys" class="raw-keys">_</div>
                <div class="stream-title" style="margin-top: 10px;">Reconstructed Text:</div>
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
        let audioBuffer = [];
        const BUFFER_SAMPLE_RATE = 44100;
        const CHUNK_DURATION_SEC = 1.0; // send chunks every 1.0 second

        const canvas = document.getElementById('waveform');
        const canvasCtx = canvas.getContext('2d');
        const rawKeysEl = document.getElementById('raw-keys');
        const decodedWordEl = document.getElementById('decoded-word');
        const toggleBtn = document.getElementById('toggle-btn');
        const shieldStatusEl = document.getElementById('shield-status');

        let accumulatedKeys = "";

        async function toggleListening() {
            if (isListening) {
                stopListening();
            } else {
                await startListening();
            }
        }

        async function startListening() {
            try {
                // Request raw, un-suppressed microphone audio
                mediaStream = await navigator.mediaDevices.getUserMedia({
                    audio: {
                        echoCancellation: false,
                        noiseSuppression: false,
                        autoGainControl: false,
                        channelCount: 1
                    }
                });

                audioContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: BUFFER_SAMPLE_RATE });
                const source = audioContext.createMediaStreamSource(mediaStream);
                
                // ScriptProcessor to capture raw PCM
                processor = audioContext.createScriptProcessor(4096, 1, 1);
                
                processor.onaudioprocess = (e) => {
                    if (!isListening) return;
                    const inputData = e.inputBuffer.getChannelData(0);
                    audioBuffer.push(new Float32Array(inputData));

                    // Draw waveform
                    drawWaveform(inputData);

                    // Check if we accumulated ~1 second of audio
                    const totalSamples = audioBuffer.reduce((acc, chunk) => acc + chunk.length, 0);
                    if (totalSamples >= BUFFER_SAMPLE_RATE * CHUNK_DURATION_SEC) {
                        const merged = mergeBuffers(audioBuffer, totalSamples);
                        audioBuffer = [];
                        sendAudioChunk(merged);
                    }
                };

                source.connect(processor);
                processor.connect(audioContext.destination);

                isListening = true;
                toggleBtn.classList.add('listening');
                toggleBtn.innerHTML = "⏹️ Stop Eavesdropping";
            } catch (err) {
                alert("Microphone Access Error: " + err.message);
            }
        }

        function stopListening() {
            isListening = false;
            if (mediaStream) mediaStream.getTracks().forEach(t => t.stop());
            if (processor) processor.disconnect();
            if (audioContext) audioContext.close();
            toggleBtn.classList.remove('listening');
            toggleBtn.innerHTML = "🎙️ Place Phone on Desk & Start";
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

        // Encode Float32Array PCM to 16-bit Mono WAV in browser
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
            view.setUint16(20, 1, true); // PCM
            view.setUint16(22, 1, true); // Mono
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

        async function sendAudioChunk(samples) {
            const wavBlob = encodeWAV(samples, BUFFER_SAMPLE_RATE);
            const formData = new FormData();
            formData.append("audio_file", wavBlob, "chunk.wav");

            try {
                const res = await fetch("/api/predict_audio", { method: "POST", body: formData });
                const data = await res.json();
                
                if (data.detected_keys && data.detected_keys.length > 0) {
                    for (const k of data.detected_keys) {
                        accumulatedKeys += (k === "space" ? " " : k);
                    }
                    rawKeysEl.innerText = accumulatedKeys;
                    if (data.decoded_text) {
                        decodedWordEl.innerText = data.decoded_text;
                    }
                }

                // Update shield status
                if (data.shield_active) {
                    shieldStatusEl.className = "shield-badge shield-on";
                    shieldStatusEl.innerText = "SHIELD ACTIVE (JAMMED)";
                } else {
                    shieldStatusEl.className = "shield-badge shield-off";
                    shieldStatusEl.innerText = "SHIELD OFF";
                }
            } catch (err) {
                console.error("Inference request failed", err);
            }
        }

        function drawWaveform(samples) {
            canvasCtx.fillStyle = "#000000";
            canvasCtx.fillRect(0, 0, canvas.width, canvas.height);
            canvasCtx.lineWidth = 2;
            canvasCtx.strokeStyle = "#58a6ff";
            canvasCtx.beginPath();
            
            const sliceWidth = canvas.width / samples.length;
            let x = 0;
            for (let i = 0; i < samples.length; i += 8) {
                const v = samples[i] * 3.0;
                const y = (canvas.height / 2) + (v * canvas.height / 2);
                if (i === 0) canvasCtx.moveTo(x, y);
                else canvasCtx.lineTo(x, y);
                x += sliceWidth * 8;
            }
            canvasCtx.stroke();
        }

        function clearOutput() {
            accumulatedKeys = "";
            rawKeysEl.innerText = "_";
            decodedWordEl.innerText = "[Waiting for typing...]";
        }
    </script>
</body>
</html>
"""


async def handle_home(request):
    """Serves the mobile web page."""
    return HTMLResponse(HTML_PAGE)


async def handle_predict_audio(request):
    """Processes audio chunk uploaded from phone and returns predicted keystrokes."""
    form = await request.form()
    audio_field = form.get("audio_file")
    if not audio_field:
        return JSONResponse({"error": "No audio file uploaded"}, status_code=400)

    audio_bytes = await audio_field.read()
    audio, sr = sf.read(io.BytesIO(audio_bytes))

    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)

    # Detect keystroke click onsets
    onsets = detect_onsets(audio, sr=sr)
    detected_keys = []
    confidences = []
    probs_list = []

    for onset_sample in onsets:
        slice_data = extract_click_slice(audio, onset_sample, sr=sr)
        spec = compute_melspectrogram(slice_data, sr=sr)
        char, conf = predictor.predict_char(spec)
        probs = predictor.predict_probs(spec)

        detected_keys.append(char)
        confidences.append(round(conf, 3))
        probs_list.append(probs)

    decoded_text = ""
    if detected_keys:
        # Run language model decoder on the word sequence
        decoded_text = decoder.decode_word(probs_list, CLASSES)

    return JSONResponse({
        "detected_keys": detected_keys,
        "confidences": confidences,
        "decoded_text": decoded_text,
        "shield_active": shield.is_active
    })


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
    ip = get_local_ip()
    print("=" * 65)
    print("🚀  ACOUSTIC KEYSTROKE MOBILE SERVER RUNNING!")
    print("=" * 65)
    print(f"📱 Open this link on your phone (same Wi-Fi):")
    print(f"    👉 http://{ip}:{port}")
    print()
    print(f"💻 Or on your laptop browser:")
    print(f"    👉 http://localhost:{port}")
    print("=" * 65)
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")


if __name__ == "__main__":
    start_server(port=8000)
