#!/usr/bin/env python3
"""
capture_preview.py

Jetson Orin Nano + IMX219 (nvarguscamerasrc) live MJPEG preview server with
real-time, no-reload image pipeline controls (Lens Shading, White Balance,
Brightness, Contrast) exposed through a dark-themed browser UI.

Pipeline:
    Camera -> Lens Shading -> White Balance -> Color Correction
           -> Brightness/Contrast -> Browser MJPEG Preview

Run:
    python3 capture_preview.py
Then open:
    http://<jetson-ip>:5000/
"""

# =============================================================================
# SECTION 1: IMPORTS
# =============================================================================
import os
import json
import time
import threading
import fcntl
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, Response, request, jsonify, render_template_string


# =============================================================================
# SECTION 2: GLOBAL CONFIGURATION
# =============================================================================

# --- GStreamer capture pipeline (unchanged, as required) -------------------
GST_PIPELINE = (
    "nvarguscamerasrc "
    "sensor-id=0 "
    "sensor-mode=4 ! "
    "video/x-raw(memory:NVMM), "
    "width=1280, "
    "height=720, "
    "framerate=60/1 ! "
    "nvvidconv ! "
    "video/x-raw, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "appsink drop=1 sync=false"
)

# --- Paths -------------------------------------------------------------------
GAIN_MAP_DIR = "gain_maps"
WB_CONFIG_PATH = "wb_config.json"
CAPTURES_DIR = "captures"

# --- Default control values (used by sliders + Reset button) ---------------
DEFAULTS = {
    "lens_shading_strength": 1.0,   # 0.0 - 2.0
    "red_gain": 1.0,                # 0.5 - 2.5
    "green_gain": 1.0,              # 0.5 - 2.5
    "blue_gain": 1.0,               # 0.5 - 2.5
    "brightness": 0.0,              # -100 - 100  (beta, additive)
    "contrast": 1.0,                # 0.5 - 2.0   (alpha, multiplicative)
    "zoom": 10,                     # 0 - 78  (I2C motor position)
    "focus": 69,                    # 0 - 78  (I2C motor position)
}

# --- I2C motor bus configuration (UC350 zoom/focus lens module) ------------
I2C_BUS_PATH = "/dev/i2c-7"
MCU_ADDRESS = 0x0C
I2C_SLAVE_FORCE = 0x0706
MOTOR_ZOOM = 0
MOTOR_FOCUS = 1
MOTOR_MIN = 0
MOTOR_MAX = 78

# --- Shared brightness/contrast state (guarded by a lock) ------------------
params = dict(DEFAULTS)  # working copy; lens/wb live inside their own classes
params_lock = threading.Lock()


# =============================================================================
# SECTION 3: LENS SHADING CORRECTION
# =============================================================================
class LensShading:
    """
    Applies per-channel radial/vignette gain maps to correct lens shading.
    `strength` blends between no correction (0.0) and full correction (1.0+).
    """

    def __init__(self, gain_dir=GAIN_MAP_DIR):
        self.gain_dir = gain_dir
        self.gain_r = self._load_map("gain_r.npy")
        self.gain_g = self._load_map("gain_g.npy")
        self.gain_b = self._load_map("gain_b.npy")
        self.strength = DEFAULTS["lens_shading_strength"]
        self._lock = threading.Lock()

    def _load_map(self, filename):
        """Load a gain map .npy file if present; otherwise return None (no-op)."""
        path = os.path.join(self.gain_dir, filename)
        if os.path.exists(path):
            try:
                return np.load(path).astype(np.float32)
            except Exception as exc:
                print(f"[LensShading] Failed to load {path}: {exc}")
                return None
        print(f"[LensShading] Warning: {path} not found, skipping this channel.")
        return None

    def set_strength(self, value):
        """Thread-safe update of correction strength (called from /set_params)."""
        with self._lock:
            self.strength = float(value)

    def apply(self, frame):
        """Apply lens shading correction to a BGR uint8 frame."""
        if self.gain_r is None or self.gain_g is None or self.gain_b is None:
            return frame

        with self._lock:
            strength = self.strength

        if strength <= 0.0:
            return frame

        h, w = frame.shape[:2]

        # Resize gain maps to match current frame size if needed
        gr = self.gain_r if self.gain_r.shape[:2] == (h, w) else cv2.resize(self.gain_r, (w, h))
        gg = self.gain_g if self.gain_g.shape[:2] == (h, w) else cv2.resize(self.gain_g, (w, h))
        gb = self.gain_b if self.gain_b.shape[:2] == (h, w) else cv2.resize(self.gain_b, (w, h))

        # Blend between identity (1.0) and full gain map based on strength
        eff_r = 1.0 + strength * (gr - 1.0)
        eff_g = 1.0 + strength * (gg - 1.0)
        eff_b = 1.0 + strength * (gb - 1.0)

        b, g, r = cv2.split(frame.astype(np.float32))
        b *= eff_b
        g *= eff_g
        r *= eff_r

        out = cv2.merge([b, g, r])
        return np.clip(out, 0, 255).astype(np.uint8)


# =============================================================================
# SECTION 4: WHITE BALANCE
# =============================================================================
class WhiteBalance:
    """
    Simple per-channel gain white balance. Loads/saves defaults from
    wb_config.json if present; falls back to neutral 1.0 gains otherwise.
    """

    def __init__(self, config_path=WB_CONFIG_PATH):
        self.config_path = config_path
        loaded = self._load_config()
        self.red_gain = loaded.get("red_gain", DEFAULTS["red_gain"])
        self.green_gain = loaded.get("green_gain", DEFAULTS["green_gain"])
        self.blue_gain = loaded.get("blue_gain", DEFAULTS["blue_gain"])
        self._lock = threading.Lock()

    def _load_config(self):
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, "r") as f:
                    return json.load(f)
            except Exception as exc:
                print(f"[WhiteBalance] Failed to read {self.config_path}: {exc}")
        return {}

    def set_gains(self, r=None, g=None, b=None):
        """Thread-safe update of individual channel gains (called from /set_params)."""
        with self._lock:
            if r is not None:
                self.red_gain = float(r)
            if g is not None:
                self.green_gain = float(g)
            if b is not None:
                self.blue_gain = float(b)

    def apply(self, frame):
        """Apply white balance gains to a BGR uint8 frame."""
        with self._lock:
            r_gain, g_gain, b_gain = self.red_gain, self.green_gain, self.blue_gain

        b, g, r = cv2.split(frame.astype(np.float32))
        b *= b_gain
        g *= g_gain
        r *= r_gain

        out = cv2.merge([b, g, r])
        return np.clip(out, 0, 255).astype(np.uint8)


# =============================================================================
# SECTION 5: COLOR CORRECTION
# =============================================================================
class ColorCorrection:
    """
    Fixed 3x3 color correction matrix (CCM) applied in BGR order.
    Mirrors the behavior of the standalone color_correction.correct(frame)
    module, implemented here as a static method for the single-file build.
    """

    # Mild saturation / cross-talk correction matrix tuned for IMX219-like sensors.
    CCM_BGR = np.array(
        [
            [1.20, -0.15, -0.05],
            [-0.12, 1.20, -0.08],
            [-0.05, -0.10, 1.15],
        ],
        dtype=np.float32,
    )

    @staticmethod
    def correct(frame):
        """Apply the color correction matrix to a BGR uint8 frame."""
        corrected = cv2.transform(frame.astype(np.float32), ColorCorrection.CCM_BGR)
        return np.clip(corrected, 0, 255).astype(np.uint8)


# =============================================================================
# SECTION 6: LENS MOTOR CONTROL (I2C ZOOM / FOCUS)
# =============================================================================
class MotorController:
    """
    Drives the UC350 zoom/focus stepper motors over I2C. Both motors share
    a single MCU address, so all bus writes go through one lock to avoid
    interleaved reads/writes if two requests land at the same time.
    """

    def __init__(self, bus_path=I2C_BUS_PATH, mcu_address=MCU_ADDRESS):
        self.bus_path = bus_path
        self.mcu_address = mcu_address
        self._lock = threading.Lock()

        # Track last-commanded positions so the UI/reset can read them back
        # without needing a round trip to the hardware.
        self.zoom_value = int(DEFAULTS["zoom"])
        self.focus_value = int(DEFAULTS["focus"])

        # Push initial positions to the hardware at startup, matching the
        # defaults. If no lens module is attached, log and keep running so
        # the rest of the preview still works.
        self._write_motor(MOTOR_ZOOM, self.zoom_value)
        self._write_motor(MOTOR_FOCUS, self.focus_value)

    def _write_motor(self, motor_id, value):
        """Low-level I2C write: [motor_id, clamped_value]. Thread-safe."""
        value = max(MOTOR_MIN, min(MOTOR_MAX, int(value)))
        with self._lock:
            try:
                fd = os.open(self.bus_path, os.O_RDWR)
                try:
                    fcntl.ioctl(fd, I2C_SLAVE_FORCE, self.mcu_address)
                    os.write(fd, bytes([motor_id, value]))
                finally:
                    os.close(fd)
            except FileNotFoundError:
                print(f"[MotorController] {self.bus_path} not found — lens module not connected.")
            except OSError as exc:
                print(f"[MotorController] I2C write failed for motor {motor_id}: {exc}")
        return value

    def set_zoom(self, value):
        """Set an absolute zoom position (0-78) and remember it."""
        self.zoom_value = self._write_motor(MOTOR_ZOOM, value)
        return self.zoom_value

    def set_focus(self, value):
        """Set an absolute focus position (0-78) and remember it."""
        self.focus_value = self._write_motor(MOTOR_FOCUS, value)
        return self.focus_value

    def step_zoom(self, delta):
        """Nudge zoom by +/-delta, clamped to valid range. Used by +/- buttons."""
        return self.set_zoom(self.zoom_value + delta)

    def step_focus(self, delta):
        """Nudge focus by +/-delta, clamped to valid range. Used by +/- buttons."""
        return self.set_focus(self.focus_value + delta)


# =============================================================================
# SECTION 7: IMAGE PROCESSING PIPELINE (INSTANCES + PIPELINE FUNCTION)
# =============================================================================
lens_shading = LensShading()
white_balance = WhiteBalance()
motor_controller = MotorController()


def process_frame(frame):
    """
    Full per-frame pipeline:
    Lens Shading -> White Balance -> Color Correction -> Brightness/Contrast
    Reads the latest slider values on every frame so changes apply immediately.
    """
    frame = lens_shading.apply(frame)
    frame = white_balance.apply(frame)
    frame = ColorCorrection.correct(frame)

    with params_lock:
        brightness = params["brightness"]
        contrast = params["contrast"]

    # alpha = contrast (gain), beta = brightness (offset)
    frame = cv2.convertScaleAbs(frame, alpha=contrast, beta=brightness)
    return frame


# =============================================================================
# SECTION 8: CAMERA CAPTURE THREAD
# =============================================================================
class Camera:
    """
    Owns the GStreamer VideoCapture, runs a background thread that
    continuously grabs + processes frames, and tracks live FPS.
    """

    def __init__(self, pipeline):
        self.cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        if not self.cap.isOpened():
            raise RuntimeError(
                "Failed to open camera via GStreamer pipeline. "
                "Check that nvarguscamerasrc / the IMX219 sensor is available."
            )

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720

        self._frame = None
        self._lock = threading.Lock()
        self._running = False
        self._thread = None
        self.fps = 0.0

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._update_loop, daemon=True)
        self._thread.start()

    def _update_loop(self):
        frame_count = 0
        window_start = time.time()

        while self._running:
            ret, raw_frame = self.cap.read()
            if not ret or raw_frame is None:
                continue

            processed = process_frame(raw_frame)

            with self._lock:
                self._frame = processed

            # --- FPS accounting (1-second sliding window) ---
            frame_count += 1
            now = time.time()
            elapsed = now - window_start
            if elapsed >= 1.0:
                self.fps = frame_count / elapsed
                frame_count = 0
                window_start = now

    def get_frame(self):
        """Thread-safe copy of the most recent processed frame."""
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.cap.release()


camera = Camera(GST_PIPELINE)


# =============================================================================
# SECTION 9: FLASK APPLICATION SETUP
# =============================================================================
app = Flask(__name__)


def generate_mjpeg():
    """Generator yielding multipart JPEG frames for the /video_feed endpoint."""
    while True:
        frame = camera.get_frame()
        if frame is None:
            time.sleep(0.01)
            continue

        ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            continue

        frame_bytes = buffer.tobytes()
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )


# =============================================================================
# SECTION 10: HTML / CSS / JS (DARK THEME UI)
# =============================================================================
HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>IMX219 Live ISP Preview</title>
<style>
    :root {
        --bg: #0d0f12;
        --panel: #16181d;
        --panel-alt: #1c1f26;
        --border: #2a2e37;
        --accent: #00d4ff;
        --accent-dim: #0891b2;
        --text: #e6e8eb;
        --text-dim: #8b93a1;
        --success: #22c55e;
    }
    * { box-sizing: border-box; }
    body {
        margin: 0;
        background: var(--bg);
        color: var(--text);
        font-family: "Segoe UI", Roboto, -apple-system, sans-serif;
        min-height: 100vh;
    }
    header {
        padding: 18px 28px;
        border-bottom: 1px solid var(--border);
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    header h1 {
        font-size: 18px;
        font-weight: 600;
        margin: 0;
        letter-spacing: 0.5px;
        color: var(--accent);
    }
    header .subtitle {
        color: var(--text-dim);
        font-size: 12px;
        margin-top: 4px;
    }
    .container {
        max-width: 1100px;
        margin: 0 auto;
        padding: 24px;
    }
    .video-wrap {
        position: relative;
        background: #000;
        border: 1px solid var(--border);
        border-radius: 10px;
        overflow: hidden;
        box-shadow: 0 8px 24px rgba(0,0,0,0.4);
    }
    .video-wrap img {
        display: block;
        width: 100%;
        height: auto;
    }
    .overlay-stats {
        position: absolute;
        top: 12px;
        right: 12px;
        background: rgba(13,15,18,0.75);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 8px 14px;
        font-size: 13px;
        color: var(--accent);
        font-variant-numeric: tabular-nums;
        backdrop-filter: blur(4px);
        text-align: right;
        line-height: 1.5;
    }
    .overlay-stats span.label {
        color: var(--text-dim);
        margin-right: 6px;
    }
    .panel {
        margin-top: 24px;
        background: var(--panel);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 20px 24px;
    }
    .panel h2 {
        font-size: 14px;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: var(--text-dim);
        margin: 0 0 18px 0;
        font-weight: 600;
    }
    .controls-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 20px 32px;
    }
    @media (max-width: 700px) {
        .controls-grid { grid-template-columns: 1fr; }
    }
    .control {
        display: flex;
        flex-direction: column;
        gap: 6px;
    }
    .control-label {
        display: flex;
        justify-content: space-between;
        font-size: 13px;
        color: var(--text);
    }
    .control-label .value {
        color: var(--accent);
        font-variant-numeric: tabular-nums;
        font-weight: 600;
    }
    input[type="range"] {
        -webkit-appearance: none;
        width: 100%;
        height: 4px;
        border-radius: 2px;
        background: var(--border);
        outline: none;
    }
    input[type="range"]::-webkit-slider-thumb {
        -webkit-appearance: none;
        width: 16px;
        height: 16px;
        border-radius: 50%;
        background: var(--accent);
        cursor: pointer;
        border: 2px solid #06202b;
        transition: transform 0.1s ease;
    }
    input[type="range"]::-webkit-slider-thumb:hover { transform: scale(1.15); }
    input[type="range"]::-moz-range-thumb {
        width: 16px;
        height: 16px;
        border-radius: 50%;
        background: var(--accent);
        cursor: pointer;
        border: 2px solid #06202b;
    }
    .stepper-row {
        display: flex;
        gap: 8px;
        margin-top: 2px;
    }
    .stepper-btn {
        flex: 1;
        background: var(--panel-alt);
        color: var(--accent);
        border: 1px solid var(--border);
        border-radius: 6px;
        padding: 6px 0;
        font-size: 16px;
        font-weight: 700;
        cursor: pointer;
        line-height: 1;
    }
    .stepper-btn:hover { background: #22262f; }
    .stepper-btn:active { transform: scale(0.95); }
    .actions {
        margin-top: 24px;
        display: flex;
        gap: 14px;
        flex-wrap: wrap;
        align-items: center;
    }
    button {
        border: none;
        border-radius: 8px;
        padding: 11px 22px;
        font-size: 13px;
        font-weight: 600;
        cursor: pointer;
        letter-spacing: 0.3px;
        transition: opacity 0.15s ease, transform 0.1s ease;
    }
    button:active { transform: scale(0.97); }
    #captureBtn {
        background: var(--accent);
        color: #06202b;
    }
    #captureBtn:hover { opacity: 0.88; }
    #resetBtn {
        background: var(--panel-alt);
        color: var(--text);
        border: 1px solid var(--border);
    }
    #resetBtn:hover { background: #22262f; }
    #toast {
        font-size: 13px;
        color: var(--success);
        opacity: 0;
        transition: opacity 0.3s ease;
    }
    #toast.show { opacity: 1; }
    footer {
        text-align: center;
        color: var(--text-dim);
        font-size: 11px;
        padding: 24px;
    }
</style>
</head>
<body>

<header>
    <div>
        <h1>IMX219 LIVE ISP PREVIEW</h1>
        <div class="subtitle">Jetson Orin Nano &middot; nvarguscamerasrc &middot; Flask MJPEG</div>
    </div>
</header>

<div class="container">

    <div class="video-wrap">
        <img src="/video_feed" alt="Live preview">
        <div class="overlay-stats">
            <div><span class="label">FPS</span><span id="fpsValue">--</span></div>
            <div><span class="label">RES</span><span id="resValue">{{ width }}x{{ height }}</span></div>
        </div>
    </div>

    <div class="panel">
        <h2>Image Pipeline Controls</h2>
        <div class="controls-grid">

            <div class="control">
                <div class="control-label">
                    <span>Lens Shading Strength</span>
                    <span class="value" id="val_lens_shading_strength">1.00</span>
                </div>
                <input type="range" id="lens_shading_strength" min="0" max="2" step="0.05" value="1.0">
            </div>

            <div class="control">
                <div class="control-label">
                    <span>Red Gain</span>
                    <span class="value" id="val_red_gain">1.00</span>
                </div>
                <input type="range" id="red_gain" min="0.5" max="2.5" step="0.05" value="1.0">
            </div>

            <div class="control">
                <div class="control-label">
                    <span>Green Gain</span>
                    <span class="value" id="val_green_gain">1.00</span>
                </div>
                <input type="range" id="green_gain" min="0.5" max="2.5" step="0.05" value="1.0">
            </div>

            <div class="control">
                <div class="control-label">
                    <span>Blue Gain</span>
                    <span class="value" id="val_blue_gain">1.00</span>
                </div>
                <input type="range" id="blue_gain" min="0.5" max="2.5" step="0.05" value="1.0">
            </div>

            <div class="control">
                <div class="control-label">
                    <span>Brightness</span>
                    <span class="value" id="val_brightness">0</span>
                </div>
                <input type="range" id="brightness" min="-100" max="100" step="1" value="0">
            </div>

            <div class="control">
                <div class="control-label">
                    <span>Contrast</span>
                    <span class="value" id="val_contrast">1.00</span>
                </div>
                <input type="range" id="contrast" min="0.5" max="2.0" step="0.05" value="1.0">
            </div>

        </div>
    </div>

    <div class="panel">
        <h2>Lens Motor Controls</h2>
        <div class="controls-grid">

            <div class="control">
                <div class="control-label">
                    <span>Zoom</span>
                    <span class="value" id="val_zoom">10</span>
                </div>
                <input type="range" id="zoom" min="0" max="78" step="1" value="10">
                <div class="stepper-row">
                    <button class="stepper-btn" onclick="stepMotor('zoom', -1)">&minus;</button>
                    <button class="stepper-btn" onclick="stepMotor('zoom', 1)">&plus;</button>
                </div>
            </div>

            <div class="control">
                <div class="control-label">
                    <span>Focus</span>
                    <span class="value" id="val_focus">69</span>
                </div>
                <input type="range" id="focus" min="0" max="78" step="1" value="69">
                <div class="stepper-row">
                    <button class="stepper-btn" onclick="stepMotor('focus', -1)">&minus;</button>
                    <button class="stepper-btn" onclick="stepMotor('focus', 1)">&plus;</button>
                </div>
            </div>

        </div>

        <div class="actions">
            <button id="captureBtn">Capture Frame</button>
            <button id="resetBtn">Reset to Defaults</button>
            <span id="toast"></span>
        </div>
    </div>
</div>

<footer>capture_preview.py &middot; single-file Flask + OpenCV ISP demo</footer>

<script>
    // ---- Slider definitions and default values --------------------------
    const SLIDER_IDS = [
        "lens_shading_strength", "red_gain", "green_gain",
        "blue_gain", "brightness", "contrast",
        "zoom", "focus"
    ];

    // Sliders whose value should display as a whole number, not 2 decimals
    const INTEGER_IDS = ["brightness", "zoom", "focus"];

    const DEFAULTS = {
        lens_shading_strength: 1.0,
        red_gain: 1.0,
        green_gain: 1.0,
        blue_gain: 1.0,
        brightness: 0,
        contrast: 1.0,
        zoom: 10,
        focus: 69
    };

    function formatValue(id, value) {
        if (INTEGER_IDS.includes(id)) return Math.round(value).toString();
        return parseFloat(value).toFixed(2);
    }

    function updateLabel(id, value) {
        document.getElementById("val_" + id).textContent = formatValue(id, value);
    }

    // ---- Send current value of a single slider to the server ------------
    function sendParam(id, value) {
        const payload = {};
        payload[id] = parseFloat(value);
        fetch("/set_params", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
        }).catch(err => console.error("set_params failed:", err));
    }

    // ---- Wire up all sliders for live updates ----------------------------
    SLIDER_IDS.forEach(id => {
        const el = document.getElementById(id);
        el.addEventListener("input", () => {
            updateLabel(id, el.value);
            sendParam(id, el.value);
        });
    });

    // ---- Reset button ------------------------------------------------------
    document.getElementById("resetBtn").addEventListener("click", () => {
        fetch("/reset", { method: "POST" })
            .then(res => res.json())
            .then(data => {
                SLIDER_IDS.forEach(id => {
                    const el = document.getElementById(id);
                    el.value = data[id];
                    updateLabel(id, data[id]);
                });
                showToast("Reset to defaults");
            })
            .catch(err => console.error("reset failed:", err));
    });

    // ---- Capture button ------------------------------------------------------
    document.getElementById("captureBtn").addEventListener("click", () => {
        fetch("/capture", { method: "POST" })
            .then(res => res.json())
            .then(data => {
                if (data.status === "ok") {
                    showToast("Saved: " + data.filename);
                } else {
                    showToast("Capture failed");
                }
            })
            .catch(err => console.error("capture failed:", err));
    });

    // ---- Zoom/Focus +/- stepper buttons ------------------------------------
    // Nudges the corresponding slider by 1 step, updates its label, and
    // sends the new value the same way a manual drag would.
    function stepMotor(id, delta) {
        const el = document.getElementById(id);
        const min = parseInt(el.min, 10);
        const max = parseInt(el.max, 10);
        const next = Math.max(min, Math.min(max, parseInt(el.value, 10) + delta));
        el.value = next;
        updateLabel(id, next);
        sendParam(id, next);
    }

    function showToast(message) {
        const toast = document.getElementById("toast");
        toast.textContent = message;
        toast.classList.add("show");
        setTimeout(() => toast.classList.remove("show"), 2200);
    }

    // ---- Poll FPS / resolution every second -------------------------------
    function pollStats() {
        fetch("/stats")
            .then(res => res.json())
            .then(data => {
                document.getElementById("fpsValue").textContent = data.fps.toFixed(1);
                document.getElementById("resValue").textContent = data.width + "x" + data.height;
            })
            .catch(err => console.error("stats poll failed:", err));
    }
    setInterval(pollStats, 1000);
    pollStats();
</script>

</body>
</html>
"""


# =============================================================================
# SECTION 11: FLASK ROUTES
# =============================================================================
@app.route("/")
def index():
    """Serve the main dark-theme control UI."""
    return render_template_string(HTML_PAGE, width=camera.width, height=camera.height)


@app.route("/video_feed")
def video_feed():
    """MJPEG multipart stream of processed frames."""
    return Response(
        generate_mjpeg(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/set_params", methods=["POST"])
def set_params():
    """
    Receive one or more updated slider values as JSON and apply them
    immediately to the live pipeline objects. Affects the very next frame.
    """
    data = request.get_json(force=True, silent=True) or {}

    if "lens_shading_strength" in data:
        lens_shading.set_strength(data["lens_shading_strength"])

    wb_kwargs = {}
    if "red_gain" in data:
        wb_kwargs["r"] = data["red_gain"]
    if "green_gain" in data:
        wb_kwargs["g"] = data["green_gain"]
    if "blue_gain" in data:
        wb_kwargs["b"] = data["blue_gain"]
    if wb_kwargs:
        white_balance.set_gains(**wb_kwargs)

    with params_lock:
        if "brightness" in data:
            params["brightness"] = float(data["brightness"])
        if "contrast" in data:
            params["contrast"] = float(data["contrast"])

    # Motor moves happen outside params_lock — they hit the I2C bus, not the
    # in-memory image params, and MotorController has its own lock.
    if "zoom" in data:
        motor_controller.set_zoom(data["zoom"])
    if "focus" in data:
        motor_controller.set_focus(data["focus"])

    return jsonify({"status": "ok"})


@app.route("/reset", methods=["POST"])
def reset_params():
    """Restore all controls to their default values and return them."""
    lens_shading.set_strength(DEFAULTS["lens_shading_strength"])
    white_balance.set_gains(
        r=DEFAULTS["red_gain"],
        g=DEFAULTS["green_gain"],
        b=DEFAULTS["blue_gain"],
    )
    with params_lock:
        params["brightness"] = DEFAULTS["brightness"]
        params["contrast"] = DEFAULTS["contrast"]

    motor_controller.set_zoom(DEFAULTS["zoom"])
    motor_controller.set_focus(DEFAULTS["focus"])

    return jsonify(DEFAULTS)


@app.route("/capture", methods=["POST"])
def capture():
    """Save the most recent processed frame to captures/image_<timestamp>.png."""
    frame = camera.get_frame()
    if frame is None:
        return jsonify({"status": "error", "message": "No frame available"}), 503

    os.makedirs(CAPTURES_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"image_{timestamp}.png"
    filepath = os.path.join(CAPTURES_DIR, filename)
    cv2.imwrite(filepath, frame)

    return jsonify({"status": "ok", "filename": filename})


@app.route("/stats")
def stats():
    """Return live FPS and resolution for the top-right overlay."""
    return jsonify({
        "fps": round(camera.fps, 1),
        "width": camera.width,
        "height": camera.height,
    })


# =============================================================================
# SECTION 12: MAIN ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    os.makedirs(CAPTURES_DIR, exist_ok=True)
    try:
        camera.start()
        app.run(host="0.0.0.0", port=5000, threaded=True, debug=False)
    finally:
        camera.stop()
