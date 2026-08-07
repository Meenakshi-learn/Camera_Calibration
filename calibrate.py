#!/usr/bin/env python3
"""
calibrate.py

Generates lens-shading gain maps (gain_r.npy, gain_g.npy, gain_b.npy) and
white-balance gains (wb_config.json) from one or more flat-field captures
of an evenly-lit white/gray surface.

Usage:
    python3 calibrate.py --input flatfield.jpg
    python3 calibrate.py --input "captures/flat_*.png"   # averages multiple frames
    python3 calibrate.py --input flatfield.jpg --output-dir gain_maps --wb-config wb_config.json
"""

# =============================================================================
# SECTION 1: IMPORTS
# =============================================================================
import argparse
import glob
import json
import os

import cv2
import numpy as np


# =============================================================================
# SECTION 2: CONFIG / TUNABLE CONSTANTS
# =============================================================================
SMOOTH_GRID_SIZE = (40, 24)
GAIN_CLIP_MIN = 0.3
GAIN_CLIP_MAX = 3.0
CENTER_PATCH_FRACTION = 0.10


# =============================================================================
# SECTION 3: FRAME LOADING / AVERAGING
# =============================================================================
def load_and_average(input_pattern):
    paths = sorted(glob.glob(input_pattern))
    if not paths:
        if os.path.exists(input_pattern):
            paths = [input_pattern]
        else:
            raise FileNotFoundError(f"No files matched: {input_pattern}")

    print(f"[calibrate] Averaging {len(paths)} frame(s):")
    for p in paths:
        print(f"    - {p}")

    accum = None
    for p in paths:
        frame = cv2.imread(p, cv2.IMREAD_COLOR)
        if frame is None:
            print(f"    ! Skipping unreadable file: {p}")
            continue
        frame = frame.astype(np.float32)
        accum = frame if accum is None else accum + frame

    if accum is None:
        raise RuntimeError("No valid flat-field frames could be loaded.")

    return accum / len(paths)


# =============================================================================
# SECTION 4: DIAGNOSTICS (CENTER VS CORNERS)
# =============================================================================
def patch_means(frame, y0, y1, x0, x1):
    patch = frame[y0:y1, x0:x1]
    b, g, r = patch[:, :, 0].mean(), patch[:, :, 1].mean(), patch[:, :, 2].mean()
    return b, g, r


def print_diagnostics(frame, label):
    h, w = frame.shape[:2]
    cy, cx = h // 2, w // 2
    s = 60

    regions = {
        "center": (cy - s, cy + s, cx - s, cx + s),
        "top-left": (0, 120, 0, 120),
        "top-right": (0, 120, w - 120, w),
        "bottom-left": (h - 120, h, 0, 120),
        "bottom-right": (h - 120, h, w - 120, w),
    }

    print(f"\n[calibrate] --- {label} ---")
    for name, (y0, y1, x0, x1) in regions.items():
        b, g, r = patch_means(frame, y0, y1, x0, x1)
        print(f"    {name:12s} B={b:6.1f} G={g:6.1f} R={r:6.1f}   R/G={r/g:.2f}  B/G={b/g:.2f}")


# =============================================================================
# SECTION 5: LENS SHADING GAIN MAP GENERATION
# =============================================================================
def build_smooth_channel_model(channel, grid_size):
    h, w = channel.shape[:2]
    small = cv2.resize(channel, grid_size, interpolation=cv2.INTER_AREA)
    smooth = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return smooth


def build_gain_map(smooth_channel, center_patch_fraction):
    h, w = smooth_channel.shape[:2]
    ph = int(h * center_patch_fraction / 2)
    pw = int(w * center_patch_fraction / 2)
    cy, cx = h // 2, w // 2

    reference = smooth_channel[cy - ph:cy + ph, cx - pw:cx + pw].mean()

    gain_map = reference / np.clip(smooth_channel, 1.0, None)
    gain_map = np.clip(gain_map, GAIN_CLIP_MIN, GAIN_CLIP_MAX)
    return gain_map.astype(np.float32)


def compute_lens_shading_maps(frame):
    b, g, r = cv2.split(frame)

    smooth_b = build_smooth_channel_model(b, SMOOTH_GRID_SIZE)
    smooth_g = build_smooth_channel_model(g, SMOOTH_GRID_SIZE)
    smooth_r = build_smooth_channel_model(r, SMOOTH_GRID_SIZE)

    gain_b = build_gain_map(smooth_b, CENTER_PATCH_FRACTION)
    gain_g = build_gain_map(smooth_g, CENTER_PATCH_FRACTION)
    gain_r = build_gain_map(smooth_r, CENTER_PATCH_FRACTION)

    return gain_b, gain_g, gain_r


def apply_shading(frame, gain_b, gain_g, gain_r):
    b, g, r = cv2.split(frame)
    b = b * gain_b
    g = g * gain_g
    r = r * gain_r
    corrected = cv2.merge([b, g, r])
    return np.clip(corrected, 0, 255)


# =============================================================================
# SECTION 6: WHITE BALANCE GAIN COMPUTATION (GRAY WORLD ON CORRECTED FRAME)
# =============================================================================
def compute_white_balance(corrected_frame):
    b_mean = corrected_frame[:, :, 0].mean()
    g_mean = corrected_frame[:, :, 1].mean()
    r_mean = corrected_frame[:, :, 2].mean()

    target = (b_mean + g_mean + r_mean) / 3.0

    red_gain = target / r_mean
    green_gain = target / g_mean
    blue_gain = target / b_mean

    return red_gain, green_gain, blue_gain


# =============================================================================
# SECTION 7: SAVE OUTPUTS
# =============================================================================
def save_gain_maps(output_dir, gain_b, gain_g, gain_r):
    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, "gain_b.npy"), gain_b)
    np.save(os.path.join(output_dir, "gain_g.npy"), gain_g)
    np.save(os.path.join(output_dir, "gain_r.npy"), gain_r)
    print(f"[calibrate] Saved gain_b.npy, gain_g.npy, gain_r.npy -> {output_dir}/")


def save_wb_config(wb_config_path, red_gain, green_gain, blue_gain):
    data = {
        "red_gain": round(float(red_gain), 4),
        "green_gain": round(float(green_gain), 4),
        "blue_gain": round(float(blue_gain), 4),
    }
    with open(wb_config_path, "w") as f:
        json.dump(data, f, indent=4)
    print(f"[calibrate] Saved white balance gains -> {wb_config_path}")
    print(f"    {json.dumps(data, indent=4)}")


# =============================================================================
# SECTION 8: MAIN
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Calibrate lens shading + white balance from a flat-field capture.")
    parser.add_argument("--input", required=True, help="Path or glob pattern to flat-field image(s).")
    parser.add_argument("--output-dir", default="gain_maps", help="Directory to save gain_*.npy maps.")
    parser.add_argument("--wb-config", default="wb_config.json", help="Path to save white balance config.")
    args = parser.parse_args()

    raw_frame = load_and_average(args.input)
    print_diagnostics(raw_frame, "BEFORE correction (raw flat-field)")

    gain_b, gain_g, gain_r = compute_lens_shading_maps(raw_frame)

    shading_corrected = apply_shading(raw_frame, gain_b, gain_g, gain_r)
    print_diagnostics(shading_corrected, "AFTER lens shading correction")

    red_gain, green_gain, blue_gain = compute_white_balance(shading_corrected)

    b, g, r = cv2.split(shading_corrected)
    b *= blue_gain
    g *= green_gain
    r *= red_gain
    fully_corrected = np.clip(cv2.merge([b, g, r]), 0, 255)
    print_diagnostics(fully_corrected, "AFTER lens shading + white balance (final)")

    save_gain_maps(args.output_dir, gain_b, gain_g, gain_r)
    save_wb_config(args.wb_config, red_gain, green_gain, blue_gain)

    print("\n[calibrate] Done. Drop these into your lens_shading_v2/ project folder")
    print("            and restart capture_preview.py to use the calibrated defaults.")


if __name__ == "__main__":
    main()
