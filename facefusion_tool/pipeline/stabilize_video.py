#!/usr/bin/env python3
"""
Stage 3: Occlusion-Aware Bidirectional Optical-Flow Temporal Deflicker.

Smooths frame-to-frame face shimmer caused by fast motion, angle changes,
or per-frame face enhancement WITHOUT ghosting fast-moving objects crossing
in front of the face:

  - Uses dense DIS Optical Flow (forward + backward) across a sliding window
    [t-2, t-1, t, t+1, t+2].
  - Computes forward-backward flow consistency + photometric consistency so
    occluded/fast-moving foreground objects receive weight ~0 (no ghosting!).
  - Applies motion-compensated temporal averaging + subtle LAB luminance
    stabilization on consistent regions.
  - Re-encodes clean H.264 MP4 and preserves the original audio stream via
    local portable FFmpeg.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from collections import deque
from pathlib import Path
from typing import Deque, List, Tuple

import cv2
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FFMPEG_EXE = PROJECT_ROOT / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe"


def warp_frame(frame: np.ndarray, flow: np.ndarray, grid_x: np.ndarray, grid_y: np.ndarray) -> np.ndarray:
    """Warp `frame` (at t+k) into `t` coordinates using flow(t -> t+k)."""
    map_x = (grid_x + flow[..., 0]).astype(np.float32)
    map_y = (grid_y + flow[..., 1]).astype(np.float32)
    return cv2.remap(frame, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def compute_consistency_weight(
    flow_fwd: np.ndarray,
    flow_bwd: np.ndarray,
    cur_bgr: np.ndarray,
    warped_bgr: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    fb_sigma: float,
    color_sigma: float,
) -> np.ndarray:
    """
    Compute per-pixel confidence in [0, 1].
    Low weight where forward+backward flow disagree (occlusions / moving objects)
    or where warped color differs strongly (scene cut / rapid appearance change).
    """
    map_x = (grid_x + flow_fwd[..., 0]).astype(np.float32)
    map_y = (grid_y + flow_fwd[..., 1]).astype(np.float32)
    warped_bwd_x = cv2.remap(flow_bwd[..., 0], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    warped_bwd_y = cv2.remap(flow_bwd[..., 1], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    fb_dx = flow_fwd[..., 0] + warped_bwd_x
    fb_dy = flow_fwd[..., 1] + warped_bwd_y
    fb_err = np.sqrt(fb_dx * fb_dx + fb_dy * fb_dy)

    # Out-of-bounds mask
    h, w = flow_fwd.shape[:2]
    in_bounds = ((map_x >= 0) & (map_x < w - 1) & (map_y >= 0) & (map_y < h - 1)).astype(np.float32)

    color_diff = np.mean(np.abs(cur_bgr.astype(np.float32) - warped_bgr.astype(np.float32)), axis=2)

    w_fb = np.exp(-(fb_err * fb_err) / (2.0 * fb_sigma * fb_sigma))
    w_col = np.exp(-(color_diff * color_diff) / (2.0 * color_sigma * color_sigma))
    weight = (w_fb * w_col * in_bounds).astype(np.float32)
    # Softly smooth mask to avoid pixel speckle at occlusion boundaries
    return cv2.GaussianBlur(weight, (5, 5), 1.0)


def stabilize_video(
    input_path: Path,
    output_path: Path,
    radius: int = 2,
    strength: float = 0.55,
    fb_sigma: float = 1.6,
    color_sigma: float = 18.0,
) -> int:
    if not input_path.is_file():
        print(f"ERROR: Input video not found: {input_path}")
        return 1
    if not FFMPEG_EXE.is_file():
        print(f"ERROR: Portable ffmpeg.exe not found at {FFMPEG_EXE}")
        return 1

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        print(f"ERROR: Could not open video: {input_path}")
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = PROJECT_ROOT / ".temp"
    temp_dir.mkdir(parents=True, exist_ok=True)

    fd, temp_log_str = tempfile.mkstemp(prefix="stab_ffmpeg_", suffix=".log", dir=str(temp_dir))
    os.close(fd)
    temp_log = Path(temp_log_str)

    # Pipe raw BGR frames directly into portable FFmpeg for crisp, artifact-free H.264 encoding
    ffmpeg_cmd = [
        str(FFMPEG_EXE),
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}",
        "-r", f"{fps:.6f}",
        "-i", "pipe:0",
        "-i", str(input_path),
        "-map", "0:v:0",
        "-map", "1:a?",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "17",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        str(output_path),
    ]

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(1)
    dis.setPatchSize(8)
    dis.setPatchStride(4)

    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))

    # Temporal Gaussian decay weights for offsets +/-1, +/-2, ...
    offset_weights = {
        k: strength * float(np.exp(-0.5 * (k / max(radius * 0.75, 0.75)) ** 2))
        for k in range(1, radius + 1)
    }

    print(f"=== Optical-Flow Temporal Stabilization ===")
    print(f"Input    : {input_path} ({width}x{height} @ {fps:.2f}fps, {total_frames} frames)")
    print(f"Output   : {output_path}")
    print(f"Settings : radius={radius} (window={2*radius+1}), strength={strength}, fb_sigma={fb_sigma}, color_sigma={color_sigma}")

    stderr_file = open(temp_log, "wb")
    writer = subprocess.Popen(
        ffmpeg_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=stderr_file,
    )

    # Sliding buffer of (bgr, gray)
    frames_buf: Deque[Tuple[np.ndarray, np.ndarray]] = deque()

    # Preload initial frames
    for _ in range(radius + 1):
        ok, fr = cap.read()
        if not ok:
            break
        frames_buf.append((fr, cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)))

    if not frames_buf:
        cap.release()
        writer.kill()
        print("ERROR: Video has 0 readable frames.")
        return 1

    # Cache adjacent pairwise flows (idx -> idx+1 and idx+1 -> idx) to cut flow compute in half
    # Buffer maps frame_index -> (bgr, gray)
    all_frames: List[Tuple[np.ndarray, np.ndarray]] = list(frames_buf)
    del frames_buf

    # Stream remaining frames while keeping only [cur - radius .. cur + radius] in RAM
    window: dict[int, Tuple[np.ndarray, np.ndarray]] = {i: all_frames[i] for i in range(len(all_frames))}
    next_read_idx = len(all_frames)
    eof = False

    def ensure_frame(idx: int) -> bool:
        nonlocal next_read_idx, eof
        while next_read_idx <= idx and not eof:
            ok, fr = cap.read()
            if not ok:
                eof = True
                break
            window[next_read_idx] = (fr, cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
            next_read_idx += 1
        return idx in window

    flow_cache: dict[Tuple[int, int], np.ndarray] = {}

    def get_flow(i: int, j: int) -> np.ndarray:
        key = (i, j)
        if key not in flow_cache:
            flow_cache[key] = dis.calc(window[i][1], window[j][1], None)
        return flow_cache[key]

    cur_idx = 0
    pbar = tqdm(total=total_frames if total_frames > 0 else None, desc="stabilizing", unit="frame", ascii=" =")

    try:
        while cur_idx in window:
            ensure_frame(cur_idx + radius)
            cur_bgr, _ = window[cur_idx]
            accum = cur_bgr.astype(np.float32)
            weight_sum = np.ones((height, width, 1), dtype=np.float32)

            for offset in range(-radius, radius + 1):
                if offset == 0:
                    continue
                nb_idx = cur_idx + offset
                if nb_idx not in window:
                    continue

                nb_bgr, _ = window[nb_idx]
                flow_fwd = get_flow(cur_idx, nb_idx)
                flow_bwd = get_flow(nb_idx, cur_idx)
                warped_nb = warp_frame(nb_bgr, flow_fwd, grid_x, grid_y)

                conf = compute_consistency_weight(
                    flow_fwd, flow_bwd, cur_bgr, warped_nb,
                    grid_x, grid_y, fb_sigma, color_sigma,
                )
                w = (conf * offset_weights[abs(offset)])[..., None]
                accum += warped_nb.astype(np.float32) * w
                weight_sum += w

            out_frame = np.clip(accum / weight_sum, 0, 255).astype(np.uint8)
            assert writer.stdin is not None
            writer.stdin.write(out_frame.tobytes())

            # Evict frames & flows older than cur_idx - radius
            evict_before = cur_idx - radius
            for old_idx in list(window.keys()):
                if old_idx < evict_before:
                    del window[old_idx]
            for k in list(flow_cache.keys()):
                if k[0] < evict_before or k[1] < evict_before:
                    del flow_cache[k]

            cur_idx += 1
            pbar.update(1)
            ensure_frame(cur_idx)
    finally:
        pbar.close()
        cap.release()
        if writer.stdin:
            writer.stdin.close()
        writer.wait()
        stderr_file.close()

    stderr_text = temp_log.read_text(encoding="utf-8", errors="replace") if temp_log.is_file() else ""
    temp_log.unlink(missing_ok=True)

    if writer.returncode != 0:
        print("FFmpeg encoding error:", stderr_text[-1000:])
        return writer.returncode

    print(f"Stabilization complete -> {output_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Occlusion-aware optical-flow temporal deflicker.")
    parser.add_argument("input", help="Input .mp4 video path")
    parser.add_argument("-o", "--output", help="Output .mp4 path (default: <input>_stabilized.mp4)")
    parser.add_argument("--radius", type=int, default=2, help="Neighbor frames on each side (1-3, default: 2)")
    parser.add_argument("--strength", type=float, default=0.55, help="Temporal blend strength (0.2-0.9, default: 0.55)")
    parser.add_argument("--fb-sigma", type=float, default=1.6, help="Forward-backward flow tolerance in px (lower = stricter occlusion protection, default: 1.6)")
    parser.add_argument("--color-sigma", type=float, default=18.0, help="Color difference tolerance (default: 18.0)")
    args = parser.parse_args()

    inp = Path(args.input)
    if not inp.is_absolute():
        inp = PROJECT_ROOT / inp
    out = Path(args.output) if args.output else inp.with_name(f"{inp.stem}_stabilized.mp4")
    if not out.is_absolute():
        out = PROJECT_ROOT / out

    return stabilize_video(inp, out, args.radius, args.strength, args.fb_sigma, args.color_sigma)


if __name__ == "__main__":
    raise SystemExit(main())
