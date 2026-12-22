#!/usr/bin/env python3
"""
Flexible, self-contained CLI for Tool 3: video_fx_tool (inside D:\\Deepreals).
100% local & offline video & still-image face accessories (3D landmark-tracked glasses with
xseg_3 occlusion masking, zero AI flicker) + temporal-smoothed hair recoloring.

Usage:
  .venv\\Scripts\\python.exe run_video_fx.py check
  .venv\\Scripts\\python.exe run_video_fx.py make-assets
  .venv\\Scripts\\python.exe run_video_fx.py apply --video test_clip_10s.mp4 --glasses round_black.png --tag glasses
  .venv\\Scripts\\python.exe run_video_fx.py apply --video test_clip_10s.mp4 --hair-color burgundy --hair-strength 0.6 --tag hair
  .venv\\Scripts\\python.exe run_video_fx.py apply --video test_clip_10s.mp4 --glasses aviator_dark.png --hair-color blonde --tag combo
  .venv\\Scripts\\python.exe run_video_fx.py apply --image photo.png --glasses round_gold.png
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import List, Optional

TOOL_ROOT = Path(__file__).resolve().parent
MODELS_DIR = TOOL_ROOT / "models"
VENV_PYTHON = TOOL_ROOT / ".venv" / "Scripts" / "python.exe"
DEEPREALS_ROOT = TOOL_ROOT.parent
INPUTS_DIR = DEEPREALS_ROOT / "inputs"
OUTPUTS_VIDEOS_DIR = DEEPREALS_ROOT / "outputs" / "videos"
OUTPUTS_IMAGES_DIR = DEEPREALS_ROOT / "outputs" / "images"
TOOL1_DIR = DEEPREALS_ROOT / "facefusion_tool"
FFMPEG_EXE = TOOL1_DIR / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe"


def _preload_local_cuda_dlls() -> None:
    """Register Tool 3's local .venv NVIDIA CUDA 13 / cuDNN 9 DLL directories before importing onnxruntime."""
    nvidia_root = TOOL_ROOT / ".venv" / "Lib" / "site-packages" / "nvidia"
    if not nvidia_root.is_dir():
        return
    dll_dirs = sorted({str(dll.parent) for dll in nvidia_root.rglob("*.dll")})
    for d in dll_dirs:
        try:
            os.add_dll_directory(d)
        except Exception:
            pass
    if dll_dirs:
        os.environ["PATH"] = os.pathsep.join(dll_dirs) + os.pathsep + os.environ.get("PATH", "")


def resolve_asset(raw: str, fallback_dirs: List[Path]) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    if (TOOL_ROOT / p).is_file():
        return (TOOL_ROOT / p).resolve()
    for base in fallback_dirs:
        cand = base / p
        if cand.is_file():
            return cand.resolve()
    return (TOOL_ROOT / p).resolve()


def run_check() -> int:
    _preload_local_cuda_dlls()
    import cv2
    import onnxruntime as ort
    from fx.engine import ACCESSORY_TYPES, HAIR_COLOR_PRESETS

    print("=== Tool 3 (video_fx_tool) Self-Check ===")
    print(f"Python venv     : {sys.executable}")
    print(f"OpenCV          : {cv2.__version__}")
    print(f"ONNX Runtime    : {ort.__version__} | Providers: {ort.get_available_providers()}")
    print(f"Portable FFmpeg : {FFMPEG_EXE} ({'OK' if FFMPEG_EXE.is_file() else 'MISSING'})")
    for m in ("yoloface_8n.onnx", "2dfan4.onnx", "xseg_3.onnx", "bisenet_resnet_34.onnx"):
        mp = MODELS_DIR / m
        status = f"OK ({mp.stat().st_size / (1024*1024):.1f} MB)" if mp.is_file() else "MISSING"
        print(f"Model           : {m:24s} -> {status}")

    print(f"Accessory slots : {', '.join(ACCESSORY_TYPES)}")
    print(f"Hair presets    : {', '.join(sorted(HAIR_COLOR_PRESETS))}")

    # Real CUDA session smoke test
    sess = ort.InferenceSession(str(MODELS_DIR / "yoloface_8n.onnx"), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    print(f"Active GPU test : {sess.get_providers()}")
    return 0


def process_image(args: argparse.Namespace) -> int:
    _preload_local_cuda_dlls()
    import cv2
    from fx.engine import VideoFXEngine, load_rgba_accessory, parse_hair_color

    inp = resolve_asset(args.image, [INPUTS_DIR / "target_images", OUTPUTS_IMAGES_DIR])
    if not inp.is_file():
        print(f"ERROR: Image not found: {inp}")
        return 1

    frame = cv2.imread(str(inp))
    if frame is None:
        print(f"ERROR: Could not read image: {inp}")
        return 1

    engine = VideoFXEngine(MODELS_DIR, use_cuda=not args.cpu)
    bbox, _ = engine.detect_primary_face(frame, score_thresh=args.detector_score)
    if bbox is None:
        print("WARNING: No face detected; saving original image.")
        out_frame = frame
    else:
        lm68 = engine.detect_landmarks_68(frame, bbox)
        out_frame = frame.copy()
        if args.hair_color:
            rgb = parse_hair_color(args.hair_color)
            out_frame = engine.apply_hair_color(out_frame, bbox, rgb, strength=args.hair_strength, temporal_smooth=0.0)
        acc_arg = args.accessory or args.glasses
        if acc_arg:
            acc_path = resolve_asset(acc_arg, [INPUTS_DIR / "accessories"])
            if not acc_path.is_file():
                print(f"ERROR: Accessory PNG not found: {acc_path}")
                return 1
            acc_bgra = load_rgba_accessory(acc_path)
            out_frame = engine.apply_accessory(
                out_frame,
                acc_bgra,
                bbox,
                lm68,
                accessory_type=args.accessory_type,
                scale_mul=args.accessory_scale,
                x_offset=args.accessory_x_offset,
                y_offset=args.accessory_y_offset,
                opacity=args.accessory_opacity,
                use_occlusion=not args.no_occlusion,
            )

    OUTPUTS_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"_{args.tag}" if args.tag else ""
    out_path = Path(args.output) if args.output else (OUTPUTS_IMAGES_DIR / f"{inp.stem}_fx{tag}_{ts}.png")
    if not out_path.is_absolute():
        out_path = (TOOL_ROOT / out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out_frame)
    print(f"Saved FX image -> {out_path}")
    return 0


def process_video(args: argparse.Namespace) -> int:
    _preload_local_cuda_dlls()
    import cv2
    from tqdm import tqdm
    from fx.engine import AdaptiveLandmarkSmoother, VideoFXEngine, load_rgba_accessory, parse_hair_color

    inp = resolve_asset(
        args.video,
        [
            OUTPUTS_VIDEOS_DIR,
            DEEPREALS_ROOT / "outputs" / "tests",
            INPUTS_DIR / "target_videos",
        ],
    )
    if not inp.is_file():
        print(f"ERROR: Video not found: {inp}")
        return 1
    if not FFMPEG_EXE.is_file():
        print(f"ERROR: Portable ffmpeg.exe not found at {FFMPEG_EXE}")
        return 1

    acc_bgra = None
    acc_path: Optional[Path] = None
    acc_arg = args.accessory or args.glasses
    if acc_arg:
        acc_path = resolve_asset(acc_arg, [INPUTS_DIR / "accessories"])
        if not acc_path.is_file():
            print(f"ERROR: Accessory PNG not found: {acc_path}")
            return 1
        acc_bgra = load_rgba_accessory(acc_path)

    hair_rgb = parse_hair_color(args.hair_color) if args.hair_color else None

    cap = cv2.VideoCapture(str(inp))
    if not cap.isOpened():
        print(f"ERROR: Could not open video: {inp}")
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    OUTPUTS_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"_{args.tag}" if args.tag else ""
    out_path = Path(args.output) if args.output else (OUTPUTS_VIDEOS_DIR / f"{inp.stem}_fx{tag}_{ts}.mp4")
    if not out_path.is_absolute():
        out_path = (TOOL_ROOT / out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    temp_dir = TOOL_ROOT / ".temp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    fd, log_str = tempfile.mkstemp(prefix="vfx_ffmpeg_", suffix=".log", dir=str(temp_dir))
    os.close(fd)
    log_path = Path(log_str)

    ffmpeg_cmd = [
        str(FFMPEG_EXE),
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}",
        "-r", f"{fps:.6f}",
        "-i", "pipe:0",
        "-i", str(inp),
        "-map", "0:v:0",
        "-map", "1:a?",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "17",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        str(out_path),
    ]

    print("=" * 68)
    print("Mode            : TOOL 3 VIDEO FX (100% offline GPU ONNX)")
    print(f"Input video     : {inp} ({width}x{height} @ {fps:.2f}fps, {total_frames} frames)")
    print(f"Output video    : {out_path}")
    print(f"Accessory       : {acc_path.name if acc_path else 'OFF'} (slot={args.accessory_type}, scale={args.accessory_scale}, x={args.accessory_x_offset}, y={args.accessory_y_offset}, occ={'ON' if not args.no_occlusion else 'OFF'})")
    print(f"Hair recolor    : {args.hair_color or 'OFF'} (strength={args.hair_strength})")
    print(f"Smoothing       : landmark_smooth={args.smooth}")
    print("=" * 68)

    engine = VideoFXEngine(MODELS_DIR, use_cuda=not args.cpu)
    smoother = AdaptiveLandmarkSmoother(smooth=args.smooth, max_gap=8)

    stderr_file = open(log_path, "wb")
    writer = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr_file)
    pbar = tqdm(total=total_frames if total_frames > 0 else None, desc="applying fx", unit="frame", ascii=" =")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            bbox_raw, _ = engine.detect_primary_face(frame, score_thresh=args.detector_score)
            lm_raw = engine.detect_landmarks_68(frame, bbox_raw) if bbox_raw is not None else None
            bbox, lm68 = smoother.update(bbox_raw, lm_raw)

            out_frame = frame
            if bbox is not None and lm68 is not None:
                if hair_rgb is not None:
                    out_frame = engine.apply_hair_color(
                        out_frame,
                        bbox,
                        hair_rgb,
                        strength=args.hair_strength,
                        temporal_smooth=args.smooth,
                    )
                if acc_bgra is not None:
                    out_frame = engine.apply_accessory(
                        out_frame,
                        acc_bgra,
                        bbox,
                        lm68,
                        accessory_type=args.accessory_type,
                        scale_mul=args.accessory_scale,
                        x_offset=args.accessory_x_offset,
                        y_offset=args.accessory_y_offset,
                        opacity=args.accessory_opacity,
                        use_occlusion=not args.no_occlusion,
                    )

            assert writer.stdin is not None
            writer.stdin.write(out_frame.tobytes())
            pbar.update(1)
    finally:
        pbar.close()
        cap.release()
        if writer.stdin:
            writer.stdin.close()
        writer.wait()
        stderr_file.close()

    stderr_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    log_path.unlink(missing_ok=True)
    if writer.returncode != 0:
        print("FFmpeg encoding error:", stderr_text[-1000:])
        return writer.returncode

    print(f"Video FX complete -> {out_path}")

    if args.stabilize:
        tool1_py = TOOL1_DIR / ".venv" / "Scripts" / "python.exe"
        tool1_run = TOOL1_DIR / "run_swap.py"
        if tool1_py.is_file() and tool1_run.is_file():
            print("\nChaining into Tool 1 Optical-Flow Temporal Stabilization...")
            return subprocess.call([str(tool1_py), str(tool1_run), "stabilize", str(out_path)], cwd=str(TOOL1_DIR))

    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tool 3: Offline Video & Image Face FX (Any Accessories + Hair Recolor).")
    sub = parser.add_subparsers(dest="mode", required=True)

    sub.add_parser("check", help="Verify CUDA ONNX, local models, FFmpeg, and accessory anchors")

    ap = sub.add_parser("apply", help="Apply an accessory overlay and/or hair recolor to a video or still image")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--video", help="Input .mp4 video path")
    grp.add_argument("--image", help="Input still image path")
    ap.add_argument("--accessory", help="Transparent PNG/WebP accessory path (hat, glasses, earring, necklace, mask, etc.)")
    ap.add_argument("--glasses", help="Alias for --accessory")
    ap.add_argument(
        "--accessory-type",
        default="eyes",
        choices=["eyes", "head", "ears", "left_ear", "right_ear", "neck", "mouth", "forehead"],
        help="Anatomical placement anchor (default: eyes)",
    )
    ap.add_argument("--accessory-scale", "--glasses-scale", dest="accessory_scale", type=float, default=1.0, help="Scale multiplier (default: 1.0)")
    ap.add_argument("--accessory-x-offset", type=float, default=0.0, help="Horizontal offset in eye-distance units (default: 0.0)")
    ap.add_argument("--accessory-y-offset", "--glasses-y-offset", dest="accessory_y_offset", type=float, default=0.0, help="Vertical offset in eye-distance units (default: 0.0)")
    ap.add_argument("--accessory-opacity", "--glasses-opacity", dest="accessory_opacity", type=float, default=0.96, help="Accessory opacity 0.1-1.0 (default: 0.96)")
    ap.add_argument("--hair-color", help="Hair color preset (e.g. burgundy, blonde, blue) or #RRGGBB hex")
    ap.add_argument("--hair-strength", type=float, default=0.6, help="Hair recolor blend 0.1-1.0 (default: 0.6)")
    ap.add_argument("--smooth", type=float, default=0.65, help="Temporal landmark/mask smoothing 0.0-0.9 (default: 0.65)")
    ap.add_argument("--detector-score", type=float, default=0.35, help="Face detector confidence threshold (default: 0.35)")
    ap.add_argument("--no-occlusion", action="store_true", help="Disable xseg_3 occlusion masking")
    ap.add_argument("--stabilize", action="store_true", help="Chain output into Tool 1 optical-flow deflicker")
    ap.add_argument("--cpu", action="store_true", help="Force CPU execution")
    ap.add_argument("--tag", help="Label added to output filename")
    ap.add_argument("--output", help="Custom output .mp4 / .png path")

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.mode == "check":
        return run_check()
    if args.mode == "apply":
        if not (args.accessory or args.glasses) and not args.hair_color:
            print("ERROR: Specify at least --accessory and/or --hair-color.")
            return 1
        return process_video(args) if args.video else process_image(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
