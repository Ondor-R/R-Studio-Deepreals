#!/usr/bin/env python3
"""
Stage 1: Automated Source Photo Curation + Local Multi-Angle Synthesis.

1. Audits all images in inputs/source_faces/ (never modifies originals).
2. Filters out tiny (<280px) or blurry screenshots that inject noise into ArcFace averaging.
3. Copies the top clean photos into inputs/source_faces_curated/.
4. Uses FaceFusion's local live_portrait (face_editor) to synthesize missing
   yaw/pitch angles from the sharpest high-resolution photo(s).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FACEFUSION_DIR = PROJECT_ROOT / "facefusion"
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
FFMPEG_BIN_DIR = PROJECT_ROOT / "tools" / "ffmpeg" / "bin"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}

# Synthetic angles (label, yaw, pitch) generated via local live_portrait
SYNTHETIC_ANGLES = [
    ("yaw_left_mid", -0.45, 0.0),
    ("yaw_right_mid", 0.45, 0.0),
    ("yaw_left_steep", -0.75, 0.0),
    ("yaw_right_steep", 0.75, 0.0),
    ("pitch_up", 0.0, -0.35),
    ("pitch_down", 0.0, 0.35),
]


@dataclass
class PhotoScore:
    path: Path
    width: int
    height: int
    sharpness: float
    score: float
    reason: str = ""


def build_local_env() -> dict:
    env = os.environ.copy()
    extra_paths: List[str] = []
    if FFMPEG_BIN_DIR.is_dir():
        extra_paths.append(str(FFMPEG_BIN_DIR))
    nvidia_root = PROJECT_ROOT / ".venv" / "Lib" / "site-packages" / "nvidia"
    if nvidia_root.is_dir():
        extra_paths.extend(sorted({str(dll.parent) for dll in nvidia_root.rglob("*.dll")}))
    if extra_paths:
        env["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + env.get("PATH", "")
    env["GRADIO_ANALYTICS_ENABLED"] = "False"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    return env


def score_image(path: Path, min_side: int) -> PhotoScore:
    img = cv2.imread(str(path))
    if img is None:
        return PhotoScore(path, 0, 0, 0.0, 0.0, "unreadable")

    h, w = img.shape[:2]
    short_side = min(h, w)
    if short_side < min_side:
        return PhotoScore(path, w, h, 0.0, 0.0, f"too small ({w}x{h} < {min_side}px)")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Normalize to 512px short side before measuring sharpness so high-res and mid-res compare fairly
    scale = 512.0 / short_side
    norm = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    # Focus sharpness measurement on central 70% where the face usually sits
    nh, nw = norm.shape[:2]
    y0, y1 = int(nh * 0.15), int(nh * 0.85)
    x0, x1 = int(nw * 0.15), int(nw * 0.85)
    center = norm[y0:y1, x0:x1]
    sharpness = float(cv2.Laplacian(center, cv2.CV_64F).var())

    # Combined quality score favoring both resolution and sharpness (capped resolution bonus at 720px)
    res_factor = min(short_side / 512.0, 1.4)
    combined = sharpness * res_factor
    return PhotoScore(path, w, h, sharpness, combined, "ok")


def synthesize_angles(base_photo: Path, out_dir: Path, python_exe: str, env: dict) -> int:
    temp_dir = PROJECT_ROOT / ".temp"
    jobs_dir = PROJECT_ROOT / ".jobs"
    temp_dir.mkdir(parents=True, exist_ok=True)
    jobs_dir.mkdir(parents=True, exist_ok=True)

    created = 0
    src_ext = base_photo.suffix.lower() or ".png"
    for label, yaw, pitch in SYNTHETIC_ANGLES:
        out_path = out_dir / f"synth_{base_photo.stem}_{label}{src_ext}"
        cmd = [
            python_exe,
            str(FACEFUSION_DIR / "facefusion.py"),
            "headless-run",
            "--temp-path", str(temp_dir),
            "--jobs-path", str(jobs_dir),
            "--target-path", str(base_photo),
            "--output-path", str(out_path),
            "--execution-providers", "cuda",
            "--execution-thread-count", "2",
            "--video-memory-strategy", "strict",
            "--processors", "face_editor",
            "--face-editor-model", "live_portrait",
            "--face-editor-head-yaw", str(yaw),
            "--face-editor-head-pitch", str(pitch),
            "--face-selector-mode", "one",
            "--output-image-quality", "95",
        ]
        print(f"  -> Synthesizing {label} (yaw={yaw:+.2f}, pitch={pitch:+.2f})...")
        rc = subprocess.call(cmd, cwd=str(FACEFUSION_DIR), env=env)
        if rc == 0 and out_path.is_file():
            created += 1
        else:
            print(f"     WARNING: failed to synthesize {label} (rc={rc})")
    return created


def main() -> int:
    parser = argparse.ArgumentParser(description="Curate sharp source photos and synthesize missing angles.")
    parser.add_argument("--source-dir", default="../inputs/source_faces", help="Raw source images directory")
    parser.add_argument("--out-dir", default="../inputs/source_faces_curated", help="Curated + augmented output directory")
    parser.add_argument("--min-side", type=int, default=300, help="Minimum width/height in pixels (default: 300)")
    parser.add_argument("--max-keep", type=int, default=12, help="Max top sharp real photos to keep (default: 12)")
    parser.add_argument("--no-synth", action="store_true", help="Skip live_portrait angle synthesis")
    args = parser.parse_args()

    src_dir = Path(args.source_dir)
    if not src_dir.is_absolute():
        src_dir = (PROJECT_ROOT / src_dir).resolve()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (PROJECT_ROOT / out_dir).resolve()

    if not src_dir.is_dir():
        print(f"ERROR: Source folder not found: {src_dir}")
        return 1

    all_files = sorted(
        p for p in src_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not all_files:
        print(f"ERROR: No images found in {src_dir}")
        return 1

    scored = [score_image(p, args.min_side) for p in all_files]
    valid = sorted([s for s in scored if s.score > 0], key=lambda s: s.score, reverse=True)
    rejected = [s for s in scored if s.score <= 0]

    # Filter out bottom-tail blurry images (below 35% of median sharpness) if we have plenty of photos
    kept: List[PhotoScore] = []
    blur_rejected: List[PhotoScore] = []
    if len(valid) > 5:
        median_sharp = float(np.median([s.sharpness for s in valid]))
        sharp_floor = median_sharp * 0.35
        for s in valid:
            if s.sharpness < sharp_floor:
                s.reason = f"blurry (sharpness {s.sharpness:.1f} < {sharp_floor:.1f})"
                blur_rejected.append(s)
            else:
                kept.append(s)
    else:
        kept = valid

    kept = kept[: args.max_keep]

    if not kept:
        print("ERROR: All photos were filtered out; try lowering --min-side.")
        return 1

    # Rebuild out_dir cleanly
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Source Photo Curation Report ===")
    print(f"Scanned : {len(all_files)} photo(s) in {src_dir}")
    print(f"Kept    : {len(kept)} sharp high-res photo(s) -> {out_dir}")
    for idx, s in enumerate(kept, 1):
        dst = out_dir / f"real_{idx:02d}_{s.path.name}"
        shutil.copy2(s.path, dst)
        print(f"  [KEEP {idx:02d}] {s.path.name:36s} {s.width:4d}x{s.height:<4d}  sharp={s.sharpness:7.1f}")

    if rejected or blur_rejected:
        print(f"Skipped : {len(rejected) + len(blur_rejected)} noisy/small/blurry photo(s):")
        for s in rejected + blur_rejected:
            print(f"  [SKIP]    {s.path.name:36s} -> {s.reason}")

    if not args.no_synth:
        python_exe = str(VENV_PYTHON) if VENV_PYTHON.is_file() else sys.executable
        env = build_local_env()
        best_photo = kept[0].path
        print(f"\n=== Multi-Angle Synthesis (live_portrait) from best photo: {best_photo.name} ===")
        created = synthesize_angles(best_photo, out_dir, python_exe, env)
        print(f"Synthesized {created}/{len(SYNTHETIC_ANGLES)} multi-angle views into {out_dir}")

    total_final = len(list(out_dir.glob("*")))
    print(f"\nDONE: {total_final} curated/augmented images ready in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
