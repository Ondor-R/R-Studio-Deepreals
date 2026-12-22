#!/usr/bin/env python3
"""
Flexible, self-contained launcher for Tool 1: facefusion_tool (inside D:\\Deepreals).
Supports both VIDEO and STILL-IMAGE face swapping + curation + angle synthesis + optical-flow deflicker.

Usage:
  .venv\\Scripts\\python.exe run_swap.py prepare                        # Curate sharp photos + synthesize missing angles
  .venv\\Scripts\\python.exe run_swap.py test --pro                     # Full anti-flicker pipeline on test_clip_10s.mp4
  .venv\\Scripts\\python.exe run_swap.py full --pro                     # Full anti-flicker pipeline on full_video.mp4
  .venv\\Scripts\\python.exe run_swap.py image --pro                    # Batch-swap all images in inputs/target_images/
  .venv\\Scripts\\python.exe run_swap.py image --pro --target photo.png # Swap a single still image
  .venv\\Scripts\\python.exe run_swap.py stabilize <video.mp4>          # Run optical-flow deflicker on any existing video
  .venv\\Scripts\\python.exe run_swap.py ui                             # Open local Web UI (privacy-hardened, offline)
  .venv\\Scripts\\python.exe run_swap.py make-test                      # Cut a fresh 10s test_clip_10s.mp4 from full_video.mp4
  .venv\\Scripts\\python.exe run_swap.py check                          # Verify GPU (CUDA), portable FFmpeg, DIS flow & inputs
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent
FACEFUSION_DIR = PROJECT_ROOT / "facefusion"
PIPELINE_DIR = PROJECT_ROOT / "pipeline"
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
FFMPEG_BIN_DIR = PROJECT_ROOT / "tools" / "ffmpeg" / "bin"
CONFIG_PATH = PROJECT_ROOT / "config.json"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def build_local_env() -> dict:
    """Build subprocess environment pointing strictly to local tools and local CUDA DLLs."""
    env = os.environ.copy()
    extra_paths: List[str] = []

    if FFMPEG_BIN_DIR.is_dir():
        extra_paths.append(str(FFMPEG_BIN_DIR))

    # Add all local NVIDIA CUDA 13 / cuDNN 9 DLL directories installed inside .venv
    nvidia_root = PROJECT_ROOT / ".venv" / "Lib" / "site-packages" / "nvidia"
    if nvidia_root.is_dir():
        dll_dirs = sorted({str(dll.parent) for dll in nvidia_root.rglob("*.dll")})
        extra_paths.extend(dll_dirs)

    if extra_paths:
        env["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + env.get("PATH", "")

    # Privacy hardening: disable Gradio & Hugging Face telemetry/analytics
    env["GRADIO_ANALYTICS_ENABLED"] = "False"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    return env


def resolve_path_smart(raw: str, fallback_dirs: List[Path]) -> Path:
    """Resolve an absolute path, project-relative path, or path inside fallback directories."""
    p = Path(raw)
    if p.is_absolute():
        return p
    if (PROJECT_ROOT / p).exists():
        return (PROJECT_ROOT / p).resolve()
    for base in fallback_dirs:
        candidate = base / p
        if candidate.exists():
            return candidate.resolve()
    return (fallback_dirs[0] / p).resolve() if fallback_dirs else (PROJECT_ROOT / p).resolve()


def resolve_source_dir(args: argparse.Namespace, cfg: dict, use_curated: bool, env: dict) -> Path:
    if getattr(args, "source_dir", None):
        return resolve_path_smart(
            args.source_dir,
            [PROJECT_ROOT],
        )
    if use_curated:
        curated_dir = (PROJECT_ROOT / cfg["paths"].get("curated_faces_dir", "../inputs/source_faces_curated")).resolve()
        if not curated_dir.is_dir() or not any(curated_dir.iterdir()):
            print("Curated source folder not found yet — running Stage 1 (prepare) automatically...")
            rc_prep = subprocess.call([resolve_python(), str(PIPELINE_DIR / "prepare_sources.py")], env=env)
            if rc_prep != 0:
                raise RuntimeError(f"prepare_sources.py failed with exit code {rc_prep}")
        return curated_dir
    return (PROJECT_ROOT / cfg["paths"]["source_faces_dir"]).resolve()


def discover_source_images(source_dir: Path, explicit_sources: List[str] | None, limit: int | None) -> List[Path]:
    if explicit_sources:
        images = [Path(p) if Path(p).is_absolute() else (PROJECT_ROOT / p) for p in explicit_sources]
        images = [p.resolve() for p in images]
        missing = [p for p in images if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Source image(s) not found: {missing}")
    else:
        if not source_dir.is_dir():
            raise FileNotFoundError(f"Source directory not found: {source_dir}")
        images = sorted(
            p for p in source_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

    if limit is not None and limit > 0:
        images = images[:limit]

    if not images:
        raise FileNotFoundError(
            f"No source images found in {source_dir}. "
            f"Drop 1 or more images ({', '.join(sorted(IMAGE_EXTENSIONS))}) there and try again."
        )
    return images


def resolve_python() -> str:
    return str(VENV_PYTHON) if VENV_PYTHON.is_file() else sys.executable


def stage_dfm_model(dfm_arg: str) -> str:
    """Stage a .dfm character model into FaceFusion's custom/ folder and return its 'custom/<stem>' ID."""
    custom_dir = FACEFUSION_DIR / ".assets" / "models" / "custom"
    custom_dir.mkdir(parents=True, exist_ok=True)

    raw = dfm_arg.strip()
    if raw.startswith("custom/"):
        stem = raw.split("/", 1)[1]
        existing = custom_dir / f"{stem}.dfm"
        if not existing.is_file():
            raise FileNotFoundError(f"Custom DFM model not found at {existing}")
        return f"custom/{stem}"

    src = Path(raw)
    if not src.is_absolute():
        src = resolve_path_smart(raw, [PROJECT_ROOT.parent / "outputs" / "characters", custom_dir, PROJECT_ROOT])
    if not src.is_file() or src.suffix.lower() != ".dfm":
        raise FileNotFoundError(f"Valid .dfm character model not found: {src}")

    dst = custom_dir / src.name
    if dst.resolve() != src.resolve():
        need_copy = (not dst.is_file()) or (dst.stat().st_size != src.stat().st_size) or (int(dst.stat().st_mtime) != int(src.stat().st_mtime))
        if need_copy:
            shutil.copy2(src, dst)
    return f"custom/{dst.stem}"


def run_check(cfg: dict) -> int:
    """Verify portable FFmpeg, local CUDA 13 ONNX GPU execution, and input folders."""
    env = build_local_env()
    python_exe = resolve_python()

    source_dir = (PROJECT_ROOT / cfg["paths"]["source_faces_dir"]).resolve()
    curated_dir = (PROJECT_ROOT / cfg["paths"].get("curated_faces_dir", "../inputs/source_faces_curated")).resolve()
    target_images_dir = (PROJECT_ROOT / cfg["paths"].get("target_images_dir", "../inputs/target_images")).resolve()
    videos_dir = (PROJECT_ROOT / cfg["paths"]["target_videos_dir"]).resolve()

    def count_imgs(d: Path) -> int:
        return len([p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]) if d.is_dir() else 0

    print("=== Tool 1 Self-Check ===")
    print(f"Python venv     : {python_exe}")
    print(f"Raw sources     : {count_imgs(source_dir)} file(s) in {source_dir}")
    print(f"Curated sources : {count_imgs(curated_dir)} file(s) in {curated_dir}")
    print(f"Target images   : {count_imgs(target_images_dir)} file(s) in {target_images_dir}")
    for key in ("test_video_name", "full_video_name"):
        vp = videos_dir / cfg["paths"][key]
        status = f"OK ({vp.stat().st_size / (1024 * 1024):.1f} MB)" if vp.is_file() else "MISSING"
        print(f"Target video    : {vp.name} -> {status}")

    probe_code = (
        "import shutil, cv2, onnxruntime as ort, numpy as np; "
        "from onnx import helper, TensorProto; "
        "print('FFmpeg          :', shutil.which('ffmpeg')); "
        "print('FFprobe         :', shutil.which('ffprobe')); "
        "print('OpenCV / DIS    :', cv2.__version__, hasattr(cv2, 'DISOpticalFlow_create')); "
        "print('ORT version     :', ort.__version__); "
        "m = helper.make_model("
        "helper.make_graph([helper.make_node('Relu',['x'],['y'])], 'g', "
        "[helper.make_tensor_value_info('x', TensorProto.FLOAT, [1,4])], "
        "[helper.make_tensor_value_info('y', TensorProto.FLOAT, [1,4])]), "
        "ir_version=9, opset_imports=[helper.make_opsetid('', 17)]); "
        "s = ort.InferenceSession(m.SerializeToString(), providers=['CUDAExecutionProvider']); "
        "out = s.run(None, {'x': np.array([[-1., 2., -3., 4.]], dtype=np.float32)}); "
        "print('GPU providers   :', s.get_providers()); "
        "print('CUDA test out   :', out[0].tolist())"
    )
    return subprocess.call([python_exe, "-c", probe_code], env=env)


def make_test_clip(cfg: dict, start: str, duration: int) -> int:
    ffmpeg_exe = FFMPEG_BIN_DIR / "ffmpeg.exe"
    if not ffmpeg_exe.is_file():
        print(f"ERROR: Portable ffmpeg.exe not found at {ffmpeg_exe}")
        return 1

    videos_dir = PROJECT_ROOT / cfg["paths"]["target_videos_dir"]
    full_video = videos_dir / cfg["paths"]["full_video_name"]
    test_video = videos_dir / cfg["paths"]["test_video_name"]

    if not full_video.is_file():
        print(f"ERROR: {full_video} does not exist.")
        return 1

    cmd = [
        str(ffmpeg_exe),
        "-y",
        "-ss", start,
        "-i", str(full_video),
        "-t", str(duration),
        "-c", "copy",
        str(test_video),
    ]
    print(f"Creating {duration}s test clip from {full_video.name} starting at {start}...")
    return subprocess.call(cmd, env=build_local_env())


def run_prepare(args: argparse.Namespace, cfg: dict) -> int:
    src_dir = resolve_path_smart(args.source_dir, [PROJECT_ROOT])
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (PROJECT_ROOT / out_dir).resolve()

    cmd = [
        resolve_python(),
        str(PIPELINE_DIR / "prepare_sources.py"),
        "--source-dir", str(src_dir),
        "--out-dir", str(out_dir),
        "--min-side", str(args.min_side),
        "--max-keep", str(args.max_keep),
    ]
    if args.no_synth:
        cmd.append("--no-synth")
    return subprocess.call(cmd, env=build_local_env())


def run_stabilize(input_video: Path, output_video: Path | None, radius: int, strength: float, fb_sigma: float, color_sigma: float) -> int:
    cmd = [
        resolve_python(),
        str(PIPELINE_DIR / "stabilize_video.py"),
        str(input_video),
        "--radius", str(radius),
        "--strength", str(strength),
        "--fb-sigma", str(fb_sigma),
        "--color-sigma", str(color_sigma),
    ]
    if output_video:
        cmd.extend(["-o", str(output_video)])
    return subprocess.call(cmd, env=build_local_env())


def _convert_image_format(src: Path, dst: Path, quality: int, python_exe: str, env: dict) -> int:
    """Convert an image file to the format indicated by dst's suffix."""
    try:
        import cv2
        img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
        if img is None:
            return 1
        ext = dst.suffix.lower()
        params: List[int] = []
        if ext in {".jpg", ".jpeg"}:
            if img.ndim == 3 and img.shape[2] == 4:
                img = img[:, :, :3]
            params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
        elif ext == ".webp":
            params = [cv2.IMWRITE_WEBP_QUALITY, int(quality)]
        return 0 if cv2.imwrite(str(dst), img, params) else 1
    except Exception:
        conv_code = (
            "import sys, cv2; "
            "src, dst, q = sys.argv[1], sys.argv[2], int(sys.argv[3]); "
            "img = cv2.imread(src, cv2.IMREAD_UNCHANGED); "
            "assert img is not None; "
            "ext = dst.lower(); "
            "if ext.endswith(('.jpg', '.jpeg')) and img.ndim == 3 and img.shape[2] == 4: img = img[:, :, :3]; "
            "params = [cv2.IMWRITE_JPEG_QUALITY, q] if ext.endswith(('.jpg', '.jpeg')) "
            "else ([cv2.IMWRITE_WEBP_QUALITY, q] if ext.endswith('.webp') else []); "
            "assert cv2.imwrite(dst, img, params)"
        )
        return subprocess.call([python_exe, "-c", conv_code, str(src), str(dst), str(quality)], env=env)


def run_image_swap(args: argparse.Namespace, cfg: dict) -> int:
    """Swap faces onto one still image or a whole directory of target images."""
    python_exe = resolve_python()
    env = build_local_env()

    temp_dir = PROJECT_ROOT / cfg["paths"]["temp_dir"]
    jobs_dir = PROJECT_ROOT / cfg["paths"]["jobs_dir"]
    target_images_dir = (PROJECT_ROOT / cfg["paths"].get("target_images_dir", "../inputs/target_images")).resolve()
    out_dir = (PROJECT_ROOT / cfg["paths"].get("image_outputs_dir", "../outputs/images")).resolve()

    temp_dir.mkdir(parents=True, exist_ok=True)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    target_images_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    use_curated = args.curated or args.pro
    use_restore_expr = args.restore_expr or args.pro
    dfm_model_id: Optional[str] = stage_dfm_model(args.dfm_model) if getattr(args, "dfm_model", None) else None
    dfm_morph = int(getattr(args, "dfm_morph", 100))
    source_dir: Optional[Path] = None
    source_images: List[Path] = []
    if not dfm_model_id:
        source_dir = resolve_source_dir(args, cfg, use_curated, env)
        source_images = discover_source_images(source_dir, args.source, args.limit)

    # Collect target image(s): single file or directory batch
    if args.target:
        target_path = resolve_path_smart(
            args.target,
            [target_images_dir, PROJECT_ROOT],
        )
        if target_path.is_dir():
            target_files = sorted(
                p for p in target_path.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
        elif target_path.is_file():
            target_files = [target_path]
        else:
            print(f"ERROR: Target image or folder not found: {target_path}")
            return 1
    else:
        target_files = sorted(
            p for p in target_images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

    if not target_files:
        print(
            f"ERROR: No target images found. Drop image(s) into {target_images_dir} "
            f"or pass --target <image_or_folder>."
        )
        return 1

    processors = list(cfg["processors"]["enabled"])
    if dfm_model_id:
        processors = ["deep_swapper" if p == "face_swapper" else p for p in processors]
        if "deep_swapper" not in processors:
            processors.insert(0, "deep_swapper")
    if use_restore_expr and "expression_restorer" not in processors:
        anchor = "deep_swapper" if "deep_swapper" in processors else "face_swapper"
        insert_at = processors.index(anchor) + 1 if anchor in processors else 0
        processors.insert(insert_at, "expression_restorer")
    if args.no_enhance and "face_enhancer" in processors:
        processors.remove("face_enhancer")

    swapper_model = args.swapper or cfg["processors"]["face_swapper_model"]
    enhancer_model = args.enhancer or cfg["processors"]["face_enhancer_model"]
    enhancer_blend = args.blend if args.blend is not None else cfg["processors"]["face_enhancer_blend"]
    selector_mode = args.face_selector or "one"
    ref_pos = args.ref_position if args.ref_position is not None else cfg["face_selection"]["reference_face_position"]
    occluder_model = args.occluder or cfg["face_mask"]["occluder_model"]
    mask_types = args.mask_types or cfg["face_mask"]["types"]
    image_quality = args.quality if args.quality is not None else cfg["output"].get("image_quality", 95)
    face_det = cfg.get("face_detection", {})

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag_suffix = f"_{args.tag}" if args.tag else ("_pro" if args.pro else "")

    print("=" * 68)
    print(f"Mode            : IMAGE SWAP ({len(target_files)} target image(s)){' [PRO]' if args.pro else ''}")
    if dfm_model_id:
        print(f"Character DFM   : {dfm_model_id} (morph={dfm_morph})")
    else:
        print(f"Source images   : {len(source_images)} file(s) from {source_dir}")
    print(f"Processors      : {', '.join(processors)}")
    print(f"Swapper / Enh.  : {dfm_model_id or swapper_model} / {enhancer_model if 'face_enhancer' in processors else 'OFF'} (blend={enhancer_blend})")
    print(f"Face selector   : mode={selector_mode}, pos={ref_pos}")
    print(f"Face mask       : types={mask_types}, occluder={occluder_model}, blur={cfg['face_mask']['blur']}")
    print("=" * 68)

    failures = 0
    for idx, target_img in enumerate(target_files, 1):
        target_ext = target_img.suffix.lower()
        if args.output and len(target_files) == 1:
            out_img = Path(args.output)
            if not out_img.is_absolute():
                out_img = (PROJECT_ROOT / out_img).resolve()
            out_img.parent.mkdir(parents=True, exist_ok=True)
        else:
            ext = target_ext if target_ext in IMAGE_EXTENSIONS else ".png"
            out_img = out_dir / f"{target_img.stem}{tag_suffix}_{timestamp}{ext}"

        # FaceFusion strictly requires target and output extensions to match.
        # If the requested output has a different extension (e.g. .jpg -> .png),
        # render to a matching temporary path first and convert afterwards.
        needs_convert = bool(target_ext) and (out_img.suffix.lower() != target_ext)
        ff_out_img = out_img.with_name(f"{out_img.stem}_fftmp{target_ext}") if needs_convert else out_img

        cmd = [
            python_exe,
            str(FACEFUSION_DIR / "facefusion.py"),
            "headless-run",
            "--temp-path", str(temp_dir),
            "--jobs-path", str(jobs_dir),
            "--target-path", str(target_img),
            "--output-path", str(ff_out_img),
            "--execution-providers", *cfg["execution"]["providers"],
            "--execution-thread-count", str(cfg["execution"]["thread_count"]),
            "--video-memory-strategy", cfg["execution"]["video_memory_strategy"],
            "--processors", *processors,
            "--face-detector-model", face_det.get("model", "yolo_face"),
            "--face-detector-score", str(face_det.get("score", 0.35)),
            "--face-selector-mode", selector_mode,
            "--face-selector-order", cfg["face_selection"]["order"],
            "--reference-face-position", str(ref_pos),
            "--face-mask-types", *mask_types,
            "--face-occluder-model", occluder_model,
            "--face-mask-blur", str(cfg["face_mask"]["blur"]),
            "--output-image-quality", str(image_quality),
        ]
        if dfm_model_id:
            cmd.extend([
                "--deep-swapper-model", dfm_model_id,
                "--deep-swapper-morph", str(dfm_morph),
            ])
        else:
            cmd.extend([
                "--source-paths", *[str(p) for p in source_images],
                "--face-swapper-model", swapper_model,
                "--face-swapper-pixel-boost", cfg["processors"]["face_swapper_pixel_boost"],
            ])

        if "expression_restorer" in processors:
            cmd.extend([
                "--expression-restorer-model", "live_portrait",
                "--expression-restorer-factor", str(args.expr_factor),
            ])

        if "face_enhancer" in processors:
            cmd.extend([
                "--face-enhancer-model", enhancer_model,
                "--face-enhancer-blend", str(enhancer_blend),
            ])

        print(f"\n[{idx}/{len(target_files)}] Swapping {target_img.name} -> {out_img}")
        rc = subprocess.call(cmd, cwd=str(FACEFUSION_DIR), env=env)
        if rc != 0:
            failures += 1
            print(f"  ERROR: Failed on {target_img.name} (rc={rc})")
            if needs_convert:
                ff_out_img.unlink(missing_ok=True)
        elif needs_convert:
            conv_rc = _convert_image_format(ff_out_img, out_img, image_quality, python_exe, env)
            ff_out_img.unlink(missing_ok=True)
            if conv_rc != 0:
                failures += 1
                print(f"  ERROR: Failed converting {ff_out_img.name} -> {out_img.name} (rc={conv_rc})")

    print(f"\nImage swap finished: {len(target_files) - failures}/{len(target_files)} succeeded.")
    return 0 if failures == 0 else 1


def run_facefusion(mode: str, args: argparse.Namespace, cfg: dict) -> int:
    python_exe = resolve_python()
    env = build_local_env()

    temp_dir = PROJECT_ROOT / cfg["paths"]["temp_dir"]
    jobs_dir = PROJECT_ROOT / cfg["paths"]["jobs_dir"]
    temp_dir.mkdir(parents=True, exist_ok=True)
    jobs_dir.mkdir(parents=True, exist_ok=True)

    if mode == "download":
        cmd = [
            python_exe,
            str(FACEFUSION_DIR / "facefusion.py"),
            "force-download",
            "--download-scope", args.scope,
        ]
        print("Downloading FaceFusion models into facefusion/.assets/models/...")
        return subprocess.call(cmd, cwd=str(FACEFUSION_DIR), env=env)

    videos_dir = (PROJECT_ROOT / cfg["paths"]["target_videos_dir"]).resolve()
    face_det = cfg.get("face_detection", {})
    det_model = face_det.get("model", "yolo_face")
    det_score = face_det.get("score", 0.35)
    tracker_score = args.tracker_score if getattr(args, "tracker_score", None) is not None else face_det.get("tracker_score", 0.25)
    target_frame_amount = face_det.get("target_frame_amount", 4)

    if mode == "ui":
        source_dir = PROJECT_ROOT / cfg["paths"]["source_faces_dir"]
        cmd = [
            python_exe,
            str(FACEFUSION_DIR / "facefusion.py"),
            "run",
            "--temp-path", str(temp_dir),
            "--jobs-path", str(jobs_dir),
            "--execution-providers", *cfg["execution"]["providers"],
            "--execution-thread-count", str(cfg["execution"]["thread_count"]),
            "--video-memory-strategy", cfg["execution"]["video_memory_strategy"],
            "--processors", *cfg["processors"]["enabled"],
            "--face-swapper-model", args.swapper or cfg["processors"]["face_swapper_model"],
            "--face-swapper-pixel-boost", cfg["processors"]["face_swapper_pixel_boost"],
            "--face-enhancer-model", args.enhancer or cfg["processors"]["face_enhancer_model"],
            "--face-enhancer-blend", str(args.blend if args.blend is not None else cfg["processors"]["face_enhancer_blend"]),
            "--face-detector-model", det_model,
            "--face-detector-score", str(det_score),
            "--face-tracker-score", str(tracker_score),
            "--target-frame-amount", str(target_frame_amount),
            "--face-selector-mode", args.face_selector or cfg["face_selection"]["mode"],
            "--face-selector-order", cfg["face_selection"]["order"],
            "--reference-face-position", str(args.ref_position if args.ref_position is not None else cfg["face_selection"]["reference_face_position"]),
            "--reference-face-distance", str(args.ref_distance if args.ref_distance is not None else cfg["face_selection"]["reference_face_distance"]),
            "--reference-frame-number", str(args.ref_frame if args.ref_frame is not None else cfg["face_selection"]["reference_frame_number"]),
            "--face-mask-types", *cfg["face_mask"]["types"],
            "--face-occluder-model", cfg["face_mask"]["occluder_model"],
            "--face-mask-blur", str(cfg["face_mask"]["blur"]),
        ]
        if not args.no_browser:
            cmd.append("--open-browser")

        print("Launching local FaceFusion Web UI (analytics disabled, 100% local)...")
        print(f"Source images folder : {source_dir}")
        print(f"Target videos folder : {videos_dir}")
        return subprocess.call(cmd, cwd=str(FACEFUSION_DIR), env=env)

    # Headless 'test' or 'full' video mode
    use_curated = args.curated or args.pro
    use_restore_expr = args.restore_expr or args.pro
    use_stabilize = args.stabilize or args.pro

    dfm_model_id: Optional[str] = stage_dfm_model(args.dfm_model) if getattr(args, "dfm_model", None) else None
    dfm_morph = int(getattr(args, "dfm_morph", 100))
    source_dir: Optional[Path] = None
    source_images: List[Path] = []
    if not dfm_model_id:
        source_dir = resolve_source_dir(args, cfg, use_curated, env)
        source_images = discover_source_images(source_dir, args.source, args.limit)

    default_video = cfg["paths"]["test_video_name"] if mode == "test" else cfg["paths"]["full_video_name"]
    if args.video:
        target_video = resolve_path_smart(args.video, [videos_dir, PROJECT_ROOT])
    else:
        target_video = videos_dir / default_video

    if not target_video.is_file():
        print(f"ERROR: Target video not found: {target_video}")
        return 1

    out_dir = (PROJECT_ROOT / (cfg["paths"]["test_outputs_dir"] if mode == "test" else cfg["paths"]["final_outputs_dir"])).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag_suffix = f"_{args.tag}" if args.tag else ("_pro" if args.pro else "")
    target_vid_ext = target_video.suffix.lower() or ".mp4"
    output_video = Path(args.output).resolve() if args.output else (out_dir / f"{target_video.stem}{tag_suffix}_{timestamp}{target_vid_ext}")
    output_video.parent.mkdir(parents=True, exist_ok=True)
    needs_vid_remux = bool(target_vid_ext) and (output_video.suffix.lower() != target_vid_ext)
    ff_output_video = output_video.with_name(f"{output_video.stem}_fftmp{target_vid_ext}") if needs_vid_remux else output_video

    processors = list(cfg["processors"]["enabled"])
    if dfm_model_id:
        processors = ["deep_swapper" if p == "face_swapper" else p for p in processors]
        if "deep_swapper" not in processors:
            processors.insert(0, "deep_swapper")
    if use_restore_expr and "expression_restorer" not in processors:
        anchor = "deep_swapper" if "deep_swapper" in processors else "face_swapper"
        insert_at = processors.index(anchor) + 1 if anchor in processors else 0
        processors.insert(insert_at, "expression_restorer")
    if args.no_enhance and "face_enhancer" in processors:
        processors.remove("face_enhancer")

    swapper_model = args.swapper or cfg["processors"]["face_swapper_model"]
    enhancer_model = args.enhancer or cfg["processors"]["face_enhancer_model"]
    enhancer_blend = args.blend if args.blend is not None else cfg["processors"]["face_enhancer_blend"]
    selector_mode = args.face_selector or cfg["face_selection"]["mode"]
    ref_pos = args.ref_position if args.ref_position is not None else cfg["face_selection"]["reference_face_position"]
    ref_dist = args.ref_distance if args.ref_distance is not None else cfg["face_selection"]["reference_face_distance"]
    ref_frame = args.ref_frame if args.ref_frame is not None else cfg["face_selection"]["reference_frame_number"]
    occluder_model = args.occluder or cfg["face_mask"]["occluder_model"]
    mask_types = args.mask_types or cfg["face_mask"]["types"]

    cmd = [
        python_exe,
        str(FACEFUSION_DIR / "facefusion.py"),
        "headless-run",
        "--temp-path", str(temp_dir),
        "--jobs-path", str(jobs_dir),
        "--target-path", str(target_video),
        "--output-path", str(ff_output_video),
        "--execution-providers", *cfg["execution"]["providers"],
        "--execution-thread-count", str(cfg["execution"]["thread_count"]),
        "--video-memory-strategy", cfg["execution"]["video_memory_strategy"],
        "--processors", *processors,
        "--face-detector-model", det_model,
        "--face-detector-score", str(det_score),
        "--face-tracker-score", str(tracker_score),
        "--target-frame-amount", str(target_frame_amount),
        "--face-selector-mode", selector_mode,
        "--face-selector-order", cfg["face_selection"]["order"],
        "--reference-face-position", str(ref_pos),
        "--reference-face-distance", str(ref_dist),
        "--reference-frame-number", str(ref_frame),
        "--face-mask-types", *mask_types,
        "--face-occluder-model", occluder_model,
        "--face-mask-blur", str(cfg["face_mask"]["blur"]),
        "--output-video-encoder", cfg["output"]["video_encoder"],
        "--output-video-preset", cfg["output"]["video_preset"],
        "--output-video-quality", str(cfg["output"]["video_quality"]),
    ]
    if dfm_model_id:
        cmd.extend([
            "--deep-swapper-model", dfm_model_id,
            "--deep-swapper-morph", str(dfm_morph),
        ])
    else:
        cmd.extend([
            "--source-paths", *[str(p) for p in source_images],
            "--face-swapper-model", swapper_model,
            "--face-swapper-pixel-boost", cfg["processors"]["face_swapper_pixel_boost"],
        ])

    if "expression_restorer" in processors:
        cmd.extend([
            "--expression-restorer-model", "live_portrait",
            "--expression-restorer-factor", str(args.expr_factor),
        ])

    if "face_enhancer" in processors:
        cmd.extend([
            "--face-enhancer-model", enhancer_model,
            "--face-enhancer-blend", str(enhancer_blend),
        ])

    print("=" * 68)
    print(f"Mode            : {mode.upper()} (headless){' [PRO PIPELINE]' if args.pro else ''}")
    if dfm_model_id:
        print(f"Character DFM   : {dfm_model_id} (morph={dfm_morph})")
    else:
        print(f"Source images   : {len(source_images)} file(s) from {source_dir}")
    print(f"Target video    : {target_video}")
    print(f"Output video    : {output_video}")
    print(f"Processors      : {', '.join(processors)}")
    print(f"Swapper / Enh.  : {dfm_model_id or swapper_model} / {enhancer_model if 'face_enhancer' in processors else 'OFF'} (blend={enhancer_blend})")
    print(f"Face selector   : mode={selector_mode}, pos={ref_pos}, dist={ref_dist}, frame={ref_frame}")
    print(f"Face mask       : types={mask_types}, occluder={occluder_model}, blur={cfg['face_mask']['blur']}")
    print(f"Post-stabilize  : {'YES (optical-flow deflicker)' if use_stabilize else 'NO'}")
    print("=" * 68)

    rc = subprocess.call(cmd, cwd=str(FACEFUSION_DIR), env=env)
    if rc != 0:
        if needs_vid_remux:
            ff_output_video.unlink(missing_ok=True)
        return rc

    if needs_vid_remux and ff_output_video.is_file():
        ffmpeg_exe = str(FFMPEG_BIN_DIR / "ffmpeg.exe") if (FFMPEG_BIN_DIR / "ffmpeg.exe").is_file() else "ffmpeg"
        remux_rc = subprocess.call(
            [ffmpeg_exe, "-y", "-i", str(ff_output_video), "-c", "copy", str(output_video)],
            env=env,
        )
        if remux_rc != 0:
            remux_rc = subprocess.call(
                [ffmpeg_exe, "-y", "-i", str(ff_output_video), "-c:v", "libx264", "-crf", "16", "-c:a", "aac", str(output_video)],
                env=env,
            )
        ff_output_video.unlink(missing_ok=True)
        if remux_rc != 0:
            return remux_rc

    if use_stabilize and output_video.is_file():
        stab_out = output_video.with_name(f"{output_video.stem}_stabilized.mp4")
        print("\nStarting Stage 3: Optical-Flow Temporal Stabilization...")
        return run_stabilize(
            output_video,
            stab_out,
            radius=args.stab_radius,
            strength=args.stab_strength,
            fb_sigma=args.stab_fb_sigma,
            color_sigma=args.stab_color_sigma,
        )

    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Self-contained Tool 1: Video & Still-Image FaceFusion + Deflicker runner.")
    sub = parser.add_subparsers(dest="mode", required=True)

    def add_shared_source_and_model_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--pro", action="store_true", help="Enable best quality pipeline (--curated + --restore-expr, plus --stabilize for video)")
        p.add_argument("--curated", action="store_true", help="Use curated + angle-augmented photos in inputs/source_faces_curated/")
        p.add_argument("--restore-expr", action="store_true", help="Enable live_portrait expression_restorer")
        p.add_argument("--expr-factor", type=int, default=80, help="expression_restorer factor 0-100 (default: 80)")
        p.add_argument("--source-dir", help="Override source faces folder path")
        p.add_argument("--source", nargs="+", help="Override specific source image path(s)")
        p.add_argument("--dfm-model", help="Use a saved reusable .dfm Character Template (via deep_swapper) instead of source photos")
        p.add_argument("--dfm-morph", type=int, default=100, help="deep_swapper morph strength 0-100 (default: 100)")
        p.add_argument("--limit", type=int, help="Use only the first N images in source folder")
        p.add_argument("--output", help="Custom output file path")
        p.add_argument("--tag", help="Label added to auto-generated output filename")
        p.add_argument("--swapper", help="Override face swapper model (e.g. hyperswap_1a_256, inswapper_128_fp16)")
        p.add_argument("--enhancer", help="Override face enhancer model (e.g. gpen_bfr_512, codeformer)")
        p.add_argument("--blend", type=int, help="Override face enhancer blend (0-100)")
        p.add_argument("--no-enhance", action="store_true", help="Disable face_enhancer")
        p.add_argument("--face-selector", choices=["many", "one", "reference"], help="Override face selector mode")
        p.add_argument("--ref-position", type=int, help="Reference face index (default: 0)")
        p.add_argument("--occluder", choices=["xseg_1", "xseg_2", "xseg_3"], help="Override single occluder model")
        p.add_argument("--mask-types", nargs="+", choices=["box", "occlusion", "area", "region"], help="Override face mask types")

    def add_video_swap_args(p: argparse.ArgumentParser) -> None:
        add_shared_source_and_model_args(p)
        p.add_argument("--video", help="Override target video filename (in inputs/target_videos/) or path")
        p.add_argument("--stabilize", action="store_true", help="Run optical-flow temporal deflicker on rendered video")
        p.add_argument("--stab-radius", type=int, default=2, help="Stabilizer neighbor radius (default: 2)")
        p.add_argument("--stab-strength", type=float, default=0.55, help="Stabilizer blend strength 0.2-0.9 (default: 0.55)")
        p.add_argument("--stab-fb-sigma", type=float, default=1.6, help="Stabilizer occlusion flow tolerance px (default: 1.6)")
        p.add_argument("--stab-color-sigma", type=float, default=18.0, help="Stabilizer color tolerance (default: 18.0)")
        p.add_argument("--tracker-score", type=float, help="Override face tracker score (0.0-0.5)")
        p.add_argument("--ref-distance", type=float, help="Reference face similarity distance (0.0-1.0)")
        p.add_argument("--ref-frame", type=int, help="Reference frame number (default: 0)")

    add_video_swap_args(sub.add_parser("test", help="Run face swap on test_clip_10s.mp4"))
    add_video_swap_args(sub.add_parser("full", help="Run face swap on full_video.mp4"))

    img_p = sub.add_parser("image", help="Swap face onto a single still image or a folder of target images")
    add_shared_source_and_model_args(img_p)
    img_p.add_argument("--target", help="Target image file or folder (default: ../inputs/target_images/)")
    img_p.add_argument("--quality", type=int, help="Output image quality 0-100 (default: 95)")

    prep_p = sub.add_parser("prepare", help="Curate sharpest photos + synthesize missing angles via live_portrait")
    prep_p.add_argument("--source-dir", default="../inputs/source_faces", help="Raw source photos folder")
    prep_p.add_argument("--out-dir", default="../inputs/source_faces_curated", help="Curated output folder")
    prep_p.add_argument("--min-side", type=int, default=300, help="Minimum width/height px (default: 300)")
    prep_p.add_argument("--max-keep", type=int, default=12, help="Max top sharp real photos to keep (default: 12)")
    prep_p.add_argument("--no-synth", action="store_true", help="Only curate real photos, skip angle synthesis")

    stab_p = sub.add_parser("stabilize", help="Run occlusion-aware optical-flow temporal deflicker on an existing .mp4")
    stab_p.add_argument("input", help="Input .mp4 path")
    stab_p.add_argument("-o", "--output", help="Output .mp4 path")
    stab_p.add_argument("--radius", type=int, default=2, help="Neighbor frame radius (default: 2)")
    stab_p.add_argument("--strength", type=float, default=0.55, help="Blend strength 0.2-0.9 (default: 0.55)")
    stab_p.add_argument("--fb-sigma", type=float, default=1.6, help="Occlusion flow tolerance px (default: 1.6)")
    stab_p.add_argument("--color-sigma", type=float, default=18.0, help="Color tolerance (default: 18.0)")

    ui_p = sub.add_parser("ui", help="Launch local FaceFusion Web UI")
    ui_p.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    ui_p.add_argument("--swapper", help="Override face swapper model")
    ui_p.add_argument("--enhancer", help="Override face enhancer model")
    ui_p.add_argument("--blend", type=int, help="Override face enhancer blend (0-100)")
    ui_p.add_argument("--face-selector", choices=["many", "one", "reference"], help="Override face selector mode")
    ui_p.add_argument("--ref-position", type=int, help="Reference face index")
    ui_p.add_argument("--ref-distance", type=float, help="Reference face distance")
    ui_p.add_argument("--ref-frame", type=int, help="Reference frame number")

    mt_p = sub.add_parser("make-test", help="Trim a fresh test_clip_10s.mp4 from full_video.mp4")
    mt_p.add_argument("--start", default="00:00:00", help="Start timestamp (HH:MM:SS, default: 00:00:00)")
    mt_p.add_argument("--duration", type=int, default=10, help="Clip duration in seconds (default: 10)")

    dl_p = sub.add_parser("download", help="Pre-download models for offline usage")
    dl_p.add_argument("--scope", choices=["lite", "full"], default="lite", help="Download scope (default: lite)")

    sub.add_parser("check", help="Verify local GPU (CUDA), portable FFmpeg, OpenCV DIS flow, and inputs")

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config()
    if args.mode == "check":
        return run_check(cfg)
    if args.mode == "make-test":
        return make_test_clip(cfg, args.start, args.duration)
    if args.mode == "prepare":
        return run_prepare(args, cfg)
    if args.mode == "image":
        return run_image_swap(args, cfg)
    if args.mode == "stabilize":
        inp = Path(args.input)
        if not inp.is_absolute():
            inp = PROJECT_ROOT / inp
        out = Path(args.output) if args.output else None
        if out and not out.is_absolute():
            out = PROJECT_ROOT / out
        return run_stabilize(inp, out, args.radius, args.strength, args.fb_sigma, args.color_sigma)
    return run_facefusion(args.mode, args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
