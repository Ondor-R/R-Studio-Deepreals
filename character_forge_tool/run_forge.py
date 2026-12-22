#!/usr/bin/env python3
"""
Tool 5: Character Forge (D:\\Deepreals\\character_forge_tool) — 100% Local & Offline.
  - check       : Verify CUDA GPU, PyTorch cu128, ONNX export, and local 3D ONNX models.
  - angles      : Option A — 3D-Aware Multi-Angle Pack Generator (aligned dfl_whole_face + xseg_3 masks).
  - train       : Option C1 — Native PyTorch RTX 5060 Ti reusable .dfm Character Trainer + ONNX exporter.
  - export      : Export any saved training checkpoint immediately into a FaceFusion-ready .dfm file.
  - extract-dst : Extract aligned generic_dst faces from a local video to enrich universal .dfm training.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from forge.models_env import preload_local_cuda_dlls, resolve_all_option_a_models

TOOL_ROOT = Path(__file__).resolve().parent
DEEPREALS_ROOT = TOOL_ROOT.parent


def run_check() -> int:
    preload_local_cuda_dlls()
    import cv2
    import onnx
    import onnxruntime as ort
    import scipy
    import torch

    print("=== Tool 5 (character_forge_tool) Self-Check ===")
    print(f"Python venv     : {sys.executable}")
    print(f"PyTorch         : {torch.__version__} | CUDA={torch.cuda.is_available()} | BF16={torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False}")
    if torch.cuda.is_available():
        print(f"GPU             : {torch.cuda.get_device_name(0)}")
    print(f"ONNX / ORT      : onnx {onnx.__version__} / ort {ort.__version__}")
    print(f"OpenCV / SciPy  : {cv2.__version__} / {scipy.__version__}")
    models = resolve_all_option_a_models()
    for name, path in models.items():
        mb = path.stat().st_size / (1024 * 1024)
        print(f"Model           : {name:38s} -> OK ({mb:5.1f} MB)")
    sess = ort.InferenceSession(str(models["live_portrait_feature_extractor.onnx"]), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    print(f"Active GPU test : {sess.get_providers()}")
    return 0


def run_angles(args: argparse.Namespace) -> int:
    preload_local_cuda_dlls()
    from forge.angle_engine import AngleForgeEngine

    src_dir = Path(args.source_dir).resolve() if args.source_dir else None
    src_videos = [Path(v).resolve() for v in (args.source_videos or [])]
    if not src_dir and not src_videos:
        raise SystemExit("ERROR: Provide --source-dir, --source-videos, or both.")
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (DEEPREALS_ROOT / "outputs" / "angle_packs" / args.name).resolve()
    engine = AngleForgeEngine(use_cuda=not args.cpu)
    engine.generate_angle_pack(
        source_dir=src_dir,
        out_dir=out_dir,
        name=args.name,
        target_count=args.count,
        yaw_max=args.yaw_max,
        pitch_max=args.pitch_max,
        with_expressions=not args.no_expressions,
        lighting_aug=args.lighting_aug,
        min_identity=args.min_id,
        align_size=args.size,
        max_bases=args.max_bases,
        source_videos=src_videos,
        video_step_sec=args.video_step,
        video_max_faces=args.video_max_frames,
    )
    return 0


def run_train(args: argparse.Namespace) -> int:
    preload_local_cuda_dlls()
    from forge.dfm_trainer import train_character_dfm

    src_dir = Path(args.source_dir).resolve() if args.source_dir else None
    src_videos = [Path(v).resolve() for v in (args.source_videos or [])]
    if not src_dir and not src_videos:
        raise SystemExit("ERROR: Provide --source-dir, --source-videos, or both.")
    ckpt_dir = Path(args.checkpoint_dir).resolve() if args.checkpoint_dir else (DEEPREALS_ROOT / "outputs" / "checkpoints" / args.name).resolve()
    out_dfm = Path(args.out_dfm).resolve() if args.out_dfm else (DEEPREALS_ROOT / "outputs" / "characters" / f"{args.name}.dfm").resolve()
    dst_dir = Path(args.generic_dst).resolve() if args.generic_dst else (TOOL_ROOT / "generic_dst").resolve()
    pre_dir = Path(args.pretrained).resolve() if args.pretrained else None

    train_character_dfm(
        name=args.name,
        source_dir=src_dir,
        checkpoint_dir=ckpt_dir,
        out_dfm_path=out_dfm,
        generic_dst_dir=dst_dir,
        resolution=args.resolution,
        target_iters=args.iters,
        batch_size=args.batch_size,
        lr=args.lr,
        save_every=args.save_every,
        preview_every=args.preview_every,
        resume=not args.fresh,
        source_videos=src_videos,
        video_step_sec=args.video_step,
        video_max_faces=args.video_max_frames,
        pretrained_dir=pre_dir,
        two_stage=not args.no_two_stage,
        polish_ratio=args.polish_ratio,
    )
    return 0


def run_export(args: argparse.Namespace) -> int:
    preload_local_cuda_dlls()
    from forge.dfm_trainer import export_checkpoint_to_dfm

    ckpt_dir = Path(args.checkpoint_dir).resolve()
    ckpt_file = ckpt_dir / "checkpoint.pt" if ckpt_dir.is_dir() else ckpt_dir
    out_dfm = Path(args.out_dfm).resolve()
    thumb = ckpt_file.parent / "thumb.jpg"
    export_checkpoint_to_dfm(ckpt_file, out_dfm, preview_src_img=thumb if thumb.is_file() else None)
    return 0


def run_extract_dst(args: argparse.Namespace) -> int:
    preload_local_cuda_dlls()
    from forge.dfm_trainer import extract_dst_from_video

    extract_dst_from_video(
        video_path=Path(args.video).resolve(),
        out_dir=Path(args.out_dir).resolve(),
        max_frames=args.max_frames,
        step_sec=args.step_sec,
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tool 5: Offline Character Forge (Option A 3D Angles + Option C1 .dfm Trainer).")
    sub = parser.add_subparsers(dest="mode", required=True)

    sub.add_parser("check", help="Verify CUDA GPU, PyTorch cu128, ONNX export, and local 3D ONNX models")

    ap = sub.add_parser("angles", help="Option A: Generate 3D-aware multi-angle face pack + xseg_3 masks")
    ap.add_argument("--source-dir", default=None, help="Optional folder of input photos of the person")
    ap.add_argument("--source-videos", nargs="+", default=None, help="Optional 1+ local training videos (.mp4/.mov/.mkv) of the person")
    ap.add_argument("--video-step", type=float, default=0.35, help="Sample interval in seconds for training videos (default: 0.35)")
    ap.add_argument("--video-max-frames", type=int, default=120, help="Max identity-verified faces extracted from training videos (default: 120)")
    ap.add_argument("--name", required=True, help="Character / angle pack name")
    ap.add_argument("--out-dir", help="Output folder (default: D:/Deepreals/outputs/angle_packs/<name>)")
    ap.add_argument("--count", type=int, default=72, help="Target number of 3D-synthesized angles (default: 72)")
    ap.add_argument("--yaw-max", type=float, default=48.0, help="Max yaw angle degrees (default: 48)")
    ap.add_argument("--pitch-max", type=float, default=20.0, help="Max pitch angle degrees (default: 20)")
    ap.add_argument("--no-expressions", action="store_true", help="Disable smile/gaze/mouth expression variety")
    ap.add_argument("--lighting-aug", action="store_true", help="Apply subtle lighting/exposure augmentation")
    ap.add_argument("--min-id", type=float, default=0.45, help="Minimum ArcFace cosine similarity filter (default: 0.45)")
    ap.add_argument("--size", type=int, default=512, help="Aligned crop resolution (default: 512)")
    ap.add_argument("--max-bases", type=int, default=4, help="Max sharpest base photos for 3D volumes (default: 4)")
    ap.add_argument("--cpu", action="store_true", help="Force CPU execution")

    tp = sub.add_parser("train", help="Option C1: Train reusable .dfm character template (PyTorch GPU -> ONNX .dfm)")
    tp.add_argument("--name", required=True, help="Character template name")
    tp.add_argument("--source-dir", default=None, help="Optional input photos folder or Option A Angle Pack folder")
    tp.add_argument("--source-videos", nargs="+", default=None, help="Optional 1+ local training videos (.mp4/.mov/.mkv) of the person")
    tp.add_argument("--video-step", type=float, default=0.35, help="Sample interval in seconds for training videos (default: 0.35)")
    tp.add_argument("--video-max-frames", type=int, default=240, help="Max identity-verified faces extracted from training videos (default: 240)")
    tp.add_argument("--checkpoint-dir", help="Checkpoint directory (default: outputs/checkpoints/<name>)")
    tp.add_argument("--out-dfm", help="Output .dfm path (default: outputs/characters/<name>.dfm)")
    tp.add_argument("--generic-dst", help="Optional generic multi-person faceset folder for universal dst branch")
    tp.add_argument("--pretrained", default=None, help="Optional DFL pretrained model folder (AMP or SAEHD LIAE-UDT)")
    tp.add_argument("--resolution", type=int, choices=[224, 256, 320], default=224, help="Model resolution (224, 256, or 320)")
    tp.add_argument("--iters", type=int, default=20000, help="Target training iterations (default: 20000)")
    tp.add_argument("--batch-size", type=int, default=8, help="Training batch size (default: 8)")
    tp.add_argument("--lr", type=float, default=None, help="AdamW learning rate (auto: 5e-5 pretrained, 1.5e-4 scratch)")
    tp.add_argument("--no-two-stage", action="store_true", help="Disable 2-Stage (Warp -> Polish) schedule")
    tp.add_argument("--polish-ratio", type=float, default=0.25, help="Fraction of final iterations run in Polish stage (default: 0.25)")
    tp.add_argument("--save-every", type=int, default=500, help="Checkpoint save interval (default: 500)")
    tp.add_argument("--preview-every", type=int, default=250, help="Live preview refresh interval (default: 250)")
    tp.add_argument("--fresh", action="store_true", help="Ignore existing checkpoint and train from scratch")

    ep = sub.add_parser("export", help="Export an existing training checkpoint directly to a .dfm file")
    ep.add_argument("--checkpoint-dir", required=True, help="Path to checkpoint directory or checkpoint.pt")
    ep.add_argument("--out-dfm", required=True, help="Output .dfm file path")

    dp = sub.add_parser("extract-dst", help="Extract aligned faces from a video into generic_dst")
    dp.add_argument("--video", required=True, help="Local video file")
    dp.add_argument("--out-dir", required=True, help="Destination generic_dst folder")
    dp.add_argument("--max-frames", type=int, default=240, help="Max faces to extract (default: 240)")
    dp.add_argument("--step-sec", type=float, default=0.5, help="Sample interval in seconds (default: 0.5)")

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.mode == "check":
        return run_check()
    if args.mode == "angles":
        return run_angles(args)
    if args.mode == "train":
        return run_train(args)
    if args.mode == "export":
        return run_export(args)
    if args.mode == "extract-dst":
        return run_extract_dst(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
