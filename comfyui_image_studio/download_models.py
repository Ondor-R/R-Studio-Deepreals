#!/usr/bin/env python3
"""
One-time offline model downloader for Tool 2: comfyui_image_studio.
Downloads open, ungated Qwen-Image-Edit-2511 (GGUF Q4_K_M + Qwen2.5-VL FP8 + VAE + 4-step Lightning LoRA)
directly into ComfyUI/models/ so all future runs work 100% offline.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

STUDIO_ROOT = Path(__file__).resolve().parent
MODELS_DIR = STUDIO_ROOT / "ComfyUI" / "models"

MODELS = [
    {
        "name": "Qwen-Image-Edit-2511 GGUF (Q4_K_M, ~12.8 GB)",
        "repo_id": "unsloth/Qwen-Image-Edit-2511-GGUF",
        "filename": "qwen-image-edit-2511-Q4_K_M.gguf",
        "dest": MODELS_DIR / "diffusion_models" / "qwen-image-edit-2511-Q4_K_M.gguf",
        "optional": False,
    },
    {
        "name": "Qwen2.5-VL-7B Text Encoder (FP8 scaled, ~9.4 GB)",
        "repo_id": "Comfy-Org/Qwen-Image_ComfyUI",
        "filename": "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
        "dest": MODELS_DIR / "text_encoders" / "qwen_2.5_vl_7b_fp8_scaled.safetensors",
        "optional": False,
    },
    {
        "name": "Qwen-Image VAE (~254 MB)",
        "repo_id": "Comfy-Org/Qwen-Image_ComfyUI",
        "filename": "split_files/vae/qwen_image_vae.safetensors",
        "dest": MODELS_DIR / "vae" / "qwen_image_vae.safetensors",
        "optional": False,
    },
    {
        "name": "Qwen-Image-Edit-2511 Lightning 4-Step LoRA (~850 MB)",
        "repo_id": "lightx2v/Qwen-Image-Edit-2511-Lightning",
        "filename": "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
        "dest": MODELS_DIR / "loras" / "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
        "optional": True,
    },
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Download open Qwen-Image-Edit-2511 models into ComfyUI/models/.")
    parser.add_argument("--skip-lora", action="store_true", help="Skip 4-step Lightning LoRA download")
    args = parser.parse_args()

    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    cache_dir = STUDIO_ROOT / ".hf_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    for item in MODELS:
        if args.skip_lora and item["optional"]:
            continue
        dest: Path = item["dest"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_file() and dest.stat().st_size > 1_000_000:
            print(f"[SKIP] Already downloaded: {dest.name} ({dest.stat().st_size / (1024**3):.2f} GB)")
            continue

        print(f"\n[DOWNLOAD] {item['name']}")
        print(f"  Repo : {item['repo_id']} :: {item['filename']}")
        downloaded = hf_hub_download(
            repo_id=item["repo_id"],
            filename=item["filename"],
            cache_dir=str(cache_dir),
        )
        # Copy/move resolved file cleanly to exact ComfyUI model path
        shutil.copy2(downloaded, dest)
        print(f"  Saved -> {dest} ({dest.stat().st_size / (1024**3):.2f} GB)")

    # Remove duplicate HF cache blobs once files are safely placed in ComfyUI/models/
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)

    print("\nAll required Tool 2 models are ready for 100% offline image editing!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
