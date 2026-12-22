"""Local CUDA DLL preloading and offline ONNX model discovery for Tool 5."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

TOOL_ROOT = Path(__file__).resolve().parent.parent
DEEPREALS_ROOT = TOOL_ROOT.parent
LOCAL_MODELS_DIR = TOOL_ROOT / "models"
FF_MODELS_DIR = DEEPREALS_ROOT / "facefusion_tool" / "facefusion" / ".assets" / "models"
VFX_MODELS_DIR = DEEPREALS_ROOT / "video_fx_tool" / "models"

REQUIRED_OPTION_A_MODELS = (
    "yoloface_8n.onnx",
    "2dfan4.onnx",
    "arcface_w600k_r50.onnx",
    "xseg_3.onnx",
    "live_portrait_feature_extractor.onnx",
    "live_portrait_motion_extractor.onnx",
    "live_portrait_eye_retargeter.onnx",
    "live_portrait_lip_retargeter.onnx",
    "live_portrait_stitcher.onnx",
    "live_portrait_generator.onnx",
)


def preload_local_cuda_dlls() -> List[str]:
    """Register local NVIDIA CUDA 13 / cuDNN 9 DLL directories before importing onnxruntime."""
    search_roots = [
        TOOL_ROOT / ".venv" / "Lib" / "site-packages" / "nvidia",
        DEEPREALS_ROOT / "facefusion_tool" / ".venv" / "Lib" / "site-packages" / "nvidia",
        DEEPREALS_ROOT / "video_fx_tool" / ".venv" / "Lib" / "site-packages" / "nvidia",
    ]
    dll_dirs: List[str] = []
    seen = set()
    for root in search_roots:
        if not root.is_dir():
            continue
        for dll in root.rglob("*.dll"):
            d = str(dll.parent)
            if d not in seen:
                seen.add(d)
                dll_dirs.append(d)
    for d in dll_dirs:
        try:
            os.add_dll_directory(d)
        except Exception:
            pass
    if dll_dirs:
        os.environ["PATH"] = os.pathsep.join(dll_dirs) + os.pathsep + os.environ.get("PATH", "")
    return dll_dirs


def resolve_model_path(filename: str) -> Path:
    """Locate a local ONNX model across Tool 5, Tool 1, and Tool 3 (100% offline)."""
    for base in (LOCAL_MODELS_DIR, FF_MODELS_DIR, VFX_MODELS_DIR):
        cand = base / filename
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Offline ONNX model '{filename}' not found in {LOCAL_MODELS_DIR}, {FF_MODELS_DIR}, or {VFX_MODELS_DIR}."
    )


def resolve_all_option_a_models() -> Dict[str, Path]:
    return {name: resolve_model_path(name) for name in REQUIRED_OPTION_A_MODELS}
