#!/usr/bin/env python3
"""
Flexible, self-contained CLI for Tool 2: comfyui_image_studio (inside D:\\Deepreals).
Offline still-image editing (clothes, poses, hair, glasses, general instructions) powered by
ComfyUI + Qwen-Image-Edit-2511 (GGUF Q4_K_M + 4-step Lightning LoRA), with optional
automatic chaining into Tool 1 (FaceFusion) for final facial identity locking.

Usage:
  .venv\\Scripts\\python.exe run_image_edit.py check
  .venv\\Scripts\\python.exe run_image_edit.py download
  .venv\\Scripts\\python.exe run_image_edit.py edit --target photo.png --hair "long wavy black hair" --glasses "thin round black glasses"
  .venv\\Scripts\\python.exe run_image_edit.py edit --target photo.png --clothes jacket.png --faceswap
  .venv\\Scripts\\python.exe run_image_edit.py edit --target photo.png --pose pose1.png --clothes dress.png --faceswap
  .venv\\Scripts\\python.exe run_image_edit.py ui
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image

STUDIO_ROOT = Path(__file__).resolve().parent
DEEPREALS_ROOT = STUDIO_ROOT.parent.resolve()
COMFY_DIR = STUDIO_ROOT / "ComfyUI"
MODELS_DIR = COMFY_DIR / "models"
INPUTS_DIR = DEEPREALS_ROOT / "inputs"
OUTPUTS_DIR = DEEPREALS_ROOT / "outputs" / "images"
VENV_PYTHON = STUDIO_ROOT / ".venv" / "Scripts" / "python.exe"
TOOL1_DIR = DEEPREALS_ROOT / "facefusion_tool"

UNET_NAME = "qwen-image-edit-2511-Q4_K_M.gguf"
CLIP_NAME = "qwen_2.5_vl_7b_fp8_scaled.safetensors"
VAE_NAME = "qwen_image_vae.safetensors"
LORA_NAME = "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"

COMFY_HOST = "127.0.0.1"
COMFY_PORT = 8188


def resolve_python() -> str:
    return str(VENV_PYTHON) if VENV_PYTHON.is_file() else sys.executable


def build_offline_env(allow_network: bool = False) -> dict:
    env = os.environ.copy()
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["DO_NOT_TRACK"] = "1"
    if not allow_network:
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
    return env


def resolve_asset(raw: str, subdirs: List[Path]) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    if (STUDIO_ROOT / p).is_file():
        return (STUDIO_ROOT / p).resolve()
    for base in subdirs:
        candidate = base / p
        if candidate.is_file():
            return candidate.resolve()
    return (STUDIO_ROOT / p).resolve()


def run_check() -> int:
    print("=== Tool 2 (comfyui_image_studio) Self-Check ===")
    print(f"Python venv     : {resolve_python()}")
    print(f"ComfyUI         : {'OK' if (COMFY_DIR / 'main.py').is_file() else 'MISSING'}")
    print(f"ComfyUI-GGUF    : {'OK' if (COMFY_DIR / 'custom_nodes' / 'ComfyUI-GGUF' / 'nodes.py').is_file() else 'MISSING'}")
    print(f"Shared inputs   : {INPUTS_DIR} ({'OK' if INPUTS_DIR.is_dir() else 'missing'})")
    print(f"Shared outputs  : {OUTPUTS_DIR}")
    print(f"Tool 1 link     : {TOOL1_DIR} ({'OK' if (TOOL1_DIR / 'run_swap.py').is_file() else 'not found'})")

    required_files = [
        ("UNet GGUF", MODELS_DIR / "diffusion_models" / UNET_NAME),
        ("Text Encoder", MODELS_DIR / "text_encoders" / CLIP_NAME),
        ("VAE", MODELS_DIR / "vae" / VAE_NAME),
        ("4-Step LoRA", MODELS_DIR / "loras" / LORA_NAME),
    ]
    for label, path in required_files:
        if path.is_file():
            size_gb = path.stat().st_size / (1024 ** 3)
            print(f"Model ({label:12s}): OK ({size_gb:.2f} GB)")
        else:
            print(f"Model ({label:12s}): MISSING -> run `run_image_edit.py download`")

    probe = (
        "import torch; "
        "print('PyTorch         :', torch.__version__, 'CUDA:', torch.cuda.is_available()); "
        "print('GPU             :', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
    )
    return subprocess.call([resolve_python(), "-c", probe], env=build_offline_env())


def is_comfy_ready(host: str = COMFY_HOST, port: int = COMFY_PORT) -> bool:
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/system_stats", timeout=2) as resp:
            return resp.status == 200
    except Exception:
        return False


def start_comfy_server(host: str = COMFY_HOST, port: int = COMFY_PORT) -> subprocess.Popen:
    log_path = STUDIO_ROOT / ".comfy_server.log"
    log_file = open(log_path, "wb")
    cmd = [
        resolve_python(),
        str(COMFY_DIR / "main.py"),
        "--listen", host,
        "--port", str(port),
        "--disable-auto-launch",
        "--offline",
        "--disable-partner-nodes",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(COMFY_DIR),
        env=build_offline_env(allow_network=False),
        stdout=log_file,
        stderr=log_file,
    )
    for _ in range(180):
        if proc.poll() is not None:
            log_file.close()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
            raise RuntimeError(f"ComfyUI exited early (rc={proc.returncode}):\n{tail}")
        if is_comfy_ready(host, port):
            return proc
        time.sleep(1.0)
    proc.terminate()
    raise TimeoutError("Timed out waiting for local ComfyUI server to start.")


def compute_target_dimensions(img_path: Path, max_side: int) -> Tuple[int, int]:
    with Image.open(img_path) as im:
        w, h = im.size
    ratio = w / max(h, 1)
    # Match total area to max_side^2 while preserving aspect ratio and rounding to multiple of 16
    tw = max(256, round(math.sqrt(max_side * max_side * ratio) / 16) * 16)
    th = max(256, round(math.sqrt(max_side * max_side / ratio) / 16) * 16)
    return tw, th


def build_hair_reference_sheet(paths: List[Path], ts: str) -> Tuple[Path, bool]:
    """Return single hair photo directly, or tile 2-4 photos into a crisp multi-angle reference sheet."""
    if len(paths) == 1:
        return paths[0], False

    imgs: List[Image.Image] = []
    for p in paths[:4]:
        with Image.open(p) as im:
            imgs.append(im.convert("RGB"))

    n = len(imgs)
    cols = 2
    rows = 1 if n == 2 else 2
    cell = 512
    canvas = Image.new("RGB", (cols * cell, rows * cell), (32, 32, 36))
    for idx, im in enumerate(imgs):
        im.thumbnail((cell - 16, cell - 16), Image.LANCZOS)
        r, c = divmod(idx, cols)
        ox = c * cell + (cell - im.width) // 2
        oy = r * cell + (cell - im.height) // 2
        canvas.paste(im, (ox, oy))

    comfy_in = COMFY_DIR / "input"
    comfy_in.mkdir(parents=True, exist_ok=True)
    sheet_path = comfy_in / f"t_hair_sheet_{ts}.png"
    canvas.save(sheet_path, format="PNG")
    return sheet_path, True


def build_instruction_prompt(args: argparse.Namespace, img2_role: Optional[str], img3_role: Optional[str], include_text: bool = True) -> str:
    parts: List[str] = []

    if img2_role == "clothes":
        parts.append("Replace the clothing on the person in Picture 1 with the exact outfit shown in Picture 2.")
    elif img2_role == "pose":
        parts.append("Change the body pose of the person in Picture 1 to match the pose shown in Picture 2.")
    elif img2_role == "hair":
        parts.append("Replace the hair of the person in Picture 1 with the exact hairstyle, hair length, volume, bangs, texture, and hair color shown in Picture 2, ignoring the face and clothing in Picture 2.")
    elif img2_role == "hair_multi":
        parts.append("Replace the hair of the person in Picture 1 with the exact hairstyle, hair length, volume, bangs, texture, and hair color shown across the multiple reference views in Picture 2, ignoring the faces and clothing in Picture 2.")
    elif img2_role == "ref":
        parts.append("Apply the visual style/item from Picture 2 onto the person in Picture 1.")

    if img3_role == "clothes":
        parts.append("Also wear the outfit shown in Picture 3.")
    elif img3_role == "pose":
        parts.append("Also match the body pose shown in Picture 3.")
    elif img3_role == "hair":
        parts.append("Also replace the hair of the person in Picture 1 with the exact hairstyle, hair length, volume, texture, and color shown in Picture 3, ignoring the face and clothing in Picture 3.")
    elif img3_role == "hair_multi":
        parts.append("Also replace the hair of the person in Picture 1 with the exact hairstyle, hair length, volume, texture, and color shown across the reference views in Picture 3, ignoring the faces and clothing in Picture 3.")
    elif img3_role == "ref":
        parts.append("Also incorporate the reference item shown in Picture 3.")

    if include_text:
        if args.hair:
            parts.append(f"Change the hair of the person in Picture 1 to {args.hair}.")
        if args.glasses:
            parts.append(f"Add {args.glasses} naturally onto the face of the person in Picture 1.")
        if args.prompt:
            parts.append(args.prompt.strip())

    if not parts:
        raise ValueError("Provide at least one edit: --hair-ref, --clothes, --pose, --ref, --hair, --glasses, or --prompt.")

    parts.append("Keep the person's identity, natural lighting, shadows, skin texture, and background realistic and consistent with Picture 1.")
    return " ".join(parts)


def build_qwen_workflow(
    img1_name: str,
    img2_name: Optional[str],
    img3_name: Optional[str],
    prompt: str,
    width: int,
    height: int,
    steps: int,
    cfg: float,
    seed: int,
    use_lora: bool,
    filename_prefix: str,
) -> dict:
    wf: dict = {
        "1": {
            "class_type": "UnetLoaderGGUF",
            "inputs": {"unet_name": UNET_NAME},
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": CLIP_NAME, "type": "qwen_image"},
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": VAE_NAME},
        },
        "10": {
            "class_type": "LoadImage",
            "inputs": {"image": img1_name},
        },
    }

    model_ref = ["1", 0]
    if use_lora:
        wf["4"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_ref,
                "lora_name": LORA_NAME,
                "strength_model": 1.0,
            },
        }
        model_ref = ["4", 0]

    wf["5"] = {
        "class_type": "ModelSamplingAuraFlow",
        "inputs": {"model": model_ref, "shift": 3.0},
    }
    wf["6"] = {
        "class_type": "CFGNorm",
        "inputs": {"model": ["5", 0], "strength": 1.0},
    }

    pos_inputs: dict = {
        "clip": ["2", 0],
        "prompt": prompt,
        "vae": ["3", 0],
        "image1": ["10", 0],
    }
    neg_inputs: dict = {
        "clip": ["2", 0],
        "prompt": "",
        "vae": ["3", 0],
        "image1": ["10", 0],
    }

    if img2_name:
        wf["11"] = {"class_type": "LoadImage", "inputs": {"image": img2_name}}
        pos_inputs["image2"] = ["11", 0]
        neg_inputs["image2"] = ["11", 0]

    if img3_name:
        wf["12"] = {"class_type": "LoadImage", "inputs": {"image": img3_name}}
        pos_inputs["image3"] = ["12", 0]
        neg_inputs["image3"] = ["12", 0]

    wf["20"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": pos_inputs}
    wf["21"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": neg_inputs}
    wf["22"] = {
        "class_type": "EmptySD3LatentImage",
        "inputs": {"width": width, "height": height, "batch_size": 1},
    }
    wf["30"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["6", 0],
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "positive": ["20", 0],
            "negative": ["21", 0],
            "latent_image": ["22", 0],
            "denoise": 1.0,
        },
    }
    wf["31"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["30", 0], "vae": ["3", 0]},
    }
    wf["32"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["31", 0], "filename_prefix": filename_prefix},
    }
    return wf


def submit_and_wait(workflow: dict, host: str = COMFY_HOST, port: int = COMFY_PORT) -> Path:
    payload = json.dumps({"prompt": workflow}).encode("utf-8")
    req = urllib.request.Request(
        f"http://{host}:{port}/prompt",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    prompt_id = data["prompt_id"]
    print(f"Queued ComfyUI job {prompt_id} (running locally on GPU)...")

    t0 = time.time()
    while True:
        with urllib.request.urlopen(f"http://{host}:{port}/history/{prompt_id}", timeout=15) as resp:
            hist = json.loads(resp.read().decode("utf-8"))
        if prompt_id in hist:
            entry = hist[prompt_id]
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI execution error: {json.dumps(status, indent=2)}")
            outputs = entry.get("outputs", {})
            for node_out in outputs.values():
                if "images" in node_out and node_out["images"]:
                    img_info = node_out["images"][0]
                    subfolder = img_info.get("subfolder", "")
                    out_file = COMFY_DIR / "output" / subfolder / img_info["filename"]
                    print(f"ComfyUI finished in {time.time() - t0:.1f}s")
                    return out_file
            raise RuntimeError("ComfyUI finished without saving an output image.")
        time.sleep(1.0)


def stage_input_image(src: Path, prefix: str) -> str:
    comfy_in = COMFY_DIR / "input"
    comfy_in.mkdir(parents=True, exist_ok=True)
    staged_name = f"{prefix}_{src.name}"
    shutil.copy2(src, comfy_in / staged_name)
    return staged_name


def run_edit(args: argparse.Namespace) -> int:
    # Verify required models exist before starting
    for mpath in (
        MODELS_DIR / "diffusion_models" / UNET_NAME,
        MODELS_DIR / "text_encoders" / CLIP_NAME,
        MODELS_DIR / "vae" / VAE_NAME,
    ):
        if not mpath.is_file():
            print(f"ERROR: Missing model {mpath}. Run `run_image_edit.py download` first.")
            return 1

    use_lora = (not args.no_lora) and (MODELS_DIR / "loras" / LORA_NAME).is_file()
    steps = args.steps if args.steps is not None else (4 if use_lora else 20)
    cfg = args.cfg if args.cfg is not None else (1.0 if use_lora else 4.0)
    seed = args.seed if args.seed >= 0 else random.randint(1, 2**31 - 1)

    target_img = resolve_asset(
        args.target,
        [INPUTS_DIR / "target_images", INPUTS_DIR],
    )
    if not target_img.is_file():
        print(f"ERROR: Target image not found: {target_img}")
        return 1

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag_suffix = f"_{args.tag}" if args.tag else ""

    # Gather ALL optional visual reference images (clothes / pose / hair-ref / ref)
    # Chunked into passes of up to 2 references per ComfyUI pass so 3-4 references all work cleanly!
    refs: List[Tuple[str, Path]] = []
    if args.clothes:
        p = resolve_asset(args.clothes, [INPUTS_DIR / "outfits", INPUTS_DIR / "target_images"])
        if not p.is_file():
            print(f"ERROR: Clothes image not found: {p}")
            return 1
        refs.append(("clothes", p))
    if args.pose:
        p = resolve_asset(args.pose, [INPUTS_DIR / "poses", INPUTS_DIR / "target_images"])
        if not p.is_file():
            print(f"ERROR: Pose image not found: {p}")
            return 1
        refs.append(("pose", p))
    if args.hair_ref:
        hair_paths: List[Path] = []
        for raw_hp in args.hair_ref:
            hp = resolve_asset(raw_hp, [INPUTS_DIR / "target_images", INPUTS_DIR])
            if not hp.is_file():
                print(f"ERROR: Hair reference image not found: {hp}")
                return 1
            hair_paths.append(hp)
        sheet_p, is_multi = build_hair_reference_sheet(hair_paths, ts)
        refs.append(("hair_multi" if is_multi else "hair", sheet_p))
    if args.ref:
        p = resolve_asset(args.ref, [INPUTS_DIR / "accessories", INPUTS_DIR / "target_images"])
        if not p.is_file():
            print(f"ERROR: Reference image not found: {p}")
            return 1
        refs.append(("ref", p))

    # Build passes (at least 1 pass even if text-only; 2 refs per pass when visual refs are present)
    passes: List[List[Tuple[str, Path]]] = [refs[i : i + 2] for i in range(0, len(refs), 2)] or [[]]
    width, height = compute_target_dimensions(target_img, args.size)

    print("=" * 68)
    print("Mode            : TOOL 2 IMAGE EDIT (Qwen-Image-Edit-2511, 100% offline)")
    print(f"Target image    : {target_img} -> output {width}x{height}")
    for r_idx, (role, rpath) in enumerate(refs, 1):
        print(f"Visual ref #{r_idx}   : [{role}] {rpath}")
    print(f"Passes          : {len(passes)} | steps={steps}, cfg={cfg}, lora={'ON (4-step)' if use_lora else 'OFF'}, seed={seed}")
    print(f"Chain Tool 1    : {'YES (--faceswap)' if args.faceswap else 'NO'}")
    print("=" * 68)

    started_here: Optional[subprocess.Popen] = None
    if not is_comfy_ready():
        print("Starting local ComfyUI backend (offline, 127.0.0.1:8188)...")
        started_here = start_comfy_server()

    cur_input = target_img
    comfy_out: Optional[Path] = None
    try:
        for p_idx, batch in enumerate(passes, 1):
            img2_role = batch[0][0] if len(batch) >= 1 else None
            img3_role = batch[1][0] if len(batch) >= 2 else None
            prompt = build_instruction_prompt(args, img2_role, img3_role, include_text=(p_idx == len(passes)))
            print(f"[Pass {p_idx}/{len(passes)}] Prompt: {prompt}")

            staged_1 = stage_input_image(cur_input, f"t1_p{p_idx}_{ts}")
            staged_2 = stage_input_image(batch[0][1], f"t2_p{p_idx}_{ts}") if len(batch) >= 1 else None
            staged_3 = stage_input_image(batch[1][1], f"t3_p{p_idx}_{ts}") if len(batch) >= 2 else None

            wf = build_qwen_workflow(
                img1_name=staged_1,
                img2_name=staged_2,
                img3_name=staged_3,
                prompt=prompt,
                width=width,
                height=height,
                steps=steps,
                cfg=cfg,
                seed=seed + (p_idx - 1),
                use_lora=use_lora,
                filename_prefix=f"edit_{target_img.stem}{tag_suffix}_p{p_idx}_{ts}",
            )
            comfy_out = submit_and_wait(wf)
            cur_input = comfy_out
    finally:
        if started_here is not None and not args.keep_server:
            started_here.terminate()
            try:
                started_here.wait(timeout=10)
            except subprocess.TimeoutExpired:
                started_here.kill()

    assert comfy_out is not None

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.output:
        final_edit_out = Path(args.output)
        if not final_edit_out.is_absolute():
            final_edit_out = (STUDIO_ROOT / final_edit_out).resolve()
        final_edit_out.parent.mkdir(parents=True, exist_ok=True)
    else:
        final_edit_out = OUTPUTS_DIR / f"{target_img.stem}{tag_suffix}_{ts}.png"

    shutil.copy2(comfy_out, final_edit_out)
    print(f"Edited image saved -> {final_edit_out}")

    if args.faceswap:
        tool1_py = TOOL1_DIR / ".venv" / "Scripts" / "python.exe"
        tool1_script = TOOL1_DIR / "run_swap.py"
        if not tool1_py.is_file() or not tool1_script.is_file():
            print(f"ERROR: Tool 1 not found at {TOOL1_DIR}")
            return 1
        swap_ext = final_edit_out.suffix.lower() or ".png"
        swapped_out = final_edit_out.with_name(f"{final_edit_out.stem}_faceswapped{swap_ext}")
        swap_cmd = [
            str(tool1_py),
            str(tool1_script),
            "image",
            "--pro",
            "--target", str(final_edit_out),
            "--output", str(swapped_out),
        ]
        if args.source_dir:
            swap_cmd.extend(["--source-dir", args.source_dir])
        print(f"\nChaining into Tool 1 (FaceFusion) -> {swapped_out}")
        return subprocess.call(swap_cmd, cwd=str(TOOL1_DIR))

    return 0


def run_ui(args: argparse.Namespace) -> int:
    cmd = [
        resolve_python(),
        str(COMFY_DIR / "main.py"),
        "--listen", COMFY_HOST,
        "--port", str(COMFY_PORT),
        "--offline",
        "--disable-partner-nodes",
    ]
    if not args.no_browser:
        cmd.append("--auto-launch")
    print(f"Launching local ComfyUI Web UI at http://{COMFY_HOST}:{COMFY_PORT} (100% offline)...")
    return subprocess.call(cmd, cwd=str(COMFY_DIR), env=build_offline_env(allow_network=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tool 2: Offline ComfyUI + Qwen-Image-Edit-2511 Studio.")
    sub = parser.add_subparsers(dest="mode", required=True)

    sub.add_parser("check", help="Verify PyTorch RTX 5060 Ti CUDA, ComfyUI, GGUF node & models")

    dl_p = sub.add_parser("download", help="One-time download of open Qwen-Image-Edit-2511 models")
    dl_p.add_argument("--skip-lora", action="store_true", help="Skip 4-step Lightning LoRA")

    ed_p = sub.add_parser("edit", help="Edit a still image (clothes, pose, hair, glasses, prompt)")
    ed_p.add_argument("--target", required=True, help="Base target image (checks D:/Deepreals/inputs/target_images/)")
    ed_p.add_argument("--clothes", help="Optional outfit reference image (checks D:/Deepreals/inputs/outfits/)")
    ed_p.add_argument("--pose", help="Optional pose reference image (checks D:/Deepreals/inputs/poses/)")
    ed_p.add_argument("--hair-ref", nargs="+", help="Optional 1-4 hair reference photo(s) (hair or person with desired hairstyle)")
    ed_p.add_argument("--ref", help="Optional extra reference image (e.g. glasses/hair/style)")
    ed_p.add_argument("--hair", help="Hair edit description (e.g. 'long wavy black hair')")
    ed_p.add_argument("--glasses", help="Glasses/accessory description (e.g. 'thin gold round glasses')")
    ed_p.add_argument("--prompt", help="Custom natural-language edit instruction")
    ed_p.add_argument("--size", type=int, default=1024, help="Target resolution scale (default: 1024)")
    ed_p.add_argument("--steps", type=int, help="Diffusion steps (default: 4 with LoRA, 20 without)")
    ed_p.add_argument("--cfg", type=float, help="CFG scale (default: 1.0 with LoRA, 4.0 without)")
    ed_p.add_argument("--seed", type=int, default=-1, help="Random seed (-1 for random)")
    ed_p.add_argument("--no-lora", action="store_true", help="Disable 4-step LoRA for higher-step quality")
    ed_p.add_argument("--output", help="Custom output .png path")
    ed_p.add_argument("--tag", help="Label added to output filename")
    ed_p.add_argument("--faceswap", action="store_true", help="Automatically chain edited output into Tool 1 face swap")
    ed_p.add_argument("--source-dir", help="Face batch folder for --faceswap (e.g. inputs/source_faces)")
    ed_p.add_argument("--keep-server", action="store_true", help="Keep local ComfyUI server running after edit")

    ui_p = sub.add_parser("ui", help="Launch local ComfyUI Web UI (100% offline)")
    ui_p.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.mode == "check":
        return run_check()
    if args.mode == "download":
        cmd = [resolve_python(), str(STUDIO_ROOT / "download_models.py")]
        if args.skip_lora:
            cmd.append("--skip-lora")
        return subprocess.call(cmd, env=build_offline_env(allow_network=True))
    if args.mode == "edit":
        return run_edit(args)
    if args.mode == "ui":
        return run_ui(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
