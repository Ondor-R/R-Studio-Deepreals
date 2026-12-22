# Deepreals (R-STUDIO)

**A 100% local, offline-first modular AI media workstation** uniting four isolated GPU inference/training engines behind a single lightweight FastAPI web studio (`http://127.0.0.1:7870`).

![Deepreals R-STUDIO Overview](portfolio_exports/R-STUDIO-Hero-03-Dual-Band-Split.png)

> **Privacy-First & Offline:** Every tool runs strictly on your local machine with telemetry disabled (`HF_HUB_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, `GRADIO_ANALYTICS_ENABLED=False`). Uploaded Studio inputs live in a temporary session folder (`.session/`) that is automatically cleared on startup and shutdown.

---

## Features & Modular Architecture

Each engine runs in its own isolated Python virtual environment (`.venv`) so CUDA/PyTorch/ONNX Runtime versions never conflict:

| Module | Directory | Purpose |
| :--- | :--- | :--- |
| **Tool 1 — FaceSwap + Deflicker** | [`facefusion_tool/`](facefusion_tool/) | Video & still-image face swapping via FaceFusion, sharp-photo curation, LivePortrait angle synthesis, and occlusion-aware DIS optical-flow temporal deflicker (`pipeline/stabilize_video.py`). |
| **Tool 2 — Image Studio** | [`comfyui_image_studio/`](comfyui_image_studio/) | Offline still-image editing (clothes, pose, hairstyle references, accessories, text instructions) powered by ComfyUI + Qwen-Image-Edit-2511 (GGUF `Q4_K_M`) + 4-Step Lightning LoRA, with optional chaining into Tool 1. |
| **Tool 3 — Video/Image FX** | [`video_fx_tool/`](video_fx_tool/) | GPU-accelerated 68-landmark (`yoloface_8n` + `2dfan4`) multi-anchor transparent PNG/WebP accessory overlay (`eyes`, `head`, `ears`, `left_ear`, `right_ear`, `neck`, `mouth`, `forehead`) with `xseg_3` occlusion masking and `bisenet_resnet_34` temporal hair recoloring. |
| **Tool 4 — R-STUDIO Web UI** | [`studio_app/`](studio_app/) | Unified localhost-only FastAPI web interface (zero external CDNs, bundled SIL OFL fonts) with ephemeral session uploads, multi-subject video face detection, live job runner & full process-tree cancel, outputs gallery, interactive Help/Dictionary, and configurable Settings. |
| **Tool 5 — Character Forge** | [`character_forge_tool/`](character_forge_tool/) | 3D-aware multi-angle face dataset synthesizer (LivePortrait canonical volumes + ArcFace identity filter + XSeg masks) and native PyTorch reusable `.dfm` character trainer & ONNX exporter compatible with FaceFusion's `deep_swapper`. |

<details>
<summary>More UI Previews (Light & Dark Bands)</summary>

![Editorial Light UI](portfolio_exports/R-STUDIO-Hero-01-Editorial-Light.png)
![Cyberpunk Dark UI](portfolio_exports/R-STUDIO-Hero-02-Cyberpunk-Dark.png)

</details>

---

## Repository Layout

Only original orchestration code, pipeline utilities, configs, static UI assets, and documentation are tracked in Git. Third-party repositories, AI model weights, virtual environments, portable binaries, and user media are excluded via [`.gitignore`](.gitignore).

```text
Deepreals/
├── facefusion_tool/          # Tool 1: FaceFusion CLI wrapper, source curation & DIS optical-flow deflicker
│   ├── config.json
│   ├── requirements.txt
│   ├── run_swap.py
│   └── pipeline/
│       ├── prepare_sources.py
│       └── stabilize_video.py
├── comfyui_image_studio/     # Tool 2: Headless ComfyUI + Qwen-Image-Edit-2511 runner & model downloader
│   ├── download_models.py
│   ├── requirements.txt
│   └── run_image_edit.py
├── video_fx_tool/            # Tool 3: 68-landmark accessory tracker & hair recolor engine
│   ├── requirements.txt
│   ├── run_video_fx.py
│   └── fx/engine.py
├── studio_app/               # Tool 4: Local FastAPI web UI (auto-generates settings.json on first launch)
│   ├── app.py
│   ├── detect_frame_faces.py
│   ├── launch_studio.bat
│   ├── requirements.txt
│   ├── run_studio.py
│   └── static/
├── character_forge_tool/     # Tool 5: 3D angle pack synthesizer & native PyTorch .dfm trainer
│   ├── requirements.txt
│   ├── run_forge.py
│   └── forge/
├── portfolio_exports/        # Synthetic UI showcase mockups
├── STUDIO_INTERFACE_SPEC.md  # Detailed API & CLI reference
├── LICENSE                   # MIT License (original code only)
└── README.md
```

---

## System Requirements

- **OS:** Windows 10 / 11 (64-bit) *(the Python engines are portable to Linux with minor path adjustments, while `launch_studio.bat` and the native folder picker in Settings target Windows)*.
- **GPU:** NVIDIA RTX GPU with updated CUDA drivers.
  - **8 GB+ VRAM:** Sufficient for Tool 1 (FaceSwap), Tool 3 (Video FX), and Tool 5 Angle Pack.
  - **16 GB VRAM + 32 GB System RAM (Recommended):** Required for smooth local execution of Tool 2 (Qwen-Image-Edit-2511 GGUF `Q4_K_M` + Qwen2.5-VL-7B FP8) and Tool 5 `.dfm` training. Tested on an **NVIDIA GeForce RTX 5060 Ti (16 GB)**.
- **Software:**
  - **Python 3.11 – 3.13** (64-bit)
  - **Git**
  - **FFmpeg** (`ffmpeg` and `ffprobe`)
- **Disk Space:** ~35–45 GB free after installing virtual environments, upstream engines, and offline AI models (~23 GB for Tool 2 Qwen models, ~2–3 GB for Tool 1/3 ONNX models).

---

## Setup Guide

Clone this repository first:

```powershell
git clone https://github.com/<your-username>/<your-repo-name>.git Deepreals
cd Deepreals
```

Because each engine is isolated, you can set up all tools or only the ones you plan to use.

### 1. Tool 1 — `facefusion_tool` (FaceSwap + Deflicker)

1. Clone upstream [FaceFusion](https://github.com/facefusion/facefusion) inside `facefusion_tool/`:
   ```powershell
   cd facefusion_tool
   git clone https://github.com/facefusion/facefusion.git facefusion
   ```
2. Install FFmpeg: download a Windows build of FFmpeg and place `ffmpeg.exe` and `ffprobe.exe` into `facefusion_tool\tools\ffmpeg\bin\` (or install FFmpeg globally in your system `PATH`).
3. Create the virtual environment and install dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\pip.exe install -r requirements.txt
   ```
   *(If your GPU/driver uses CUDA 12 instead of CUDA 13, adjust the `onnxruntime-gpu` and `nvidia-cudnn-*` packages in `requirements.txt` accordingly.)*
4. Pre-download FaceFusion ONNX models for offline use and verify CUDA execution:
   ```powershell
   .\.venv\Scripts\python.exe run_swap.py download --scope full
   .\.venv\Scripts\python.exe run_swap.py check
   cd ..
   ```

### 2. Tool 2 — `comfyui_image_studio` (Offline Image Editing)

1. Clone upstream [ComfyUI](https://github.com/comfyanonymous/ComfyUI) and [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF):
   ```powershell
   cd comfyui_image_studio
   git clone https://github.com/comfyanonymous/ComfyUI.git ComfyUI
   git clone https://github.com/city96/ComfyUI-GGUF.git ComfyUI\custom_nodes\ComfyUI-GGUF
   ```
2. Create the virtual environment and install PyTorch (CUDA) + ComfyUI requirements:
   ```powershell
   python -m venv .venv
   # Use cu130 (recommended for RTX 50-series Blackwell) or cu128 depending on your NVIDIA driver:
   .\.venv\Scripts\pip.exe install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
   .\.venv\Scripts\pip.exe install -r ComfyUI\requirements.txt gguf huggingface-hub websocket-client
   ```
3. Run the one-time offline model download (~23 GB total, ungated Hugging Face repos, resumable) and verify:
   ```powershell
   .\.venv\Scripts\python.exe run_image_edit.py download
   .\.venv\Scripts\python.exe run_image_edit.py check
   cd ..
   ```

### 3. Tool 3 — `video_fx_tool` (Multi-Anchor Accessories & Hair Recolor)

1. Create the virtual environment and install dependencies:
   ```powershell
   cd video_fx_tool
   python -m venv .venv
   .\.venv\Scripts\pip.exe install -r requirements.txt
   ```
2. Populate `video_fx_tool\models\` with the 4 required ONNX models (already downloaded in Tool 1 during Step 1.4):
   ```powershell
   mkdir models -Force
   foreach ($m in 'yoloface_8n.onnx','2dfan4.onnx','xseg_3.onnx','bisenet_resnet_34.onnx') {
     Copy-Item "..\facefusion_tool\facefusion\.assets\models\$m" "models\$m"
   }
   ```
3. Verify CUDA and model loading:
   ```powershell
   .\.venv\Scripts\python.exe run_video_fx.py check
   cd ..
   ```

### 4. Tool 5 — `character_forge_tool` (Optional: 3D Angle Pack & `.dfm` Trainer)

1. Create a lightweight virtual environment:
   ```powershell
   cd character_forge_tool
   python -m venv .venv
   ```
2. **Option A (Zero-Duplication Shared GPU Packages — Recommended):** Point Tool 5's `.venv` to Tool 1 & Tool 2's already-installed CUDA packages using a `.pth` file:
   ```powershell
   $root = (Resolve-Path ..).Path
   @(
     "$root\facefusion_tool\.venv\Lib\site-packages",
     "$root\comfyui_image_studio\.venv\Lib\site-packages"
   ) | Set-Content -Path ".venv\Lib\site-packages\deepreals_shared_gpu.pth" -Encoding ASCII
   ```
   **Option B (Standalone):** Install PyTorch + `requirements.txt` directly inside `character_forge_tool\.venv`.
3. *(Optional)* To accelerate `.dfm` training with transfer learning, place compatible DeepFaceLab pretrained model directories (e.g., `AMP_256_WF/` or `SAEHD_256_WF_LIAE_UDT/`) inside `character_forge_tool\pretrained\`.
4. Verify setup (automatically discovers ONNX models from Tool 1/3):
   ```powershell
   .\.venv\Scripts\python.exe run_forge.py check
   cd ..
   ```

### 5. Tool 4 — `studio_app` (Unified R-STUDIO Web UI)

1. Create the virtual environment and install lightweight web dependencies:
   ```powershell
   cd studio_app
   python -m venv .venv
   .\.venv\Scripts\pip.exe install -r requirements.txt
   ```
2. Launch Deepreals Studio:
   ```powershell
   .\.venv\Scripts\python.exe run_studio.py
   ```
   Or double-click [`studio_app\launch_studio.bat`](studio_app/launch_studio.bat).
3. Your browser opens automatically to **`http://127.0.0.1:7870`**. On first launch, `studio_app\settings.json` is automatically generated with your local repository paths and can be customized anytime in the **Settings** tab.

---

## Quick Usage

### Web UI (`studio_app`)
1. Open **`http://127.0.0.1:7870`**.
2. Upload temporary face source photo(s) (or load a saved `.dfm` character) and a target image or video.
3. Optionally add visual references (Clothes, Pose, Hair Reference, Transparent PNG Accessory) and adjust Swapper / Enhancer / Occluder / Deflicker controls.
4. Click **Run Pipeline** — finished renders are saved permanently in `outputs/` (`images/`, `videos/`, `tests/`, `characters/`, `angle_packs/`).

### Direct CLI Examples
Each engine also works standalone from its own folder:
- **Tool 1:** `.venv\Scripts\python.exe run_swap.py image --pro --target photo.jpg --source-dir my_faces`
- **Tool 2:** `.venv\Scripts\python.exe run_image_edit.py edit --target photo.png --clothes jacket.png --faceswap`
- **Tool 3:** `.venv\Scripts\python.exe run_video_fx.py apply --video clip.mp4 --accessory hat.png --accessory-type head --hair-color burgundy`
- **Tool 5:** `.venv\Scripts\python.exe run_forge.py angles --source-dir my_faces --name my_char --count 72`

See each tool's individual `README.md` and [`STUDIO_INTERFACE_SPEC.md`](STUDIO_INTERFACE_SPEC.md) for full CLI flags and API endpoints.

---

## Responsible Use & Legal Notice

This software is provided strictly for lawful, ethical, and consensual creative, educational, VFX, and research workflows. You are solely responsible for ensuring you have explicit permission and legal rights for any faces, images, videos, outfits, or third-party assets you process. Do not use this project to create non-consensual imagery, impersonation, fraud, or any unlawful content.

---

## Third-Party Projects, Models & Licenses

The original orchestration scripts, pipeline utilities, and R-STUDIO web UI in this repository are released under the [MIT License](LICENSE). Third-party engines, models, binaries, and fonts are **not** relicensed by this repository and remain subject to their respective upstream licenses:

- **FaceFusion** — [github.com/facefusion/facefusion](https://github.com/facefusion/facefusion) *(cloned separately during setup)*
- **ComfyUI** — [github.com/comfyanonymous/ComfyUI](https://github.com/comfyanonymous/ComfyUI) *(GPL-3.0; cloned separately during setup)*
- **ComfyUI-GGUF** — [github.com/city96/ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) *(Apache-2.0; cloned separately during setup)*
- **Qwen-Image-Edit-2511 / Qwen2.5-VL / Lightning LoRA** — downloaded directly from Hugging Face (`unsloth/Qwen-Image-Edit-2511-GGUF`, `Comfy-Org/Qwen-Image_ComfyUI`, `lightx2v/Qwen-Image-Edit-2511-Lightning`) under their respective model licenses
- **DeepFaceLab Architecture Compatibility** — `character_forge_tool` implements clean-room PyTorch layers compatible with DFL AMP / SAEHD `.dfm` ONNX format; pretrained weights are not included in this repository
- **FFmpeg** — [ffmpeg.org](https://ffmpeg.org/) *(LGPL/GPL; installed separately)*
- **Bundled UI Fonts** (`studio_app/static/fonts/`): **Amatic SC**, **JetBrains Mono**, **League Gothic**, and **Space Grotesk** — open-source fonts licensed under the **SIL Open Font License 1.1 (OFL-1.1)**
