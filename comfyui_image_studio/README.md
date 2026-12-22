# Tool 2: ComfyUI Image Studio (Offline Clothes, Poses, Hair & Glasses)

Self-contained, 100% local & offline still-image editing engine inside `D:\Deepreals\comfyui_image_studio\`, powered by **ComfyUI + Qwen-Image-Edit-2511 (GGUF `Q4_K_M`) + 4-Step Lightning LoRA** on your **NVIDIA RTX 5060 Ti (16 GB VRAM)**.

* **Isolated `.venv`:** PyTorch `2.11.0+cu128` (native Blackwell `sm_120`) + ComfyUI + `ComfyUI-GGUF` (never conflicts with Tool 1).
* **Native Multi-Image Editing:** Pass a base target photo + up to 2 sub-source reference images (clothes, pose, glasses/style) + natural-language instructions.
* **Automatic Tool 1 Chaining (`--faceswap`):** Optionally chains any edited image straight into Tool 1 (`facefusion_tool\run_swap.py image --pro`) to lock your facial identity at the end.

---

## 1. One-Time Offline Model Download (~23 GB Total)

Run once with internet ON (fully resumable if interrupted — already-downloaded files are skipped automatically):

```powershell
cd D:\Deepreals\comfyui_image_studio
.\.venv\Scripts\python.exe run_image_edit.py download
```

Downloads 4 open, ungated models into `ComfyUI\models\`:
1. `diffusion_models\qwen-image-edit-2511-Q4_K_M.gguf` (~12.8 GB)
2. `text_encoders\qwen_2.5_vl_7b_fp8_scaled.safetensors` (~9.4 GB)
3. `vae\qwen_image_vae.safetensors` (~254 MB)
4. `loras\Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors` (~850 MB)

Once downloaded, disconnect from the internet anytime — `run_image_edit.py` forces `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.

---

## 2. Quick Commands (Run from `D:\Deepreals\comfyui_image_studio`)

```powershell
# Health check (PyTorch RTX 5060 Ti CUDA, ComfyUI, GGUF node, model files)
.\.venv\Scripts\python.exe run_image_edit.py check

# Change hair & add glasses via text
.\.venv\Scripts\python.exe run_image_edit.py edit --target photo.png --hair "long wavy black hair" --glasses "thin round black glasses" --tag hair_glasses

# Transfer hairstyle from 1 or multiple reference photo(s) (hair or person wearing that hair) + auto Face Swap
.\.venv\Scripts\python.exe run_image_edit.py edit --target photo.png --hair-ref hair_front.png hair_side.png --faceswap --tag new_hair

# Swap clothes using a reference image from D:\Deepreals\inputs\outfits\ + auto Face Swap (Tool 1)
.\.venv\Scripts\python.exe run_image_edit.py edit --target photo.png --clothes jacket.png --faceswap --tag outfit1

# Change BOTH pose (from D:\Deepreals\inputs\poses\) AND clothes (from D:\Deepreals\inputs\outfits\) + auto Face Swap
.\.venv\Scripts\python.exe run_image_edit.py edit --target photo.png --clothes dress.png --pose pose1.png --faceswap --tag combo1

# Higher-quality 20-step render (disables 4-step Lightning LoRA)
.\.venv\Scripts\python.exe run_image_edit.py edit --target photo.png --clothes jacket.png --no-lora --tag hq

# Open ComfyUI's native local Web UI (http://127.0.0.1:8188, 100% offline)
.\.venv\Scripts\python.exe run_image_edit.py ui
```

---

## 3. Rebuilding `.venv` Later (if ever needed)

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\pip.exe install -r ComfyUI\requirements.txt gguf huggingface-hub websocket-client
.\.venv\Scripts\python.exe run_image_edit.py check
```
