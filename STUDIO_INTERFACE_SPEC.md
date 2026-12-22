# Deepreals Studio — Tool Command Registry & Interface Blueprint

> **Status:** ALL 4 TOOLS BUILT & VERIFIED OFFLINE (`studio_app` is ready at `http://127.0.0.1:7870`).  
> Launch via `D:\Deepreals\studio_app\launch_studio.bat` or `D:\Deepreals\studio_app\.venv\Scripts\python.exe D:\Deepreals\studio_app\run_studio.py`.

---

## 1. Shared Workspace Layout (`D:\Deepreals\`)

```text
D:\Deepreals\
├── inputs\                         # Optional CLI default inputs folder
├── outputs\                        # Centralized permanent outputs across ALL tools
│   ├── images\                     # All still-image renders (Tool 1, Tool 2, Tool 3)
│   ├── videos\                     # All final & FX video renders (Tool 1, Tool 3)
│   └── tests\                      # Quick test clip renders (Tool 1)
├── facefusion_tool\                # TOOL 1 [DONE] — Video & Still-Image Face Swap + Deflicker
├── comfyui_image_studio\           # TOOL 2 [DONE] — Still-Image Clothes, Poses, Hair & Accessories
├── video_fx_tool\                  # TOOL 3 [DONE] — Multi-Anchor Video/Image Accessories & Hair Recolor
├── studio_app\                     # TOOL 4 [DONE] — Offline 2-Tab Web UI (Temporary Session Inputs)
└── STUDIO_INTERFACE_SPEC.md        # This file
```

---

## 2. Studio App Ephemeral Session Flow (`studio_app`)

* **Starts 100% Empty Every Launch:** All UI inputs (face photos, target images/videos, optional clothes, poses, extra reference, accessories) live in `studio_app\.session\` and are **automatically wiped on startup and exit** (plus a **Clear Session** button).
* **4 Clean Tabs:** **Studio** (upload dropzones + description boxes + clickable titles/labels + optional Output Filename + controls + live job runner), **Outputs** (configured outputs gallery), **Guide / Dictionary** (7 structured tool/settings sections with official source links, parameter subsections, and `← Back to Studio` buttons), and **Settings** (custom storage paths with native Windows **Browse...** folder picker, startup toggles, and default pipeline presets saved in `studio_app\settings.json`).
* **Visual-Only Inputs (Zero Typing Prompts):** Clothes, Pose, Hair Reference(s) (1–4 photos of a hairstyle / person with that hair), Extra Reference, and any Transparent PNG/WebP Accessory (hat, glasses, earrings, necklace, mask, forehead gem) are all drag-and-drop / click-to-browse boxes with thumbnail preview + `✕` remove.

---

## 3. Tool 1 — `facefusion_tool` [READY]

* **Root:** `D:\Deepreals\facefusion_tool`
* **Python Executable:** `D:\Deepreals\facefusion_tool\.venv\Scripts\python.exe`
* **Entrypoint:** `run_swap.py` | **Config:** `config.json`

| Action | Command |
| :--- | :--- |
| **Health Check** | `run_swap.py check` |
| **Prepare / Curate Sources** | `run_swap.py prepare [--source-dir <dir>] [--out-dir <dir>] [--min-side 300] [--max-keep 12] [--no-synth]` |
| **Swap Test / Full Video (Pro)** | `run_swap.py test\|full --pro [--video <file>] [--source-dir <dir>] [--output <path>] [--tag <name>] ...` |
| **Swap Still Image(s) (Pro)** | `run_swap.py image --pro [--target <img_or_dir>] [--source-dir <dir>] [--output <path>] ...` |
| **Optical-Flow Deflicker** | `run_swap.py stabilize <input.mp4> [-o <out.mp4>] [--radius 2] [--strength 0.55]` |

---

## 4. Tool 2 — `comfyui_image_studio` [READY]

* **Root:** `D:\Deepreals\comfyui_image_studio`
* **Python Executable:** `D:\Deepreals\comfyui_image_studio\.venv\Scripts\python.exe`
* **Entrypoint:** `run_image_edit.py`

| Action | Command |
| :--- | :--- |
| **Health Check** | `run_image_edit.py check` |
| **Edit Still Image** | `run_image_edit.py edit --target <img1> [--clothes <img2>] [--pose <img3>] [--hair-ref <h1> [<h2>...]] [--ref <img4>] [--faceswap] [--output <path>]` |
| **ComfyUI Local Web UI** | `run_image_edit.py ui [--no-browser]` |

---

## 5. Tool 3 — `video_fx_tool` [READY]

* **Root:** `D:\Deepreals\video_fx_tool`
* **Python Executable:** `D:\Deepreals\video_fx_tool\.venv\Scripts\python.exe`
* **Entrypoint:** `run_video_fx.py`

| Action | Command |
| :--- | :--- |
| **Health Check** | `run_video_fx.py check` |
| **Apply Video / Image FX** | `run_video_fx.py apply --video <mp4>\|--image <img> [--accessory <png>] [--accessory-type eyes\|head\|ears\|left_ear\|right_ear\|neck\|mouth\|forehead] [--accessory-scale 1.0] [--accessory-x-offset 0.0] [--accessory-y-offset 0.0] [--hair-color <preset\|#hex>] [--hair-strength 0.6] [--no-occlusion] [--stabilize] [--output <path>]` |

---

## 6. Tool 4 — `studio_app` [READY]

* **Root:** `D:\Deepreals\studio_app`
* **Python Executable:** `D:\Deepreals\studio_app\.venv\Scripts\python.exe`
* **Launch:** `launch_studio.bat` or `run_studio.py` (`http://127.0.0.1:7870`)

| Endpoint | Purpose |
| :--- | :--- |
| `GET /` | Serves the 4-tab offline Studio UI (`Studio`, `Outputs`, `Guide / Dictionary`, `Settings`) |
| `GET /api/status` | Live health check for Tools 1–3 and configured outputs directory |
| `GET /api/settings` / `POST /api/settings` / `reset` / `browse-folder` | Read/save/reset `settings.json` (custom storage paths + default Studio presets) and open native Windows folder picker |
| `GET /api/session` | Returns current temporary session inputs (100% empty on startup) |
| `POST /api/session/upload` / `create-batch` / `clear` | Upload temporary files into `.session/`, add multi-subject face batches, or wipe the session |
| `GET /api/outputs` | Unified gallery of `D:\Deepreals\outputs\` (`images`, `videos`, `tests`) |
| `POST /api/video/detect-faces` | Local `yoloface_8n.onnx` face detection + thumbnails on any uploaded session video |
| `POST /api/jobs/run` / `GET /api/jobs/current` / `POST /api/jobs/cancel` | Chained offline job runner with live logs & full process-tree cancel |
