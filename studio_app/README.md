# Tool 4 — Deepreals Studio (`studio_app`)

Unified **100% local, 100% offline** web interface connecting all three Deepreals tools with **temporary per-session inputs**, optional custom output filenames, and permanent outputs in `D:\Deepreals\outputs\`.

- **Server URL:** `http://127.0.0.1:7870` (localhost-only; zero external network requests or CDNs)
- **Temporary Session Inputs:** Every launch starts **100% empty** — all uploaded face photos, target images, target videos, clothes, poses, and accessories live in `studio_app\.session\` and are **automatically wiped on startup and shutdown** (plus a one-click **Clear Session** button).
- **Permanent Outputs:** Finished renders save cleanly (one final file per run) to `D:\Deepreals\outputs\` (`images\`, `videos\`, `tests\`), using your optional custom **Output Filename** or an automatic timestamp name.
- **Private Storage Excluded:** `D:\Deepreals\data_racks` is strictly blocked (`HTTP 403`) and untouched.

---

## Quick Launch

### Option A — Double-Click Launcher (Windows Explorer)
Double-click:
```
D:\Deepreals\studio_app\launch_studio.bat
```

### Option B — VS Code Terminal
```powershell
cd D:\Deepreals\studio_app
.\.venv\Scripts\python.exe run_studio.py
```

---

## Interface Overview (4 Tabs)

### 1. **Studio Tab**
- **1. Face Source Photos (Temporary):** Drop 1 or more face photos, click **+ Add Batch** for multi-subject video swaps, or click **Prepare & Synthesize Angles** (curated photos stay temporary inside `.session\`).
- **2. Output Type & Target (`Still Image` vs `Video`):**
  - **Still Image Mode:** Drop 1+ target image(s), plus optional visual reference boxes for **Clothes**, **Pose**, **Hair Reference(s)** (1–4 photos of hair or a person with that hair), and **Extra Reference** (Tool 2 · Qwen-Image-Edit — zero typing prompts needed), plus optional **Tool 1 Face Swap**.
  - **Video Mode:** Drop a target video, optionally **Cut Clip** directly from your uploaded video, click **Detect Subjects in Frame** to map 1 or multiple subjects to session face batches, plus **Single-Subject Lock** and **Reference Distance**.
- **3. Optional Accessories & Quality Controls:**
  - **Upload-Only Accessory Box (Tool 3):** Drop any transparent PNG/WebP accessory (hat, glasses, earrings, necklace, mask, forehead gem) and pick its placement anchor (`eyes`, `head`, `ears`, `left_ear`, `right_ear`, `neck`, `mouth`, `forehead`) + `Scale`, `X-Offset`, `Y-Offset`, and `Occlusion Mask`.
  - **FaceFusion & Deflicker Sliders (Tool 1):** Swapper, Enhancer + Blend, Occluder (`xseg_3/2/1`), Expression Restorer, and Optical-Flow Deflicker.
  - **Optional Output Filename:** Name your finished image/video directly before clicking **Run Pipeline** (auto-named if left blank).
- **Live Job Runner:** Real-time logs, progress bar, full process-tree **Cancel Job**, and instant output preview.

### 2. **Outputs Tab (`D:\Deepreals\outputs\`)**
- Unified gallery of rendered images and videos across `outputs\images\`, `outputs\videos\`, and `outputs\tests\`, with inline playback, one-click Deflicker, and Delete.

### 3. **Guide / Dictionary Tab**
- Structured reference organized into 7 sections (**Face Sources & LivePortrait**, **Still-Image Edit / ComfyUI + Qwen**, **Video & Multi-Subject Mapping**, **Multi-Anchor Accessory Overlay**, **Swapper / Enhancer / Occluder / Deflicker**, **Job Runner & Privacy**, and **Settings & Storage Paths**), each with official upstream source links and parameter subsections.
- Every section title and key setting label on the **Studio** and **Settings** tabs is clickable and jumps straight to its matching dictionary entry with an accent highlight and a **← Back to Studio** button.

### 4. **Settings Tab (`studio_app\settings.json`)**
- Configure custom **Outputs Folder**, **Temporary Session Folder**, **Temporary Work Folder**, and **Tools 1–3** locations using the native Windows **Browse...** folder picker with live `OK / MISSING` status checks.
- Toggle **Auto-clear temporary session on startup** and **Auto-open browser on launch**.
- Set default Studio presets (Swapper, Face Enhancer, Blend, Occluder, Expression Restorer, Deflicker + Strength, Image Scale, 4-Step LoRA) with one-click **Save Settings** and **Reset to Defaults**.
