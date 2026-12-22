# Tool 1: FaceFusion Engine (`facefusion_tool`)

Self-contained, 100% local & offline-capable **Video + Still-Image** face swapping, source curation, `live_portrait` angle synthesis, and occlusion-aware optical-flow deflicker inside `D:\Deepreals\`.

---

## 1. Folder Structure inside `D:\Deepreals\`

```text
D:\Deepreals\
├── inputs\                         # Centralized inputs across all Deepreals tools
│   ├── source_faces\               # Default raw face photos
│   ├── source_faces_curated\       # Auto-curated sharp photos + synthesized angles
│   ├── face_batches\               # Named face batches created in Studio UI
│   ├── target_images\              # Target still images
│   ├── target_videos\              # Target videos (test_clip_10s.mp4, full_video.mp4, ...)
│   ├── outfits\                    # Clothes references
│   ├── poses\                      # Pose references
│   └── accessories\                # Transparent PNG glasses
├── outputs\                        # Centralized outputs across all Deepreals tools
│   ├── images\                     # All still-image outputs
│   ├── videos\                     # All final & FX video outputs
│   └── tests\                      # Quick test clip renders
└── facefusion_tool\                # Tool 1 (own .venv + portable FFmpeg + FaceFusion)
    ├── pipeline\
    │   ├── prepare_sources.py      # Stage 1: sharp-photo curation + live_portrait angle synthesis
    │   └── stabilize_video.py      # Stage 3: occlusion-aware optical-flow deflicker
    ├── facefusion\                 # Local FaceFusion code & cached models (.assets/models/)
    ├── tools\ffmpeg\bin\           # Portable ffmpeg.exe & ffprobe.exe
    ├── .venv\                      # Isolated Python + local CUDA 13 / cuDNN 9 DLLs
    ├── config.json                 # Core FaceFusion baseline settings
    ├── run_swap.py                 # Unified CLI for video, still images, curation & deflicker
    ├── requirements.txt            # Reproducible Python + CUDA 13 dependency list
    └── README.md                   # This guide
```

---

## 2. Quick Commands (Run from `D:\Deepreals\facefusion_tool`)

### Step 1 — Curate Source Photos & Synthesize Missing Angles
Run once whenever you change photos in `D:\Deepreals\inputs\source_faces\` (or pass any custom folder via `--source-dir`):
```powershell
.\.venv\Scripts\python.exe run_swap.py prepare

# Or prepare a custom face folder:
.\.venv\Scripts\python.exe run_swap.py prepare --source-dir D:\path\to\faces
```

### Step 2A — Video Face Swap (3-Stage Pro Anti-Flicker Pipeline)
```powershell
# Quick 10s test (curated + expression_restorer + optical-flow deflicker)
.\.venv\Scripts\python.exe run_swap.py test --pro --tag v1

# Full video render
.\.venv\Scripts\python.exe run_swap.py full --pro --tag final

# Use a custom video path
.\.venv\Scripts\python.exe run_swap.py test --pro --video D:\path\to\my_clip.mp4 --tag custom_test
```

### Step 2B — Still-Image Face Swap (Single Image or Whole Folder)
```powershell
# Batch-swap ALL images in inputs\target_images\ -> outputs\images\
.\.venv\Scripts\python.exe run_swap.py image --pro --tag batch1

# Swap a single still image (checks inputs\target_images\ or explicit path)
.\.venv\Scripts\python.exe run_swap.py image --pro --target portrait.png --tag portrait

# Swap using a custom face folder
.\.venv\Scripts\python.exe run_swap.py image --target portrait.png --source-dir D:\path\to\faces --tag custom

# Swap multiple people in a group photo (all faces) or pick a specific face index
.\.venv\Scripts\python.exe run_swap.py image --pro --target group.jpg --face-selector many
.\.venv\Scripts\python.exe run_swap.py image --pro --target group.jpg --face-selector one --ref-position 1
```

### Step 3 — Helpful Utilities
```powershell
# Health check (verifies CUDA 13 GPU, portable FFmpeg, OpenCV DIS flow & inputs)
.\.venv\Scripts\python.exe run_swap.py check

# Cut a fresh 10-second test_clip_10s.mp4 after replacing full_video.mp4
.\.venv\Scripts\python.exe run_swap.py make-test --start 00:00:05 --duration 10

# Run optical-flow deflicker standalone on ANY already-rendered .mp4
.\.venv\Scripts\python.exe run_swap.py stabilize outputs\tests\my_clip.mp4 --strength 0.65

# Open local FaceFusion Web UI (http://127.0.0.1:7860, analytics disabled)
.\.venv\Scripts\python.exe run_swap.py ui
```

---

## 3. Offline Privacy & Rebuilding `.venv`

* **100% Offline:** All required models (`hyperswap_1a_256`, `gpen_bfr_512`, `xseg_3`, `live_portrait`, `yoloface_8n`, `2dfan4`, `arcface`, `bisenet_resnet_34`) are already cached locally in `facefusion\.assets\models\`. Disconnect from the internet anytime — every command runs strictly offline on your RTX 5060 Ti.
* **Rebuilding `.venv` later if needed:**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\pip.exe install -r requirements.txt
  .\.venv\Scripts\python.exe run_swap.py check
  ```
