# Tool 3: Video FX Tool (Offline Multi-Anchor Accessories & Hair Recolor)

Self-contained, 100% local & offline GPU-accelerated video & still-image face FX engine inside `D:\Deepreals\video_fx_tool\`.

* **Any Transparent PNG/WebP Accessory (`--accessory` + `--accessory-type`):** Tracks 68 facial landmarks (`yoloface_8n` + `2dfan4`) with velocity-adaptive temporal smoothing (zero jitter), native aspect-ratio preservation, ambient lighting match, soft drop shadow, and optional **`xseg_3` occlusion masking** so hands/objects pass naturally in front.
* **Supported Placement Anchors (`--accessory-type`):**
  * `eyes` — Glasses, sunglasses, eyewear (3D yaw perspective foreshortening)
  * `head` — Hat, cap, crown, headband, tiara
  * `ears` — Pair of earrings (auto-mirrored on both ears with yaw-visibility fade)
  * `left_ear` / `right_ear` — Single earring
  * `neck` — Necklace, choker, scarf, bowtie
  * `mouth` — Face mask, mustache, lower-face accessory
  * `forehead` — Forehead gem, sticker
* **Temporal-Smoothed Hair Recoloring (`--hair-color`):** Segments hair via `bisenet_resnet_34` (class 17) with temporal mask smoothing and luminance-preserving CIELAB recoloring.

---

## Quick Commands (Run from `D:\Deepreals\video_fx_tool`)

```powershell
# Health check (CUDA 13 ONNX, local models, FFmpeg, anchor slots)
.\.venv\Scripts\python.exe run_video_fx.py check

# Add a hat to a video (transparent PNG)
.\.venv\Scripts\python.exe run_video_fx.py apply --video my_clip.mp4 --accessory my_hat.png --accessory-type head --tag hat

# Add a pair of earrings to a video
.\.venv\Scripts\python.exe run_video_fx.py apply --video my_clip.mp4 --accessory hoop.png --accessory-type ears --tag earrings

# Add glasses with fine-tuning (scale, x/y nudge, smoothing)
.\.venv\Scripts\python.exe run_video_fx.py apply --video my_clip.mp4 --accessory shades.png --accessory-type eyes --accessory-scale 1.05 --accessory-y-offset 0.03

# Recolor hair + add accessory + optional Tool 1 optical-flow deflicker
.\.venv\Scripts\python.exe run_video_fx.py apply --video my_clip.mp4 --accessory beret.png --accessory-type head --hair-color burgundy --stabilize --tag combo

# Also works on still images!
.\.venv\Scripts\python.exe run_video_fx.py apply --image portrait.png --accessory necklace.png --accessory-type neck
```

**Built-in Hair Presets:** `auburn`, `black`, `blonde`, `blue`, `brown`, `burgundy`, `chestnut`, `copper`, `emerald`, `jet_black`, `midnight_blue`, `platinum`, `red`, `rose_pink`, `silver`, `violet` (or pass any `#RRGGBB` hex color).
