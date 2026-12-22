# Tool 5: Character Forge (`D:\Deepreals\character_forge_tool`)

100% local & offline Character Forge engine for Deepreals Studio:
- **Option A (`angles`):** 3D-aware multi-angle face dataset synthesizer powered by local LivePortrait 3D canonical feature volumes + `yoloface_8n` + `2dfan4` + `arcface_w600k_r50` identity filtering + `xseg_3` masking.
- **Option C1 (`train` — Phase 3):** Native PyTorch RTX 5060 Ti reusable `.dfm` character template trainer & ONNX exporter compatible with FaceFusion's `deep_swapper`.

## CLI Usage
```powershell
.venv\Scripts\python.exe run_forge.py check
.venv\Scripts\python.exe run_forge.py angles --source-dir <photos_folder> --out-dir D:\Deepreals\outputs\angle_packs\my_char --name my_char --count 72
```
