#!/usr/bin/env python3
"""
Tool 4: Deepreals Studio — Unified 100% Local & Offline Web Interface Backend.
Features:
  - Ephemeral session inputs (wiped automatically on startup/shutdown when enabled).
  - Persistent local settings in studio_app/settings.json (custom storage paths + defaults).
  - Native Windows folder browser endpoint for the Settings page.
  - Strict root-tagged virtual paths (session/, temp/, outputs/) so custom drives work cleanly
    while personal storage (D:\\Deepreals\\data_racks) stays excluded (HTTP 403).
"""

from __future__ import annotations

import atexit
import json
import os
import pickle
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

STUDIO_ROOT = Path(__file__).resolve().parent
DEEPREALS_ROOT = STUDIO_ROOT.parent
SETTINGS_FILE = STUDIO_ROOT / "settings.json"
EXCLUDED_PERSONAL_DIR = (DEEPREALS_ROOT / "data_racks").resolve()

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}

SINGLE_SLOTS = ("clothes", "poses", "extra_ref", "accessories")

ACCESSORY_TYPE_OPTIONS = [
    {"id": "eyes", "label": "Eyes (Glasses / Sunglasses)"},
    {"id": "head", "label": "Head (Hat / Cap / Crown / Headband)"},
    {"id": "ears", "label": "Both Ears (Earring Pair)"},
    {"id": "left_ear", "label": "Left Ear (Single Earring)"},
    {"id": "right_ear", "label": "Right Ear (Single Earring)"},
    {"id": "neck", "label": "Neck (Necklace / Choker / Scarf)"},
    {"id": "mouth", "label": "Lower Face (Mask / Mustache)"},
    {"id": "forehead", "label": "Forehead (Gem / Sticker)"},
]


def default_settings() -> Dict[str, Any]:
    return {
        "outputs_dir": str((DEEPREALS_ROOT / "outputs").resolve()),
        "characters_dir": str((DEEPREALS_ROOT / "outputs" / "characters").resolve()),
        "angle_packs_dir": str((DEEPREALS_ROOT / "outputs" / "angle_packs").resolve()),
        "checkpoints_dir": str((DEEPREALS_ROOT / "outputs" / "checkpoints").resolve()),
        "session_dir": str((STUDIO_ROOT / ".session").resolve()),
        "temp_dir": str((STUDIO_ROOT / ".temp").resolve()),
        "tool1_dir": str((DEEPREALS_ROOT / "facefusion_tool").resolve()),
        "tool2_dir": str((DEEPREALS_ROOT / "comfyui_image_studio").resolve()),
        "tool3_dir": str((DEEPREALS_ROOT / "video_fx_tool").resolve()),
        "tool5_dir": str((DEEPREALS_ROOT / "character_forge_tool").resolve()),
        "auto_clear_session_on_startup": True,
        "auto_open_browser": True,
        "default_swapper": "hyperswap_1a_256",
        "default_enhancer": "gpen_bfr_512",
        "default_enhancer_blend": 55,
        "default_occluder": "xseg_3",
        "default_restore_expr": True,
        "default_expr_factor": 80,
        "default_stabilize": False,
        "default_stab_strength": 0.55,
        "default_stab_radius": 2,
        "default_fx_smooth": 0.65,
        "default_edit_size": 1024,
        "default_use_lora": True,
        "default_threads": 4,
        "default_vram_strategy": "tolerant",
        "default_dfm_morph": 100,
        "default_forge_iters": 15000,
        "default_forge_batch_size": 8,
        "default_forge_two_stage": True,
    }


SETTINGS_LOCK = threading.Lock()
SETTINGS: Dict[str, Any] = default_settings()


def _is_excluded_path(path: Path) -> bool:
    try:
        r = path.resolve()
        return r == EXCLUDED_PERSONAL_DIR or EXCLUDED_PERSONAL_DIR in r.parents
    except Exception:
        return False


def load_settings() -> Dict[str, Any]:
    base = default_settings()
    if SETTINGS_FILE.is_file():
        try:
            saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                for k, v in saved.items():
                    if k in base:
                        base[k] = v
        except Exception:
            pass
    else:
        SETTINGS_FILE.write_text(json.dumps(base, indent=2), encoding="utf-8")
    with SETTINGS_LOCK:
        SETTINGS.clear()
        SETTINGS.update(base)
    return dict(base)


def save_settings(updates: Dict[str, Any]) -> Dict[str, Any]:
    cur = load_settings()
    path_keys = (
        "outputs_dir", "characters_dir", "angle_packs_dir", "checkpoints_dir",
        "session_dir", "temp_dir", "tool1_dir", "tool2_dir", "tool3_dir", "tool5_dir",
    )
    for k, v in updates.items():
        if k not in cur:
            continue
        if k in path_keys:
            raw = str(v or "").strip()
            if not raw:
                raise HTTPException(status_code=400, detail=f"{k} cannot be empty.")
            p = Path(raw).expanduser()
            if not p.is_absolute():
                p = (DEEPREALS_ROOT / p).resolve()
            else:
                p = p.resolve()
            if _is_excluded_path(p):
                raise HTTPException(status_code=403, detail="Personal media storage (data_racks) cannot be used as a Studio path.")
            cur[k] = str(p)
        else:
            cur[k] = v

    SETTINGS_FILE.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    with SETTINGS_LOCK:
        SETTINGS.clear()
        SETTINGS.update(cur)

    # Sync GPU execution threads & VRAM strategy to facefusion_tool/config.json if present
    try:
        ff_cfg_path = Path(cur["tool1_dir"]).resolve() / "config.json"
        if ff_cfg_path.is_file():
            ff_cfg = json.loads(ff_cfg_path.read_text(encoding="utf-8"))
            ff_exec = ff_cfg.setdefault("execution", {})
            ff_exec["thread_count"] = max(1, min(16, int(cur.get("default_threads", 4))))
            vstrat = str(cur.get("default_vram_strategy", "tolerant"))
            if vstrat in ("tolerant", "moderate", "strict"):
                ff_exec["video_memory_strategy"] = vstrat
            ff_cfg_path.write_text(json.dumps(ff_cfg, indent=2), encoding="utf-8")
    except Exception:
        pass

    _ensure_output_dirs()
    _ensure_session_dirs()
    return dict(cur)


def get_cfg(key: str) -> Any:
    with SETTINGS_LOCK:
        return SETTINGS[key]


def get_outputs_dir() -> Path:
    return Path(get_cfg("outputs_dir")).resolve()


def get_characters_dir() -> Path:
    return Path(get_cfg("characters_dir")).resolve()


def get_angle_packs_dir() -> Path:
    return Path(get_cfg("angle_packs_dir")).resolve()


def get_checkpoints_dir() -> Path:
    return Path(get_cfg("checkpoints_dir")).resolve()


def get_session_dir() -> Path:
    return Path(get_cfg("session_dir")).resolve()


def get_temp_dir() -> Path:
    return Path(get_cfg("temp_dir")).resolve()


def get_tool_dirs() -> Tuple[Path, Path, Path]:
    return (
        Path(get_cfg("tool1_dir")).resolve(),
        Path(get_cfg("tool2_dir")).resolve(),
        Path(get_cfg("tool3_dir")).resolve(),
    )


def get_tool5_dir() -> Path:
    return Path(get_cfg("tool5_dir")).resolve()


def get_tool_bins() -> Dict[str, Path]:
    t1, t2, t3 = get_tool_dirs()
    t5 = get_tool5_dir()
    return {
        "t1_dir": t1,
        "t2_dir": t2,
        "t3_dir": t3,
        "t5_dir": t5,
        "t1_py": t1 / ".venv" / "Scripts" / "python.exe",
        "t2_py": t2 / ".venv" / "Scripts" / "python.exe",
        "t3_py": t3 / ".venv" / "Scripts" / "python.exe",
        "t5_py": t5 / ".venv" / "Scripts" / "python.exe",
        "ffmpeg": t1 / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe",
    }


def _ensure_output_dirs() -> None:
    out = get_outputs_dir()
    for sub in ("images", "videos", "tests"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for d in (get_characters_dir(), get_angle_packs_dir(), get_checkpoints_dir()):
        d.mkdir(parents=True, exist_ok=True)


def _ensure_session_dirs() -> None:
    ses = get_session_dir()
    tmp = get_temp_dir()
    ses.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    for sub in ("face_batches", "face_batches_curated", "target_images", "target_videos", "hair_refs", "forge_videos", "generic_dst_videos", *SINGLE_SLOTS):
        (ses / sub).mkdir(parents=True, exist_ok=True)


def reset_session_storage() -> None:
    """Wipe temporary session inputs & temp files so Studio starts 100% empty."""
    for d in (get_session_dir(), get_temp_dir()):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
    _ensure_session_dirs()

    _, t2_dir, _ = get_tool_dirs()
    comfy_in = t2_dir / "ComfyUI" / "input"
    if comfy_in.is_dir():
        for pat in ("t[123]_*", "t_hair_sheet_*"):
            for staged in comfy_in.glob(pat):
                try:
                    staged.unlink()
                except OSError:
                    pass


def _cleanup_on_exit() -> None:
    if get_cfg("auto_clear_session_on_startup"):
        for d in (get_session_dir(), get_temp_dir()):
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)


load_settings()
_ensure_output_dirs()
if get_cfg("auto_clear_session_on_startup"):
    reset_session_storage()
else:
    _ensure_session_dirs()
atexit.register(_cleanup_on_exit)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_settings()
    _ensure_output_dirs()
    if get_cfg("auto_clear_session_on_startup"):
        reset_session_storage()
    else:
        _ensure_session_dirs()
    yield
    _cleanup_on_exit()


app = FastAPI(title="Deepreals Studio (Offline)", version="2.3.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STUDIO_ROOT / "static")), name="static")


def _root_map() -> Dict[str, Path]:
    return {
        "characters": get_characters_dir(),
        "angle_packs": get_angle_packs_dir(),
        "checkpoints": get_checkpoints_dir(),
        "session": get_session_dir(),
        "temp": get_temp_dir(),
        "outputs": get_outputs_dir(),
    }


def to_virtual_path(path: Path) -> str:
    resolved = path.resolve()
    for key, base in _root_map().items():
        if resolved == base:
            return key
        if base in resolved.parents:
            return f"{key}/{resolved.relative_to(base).as_posix()}"
    raise ValueError(f"Path {resolved} is outside active session/temp/outputs directories.")


def file_url(path: Path) -> str:
    return f"/api/file?path={urllib.parse.quote(to_virtual_path(path))}"


def resolve_virtual_path(vpath: str, allowed_keys: Tuple[str, ...] = ("session", "temp", "outputs")) -> Path:
    raw = (vpath or "").replace("\\", "/").strip()
    if not raw or "\x00" in raw or ".." in raw.split("/"):
        raise HTTPException(status_code=403, detail="Invalid or forbidden path.")
    if "data_racks" in raw.lower():
        raise HTTPException(status_code=403, detail="Personal media storage is excluded from Studio App.")

    parts = raw.split("/", 1)
    root_key = parts[0]
    if root_key not in allowed_keys:
        raise HTTPException(status_code=403, detail="Only temporary session files and configured outputs can be accessed.")
    base = _root_map()[root_key]
    candidate = (base / parts[1]).resolve() if len(parts) > 1 and parts[1] else base
    if candidate != base and base not in candidate.parents:
        raise HTTPException(status_code=403, detail="Path escapes configured directory.")
    if _is_excluded_path(candidate):
        raise HTTPException(status_code=403, detail="Personal media storage is excluded from Studio App.")
    return candidate


def sanitize_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_\-. ]+", "_", name).strip()
    return cleaned or f"item_{int(time.time())}"


def sanitize_output_stem(raw: str) -> str:
    s = raw.strip()
    if not s:
        return ""
    p = Path(s)
    if p.suffix.lower() in (IMAGE_EXTS | VIDEO_EXTS):
        s = p.stem
    s = re.sub(r"[^a-zA-Z0-9_\- ]+", "_", s).strip(" ._")
    s = re.sub(r"\s+", "_", s)
    return s


def unique_output_path(directory: Path, stem: str, ext: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    candidate = directory / f"{stem}{ext}"
    idx = 2
    while candidate.exists():
        candidate = directory / f"{stem}_{idx}{ext}"
        idx += 1
    return candidate


class JobManager:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.status: str = "idle"
        self.job_id: Optional[str] = None
        self.title: str = ""
        self.step_label: str = ""
        self.step_index: int = 0
        self.step_total: int = 0
        self.started_at: Optional[float] = None
        self.finished_at: Optional[float] = None
        self.logs: Deque[str] = deque(maxlen=400)
        self.outputs: List[Dict[str, Any]] = []
        self.live_preview_path: Optional[Path] = None
        self.active_proc: Optional[subprocess.Popen] = None
        self.cancel_requested: bool = False

    def snapshot(self) -> dict:
        with self.lock:
            now = time.time()
            elapsed = 0.0
            if self.started_at is not None:
                elapsed = (self.finished_at or now) - self.started_at
            live_url = None
            if self.live_preview_path is not None and self.live_preview_path.is_file():
                try:
                    live_url = f"{file_url(self.live_preview_path)}&t={int(self.live_preview_path.stat().st_mtime * 1000)}"
                except Exception:
                    live_url = None
            return {
                "status": self.status,
                "job_id": self.job_id,
                "title": self.title,
                "step_label": self.step_label,
                "step_index": self.step_index,
                "step_total": self.step_total,
                "elapsed_sec": round(elapsed, 1),
                "logs": list(self.logs),
                "outputs": list(self.outputs),
                "live_preview_url": live_url,
            }

    def log(self, line: str) -> None:
        with self.lock:
            self.logs.append(line.rstrip("\r\n"))

    def start(self, title: str, target_fn) -> str:
        with self.lock:
            if self.status == "running":
                raise HTTPException(status_code=409, detail="A job is already running. Cancel it or wait for completion.")
            self.status = "running"
            self.job_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.title = title
            self.step_label = "Initializing..."
            self.step_index = 0
            self.step_total = 1
            self.started_at = time.time()
            self.finished_at = None
            self.logs.clear()
            self.outputs.clear()
            self.live_preview_path = None
            self.active_proc = None
            self.cancel_requested = False
            jid = self.job_id

        def runner() -> None:
            try:
                target_fn(self)
                with self.lock:
                    if self.cancel_requested:
                        self.status = "cancelled"
                        self.step_label = "Cancelled by user"
                    else:
                        self.status = "completed"
                        self.step_label = "Finished"
            except Exception as exc:
                self.log(f"[ERROR] {exc}")
                with self.lock:
                    self.status = "cancelled" if self.cancel_requested else "failed"
                    self.step_label = f"Error: {exc}"
            finally:
                with self.lock:
                    self.active_proc = None
                    self.finished_at = time.time()

        threading.Thread(target=runner, daemon=True).start()
        return jid

    def run_cmd(self, cmd: List[str], cwd: Path, label: str) -> int:
        with self.lock:
            if self.cancel_requested:
                return -1
            self.step_label = label
        self.log(f"\n>>> [{label}]")
        self.log("CMD: " + " ".join(f'"{c}"' if " " in c else c for c in cmd))

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["GRADIO_ANALYTICS_ENABLED"] = "False"
        env["HF_HUB_DISABLE_TELEMETRY"] = "1"

        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        with self.lock:
            self.active_proc = proc

        assert proc.stdout is not None
        for raw_line in proc.stdout:
            parts = [p for p in raw_line.replace("\r", "\n").splitlines() if p.strip()]
            for p in parts[-2:]:
                self.log(p)

        rc = proc.wait()
        with self.lock:
            self.active_proc = None
        return rc

    def add_output(self, path: Path, kind: str) -> None:
        if not path.is_file():
            return
        with self.lock:
            self.outputs.append(
                {
                    "name": path.name,
                    "rel_path": to_virtual_path(path),
                    "url": file_url(path),
                    "kind": kind,
                    "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
                }
            )

    def cancel(self) -> dict:
        with self.lock:
            self.cancel_requested = True
            proc = self.active_proc
        if proc is not None and proc.poll() is None:
            subprocess.call(["taskkill", "/F", "/T", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.log("[CANCELLED] Job cancellation requested by user.")
        return self.snapshot()


jobs = JobManager()


def _list_media(directory: Path, exts: set[str]) -> List[dict]:
    if not directory.is_dir():
        return []
    items = []
    for p in sorted(directory.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if p.is_file() and p.suffix.lower() in exts:
            items.append(
                {
                    "name": p.name,
                    "rel_path": to_virtual_path(p),
                    "url": file_url(p),
                    "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                }
            )
    return items


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = STUDIO_ROOT / "static" / "index.html"
    return HTMLResponse(
        html_path.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@app.get("/api/file")
def serve_file(path: str = Query(...)):
    target = resolve_virtual_path(path, allowed_keys=("session", "temp", "outputs", "characters", "angle_packs", "checkpoints"))
    if not target.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(str(target))


@app.delete("/api/file")
def delete_file(path: str = Query(...)):
    target = resolve_virtual_path(path, allowed_keys=("session", "outputs", "characters", "angle_packs"))
    if target.is_file():
        target.unlink()
        return {"deleted": path}
    raise HTTPException(status_code=404, detail="File not found.")


@app.get("/api/status")
def get_status():
    bins = get_tool_bins()
    t2_models = bins["t2_dir"] / "ComfyUI" / "models"
    t2_ready = all(
        (t2_models / sub).is_file()
        for sub in (
            "diffusion_models/qwen-image-edit-2511-Q4_K_M.gguf",
            "text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
            "vae/qwen_image_vae.safetensors",
        )
    )
    t3_ready = all(
        (bins["t3_dir"] / "models" / m).is_file()
        for m in ("yoloface_8n.onnx", "2dfan4.onnx", "xseg_3.onnx", "bisenet_resnet_34.onnx")
    )
    return {
        "deepreals_root": str(DEEPREALS_ROOT),
        "outputs_dir": str(get_outputs_dir()),
        "tools": {
            "tool1": {"name": "FaceFusion + Deflicker", "ready": bins["t1_py"].is_file() and (bins["t1_dir"] / "run_swap.py").is_file()},
            "tool2": {"name": "ComfyUI Image Edit", "ready": bins["t2_py"].is_file() and t2_ready},
            "tool3": {"name": "Accessory FX", "ready": bins["t3_py"].is_file() and t3_ready},
            "tool5": {"name": "Character Forge", "ready": bins["t5_py"].is_file() and (bins["t5_dir"] / "run_forge.py").is_file()},
        },
        "ephemeral_session": bool(get_cfg("auto_clear_session_on_startup")),
        "outputs_ok": get_outputs_dir().is_dir(),
    }


# ==================== SETTINGS API ====================
class SettingsUpdateReq(BaseModel):
    outputs_dir: Optional[str] = None
    characters_dir: Optional[str] = None
    angle_packs_dir: Optional[str] = None
    checkpoints_dir: Optional[str] = None
    session_dir: Optional[str] = None
    temp_dir: Optional[str] = None
    tool1_dir: Optional[str] = None
    tool2_dir: Optional[str] = None
    tool3_dir: Optional[str] = None
    tool5_dir: Optional[str] = None
    auto_clear_session_on_startup: Optional[bool] = None
    auto_open_browser: Optional[bool] = None
    default_swapper: Optional[str] = None
    default_enhancer: Optional[str] = None
    default_enhancer_blend: Optional[int] = None
    default_occluder: Optional[str] = None
    default_restore_expr: Optional[bool] = None
    default_expr_factor: Optional[int] = None
    default_stabilize: Optional[bool] = None
    default_stab_strength: Optional[float] = None
    default_stab_radius: Optional[int] = None
    default_fx_smooth: Optional[float] = None
    default_edit_size: Optional[int] = None
    default_use_lora: Optional[bool] = None
    default_threads: Optional[int] = None
    default_vram_strategy: Optional[str] = None
    default_dfm_morph: Optional[int] = None
    default_forge_iters: Optional[int] = None
    default_forge_batch_size: Optional[int] = None
    default_forge_two_stage: Optional[bool] = None


def _settings_payload() -> Dict[str, Any]:
    with SETTINGS_LOCK:
        cfg = dict(SETTINGS)
    bins = get_tool_bins()
    checks = {
        "outputs_dir": get_outputs_dir().is_dir(),
        "characters_dir": get_characters_dir().is_dir(),
        "angle_packs_dir": get_angle_packs_dir().is_dir(),
        "checkpoints_dir": get_checkpoints_dir().is_dir(),
        "session_dir": get_session_dir().is_dir(),
        "temp_dir": get_temp_dir().is_dir(),
        "tool1_dir": bins["t1_py"].is_file() and (bins["t1_dir"] / "run_swap.py").is_file(),
        "tool2_dir": bins["t2_py"].is_file() and (bins["t2_dir"] / "run_image_edit.py").is_file(),
        "tool3_dir": bins["t3_py"].is_file() and (bins["t3_dir"] / "run_video_fx.py").is_file(),
        "tool5_dir": bins["t5_py"].is_file() and (bins["t5_dir"] / "run_forge.py").is_file(),
    }
    return {"settings": cfg, "checks": checks, "settings_file": str(SETTINGS_FILE)}


@app.get("/api/settings")
def api_get_settings():
    return _settings_payload()


@app.post("/api/settings")
def api_save_settings(req: SettingsUpdateReq):
    with jobs.lock:
        if jobs.status == "running":
            raise HTTPException(status_code=409, detail="Cannot change storage paths while a job is running.")
    updates = {k: v for k, v in req.model_dump().items() if v is not None}
    save_settings(updates)
    return _settings_payload()


@app.post("/api/settings/reset")
def api_reset_settings():
    with jobs.lock:
        if jobs.status == "running":
            raise HTTPException(status_code=409, detail="Cannot reset settings while a job is running.")
    save_settings(default_settings())
    return _settings_payload()


class BrowseFolderReq(BaseModel):
    initial_dir: str = ""
    title: str = "Select Folder"


@app.post("/api/settings/browse-folder")
def api_browse_folder(req: BrowseFolderReq):
    """Open a native Windows folder picker dialog locally and return the selected path."""
    init_dir = req.initial_dir.strip()
    if not init_dir or not Path(init_dir).is_dir():
        init_dir = str(DEEPREALS_ROOT)

    picker_code = (
        "import sys, tkinter as tk; from tkinter import filedialog; "
        "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
        "p = filedialog.askdirectory(initialdir=sys.argv[1], title=sys.argv[2]); "
        "r.destroy(); print(p or '')"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", picker_code, init_dir, req.title],
            capture_output=True,
            text=True,
            timeout=180,
        )
        chosen = (proc.stdout or "").strip()
        if chosen:
            chosen_path = Path(chosen).resolve()
            if _is_excluded_path(chosen_path):
                raise HTTPException(status_code=403, detail="Personal media storage (data_racks) cannot be selected.")
            return {"path": str(chosen_path), "cancelled": False}
        return {"path": "", "cancelled": True}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not open folder picker: {exc}")


# ==================== SESSION API ====================
@app.get("/api/session")
def get_session():
    ses = get_session_dir()
    batches = []
    fb_root = ses / "face_batches"
    if fb_root.is_dir():
        for sub in sorted(fb_root.iterdir()):
            if sub.is_dir():
                imgs = _list_media(sub, IMAGE_EXTS)
                batches.append(
                    {
                        "id": to_virtual_path(sub),
                        "name": sub.name,
                        "label": sub.name,
                        "rel_path": to_virtual_path(sub),
                        "count": len(imgs),
                        "thumbs": [i["url"] for i in imgs[:6]],
                        "files": imgs,
                        "is_curated": False,
                    }
                )

    cur_root = ses / "face_batches_curated"
    if cur_root.is_dir():
        for sub in sorted(cur_root.iterdir()):
            if sub.is_dir():
                imgs = _list_media(sub, IMAGE_EXTS)
                if imgs:
                    batches.append(
                        {
                            "id": to_virtual_path(sub),
                            "name": f"{sub.name} (Curated + Angles)",
                            "label": f"{sub.name} · Curated + Angles",
                            "rel_path": to_virtual_path(sub),
                            "count": len(imgs),
                            "thumbs": [i["url"] for i in imgs[:6]],
                            "files": imgs,
                            "is_curated": True,
                        }
                    )

    def _first_img(slot: str) -> Optional[dict]:
        items = _list_media(ses / slot, IMAGE_EXTS)
        return items[0] if items else None

    return {
        "face_batches": batches,
        "target_images": _list_media(ses / "target_images", IMAGE_EXTS),
        "target_videos": _list_media(ses / "target_videos", VIDEO_EXTS),
        "forge_videos": _list_media(ses / "forge_videos", VIDEO_EXTS),
        "hair_refs": _list_media(ses / "hair_refs", IMAGE_EXTS),
        "clothes": _first_img("clothes"),
        "pose": _first_img("poses"),
        "extra_ref": _first_img("extra_ref"),
        "accessory": _first_img("accessories"),
        "accessory_types": ACCESSORY_TYPE_OPTIONS,
    }


class CreateBatchReq(BaseModel):
    name: str


@app.post("/api/session/create-batch")
def create_session_batch(req: CreateBatchReq):
    clean = sanitize_name(req.name).replace(" ", "_")
    target = get_session_dir() / "face_batches" / clean
    target.mkdir(parents=True, exist_ok=True)
    return {"rel_path": to_virtual_path(target), "name": clean}


@app.post("/api/session/upload")
async def upload_session_files(
    slot: str = Form(...),
    batch_name: str = Form(""),
    files: List[UploadFile] = File(...),
):
    ses = get_session_dir()
    if slot == "face_batch":
        bname = sanitize_name(batch_name.strip() or "Subject_1").replace(" ", "_")
        dest_dir = ses / "face_batches" / bname
        dest_dir.mkdir(parents=True, exist_ok=True)
    elif slot in ("target_images", "target_videos", "hair_refs", "forge_videos", "generic_dst_videos"):
        dest_dir = ses / slot
        dest_dir.mkdir(parents=True, exist_ok=True)
    elif slot in SINGLE_SLOTS:
        dest_dir = ses / slot
        if dest_dir.exists():
            shutil.rmtree(dest_dir, ignore_errors=True)
        dest_dir.mkdir(parents=True, exist_ok=True)
        files = files[:1]
    else:
        raise HTTPException(status_code=400, detail=f"Unknown session slot '{slot}'.")

    saved = []
    for f in files:
        fname = sanitize_name(f.filename or f"upload_{int(time.time())}.png")
        out_path = dest_dir / fname
        with out_path.open("wb") as out_f:
            while True:
                chunk = await f.read(4 * 1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
        saved.append({"name": fname, "rel_path": to_virtual_path(out_path), "url": file_url(out_path)})
    return {"saved": saved, "dir": to_virtual_path(dest_dir)}


@app.post("/api/session/clear")
def clear_session():
    with jobs.lock:
        if jobs.status == "running":
            raise HTTPException(status_code=409, detail="Cannot clear session while a job is running. Cancel the job first.")
    reset_session_storage()
    return {"cleared": True}


def _list_characters() -> List[dict]:
    cdir = get_characters_dir()
    if not cdir.is_dir():
        return []
    items = []
    for p in sorted(cdir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if not p.is_file() or p.suffix.lower() != ".dfm":
            continue
        preview_url = None
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            cand = p.with_suffix(ext)
            if cand.is_file():
                preview_url = file_url(cand)
                break
        meta = {}
        meta_path = p.with_suffix(".json")
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        items.append(
            {
                "name": p.name,
                "stem": p.stem,
                "rel_path": to_virtual_path(p),
                "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                "mtime": p.stat().st_mtime,
                "preview_url": preview_url,
                "meta": meta,
            }
        )
    return items


def _list_angle_packs() -> List[dict]:
    adir = get_angle_packs_dir()
    if not adir.is_dir():
        return []
    packs = []
    for sub in sorted(adir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if not sub.is_dir():
            continue
        imgs = _list_media(sub, IMAGE_EXTS)
        packs.append(
            {
                "name": sub.name,
                "rel_path": to_virtual_path(sub),
                "count": len(imgs),
                "thumbs": [i["url"] for i in imgs[:6]],
                "mtime": sub.stat().st_mtime,
            }
        )
    return packs


def _list_checkpoints() -> List[dict]:
    cdir = get_checkpoints_dir()
    if not cdir.is_dir():
        return []
    ckpts = []
    for sub in sorted(cdir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if not sub.is_dir():
            continue
        ckpt_file = sub / "checkpoint.pt"
        if not ckpt_file.is_file():
            continue
        meta = {}
        meta_file = sub / "meta.json"
        if meta_file.is_file():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        prev = sub / "preview.jpg"
        ckpts.append(
            {
                "name": sub.name,
                "rel_path": to_virtual_path(sub),
                "size_mb": round(ckpt_file.stat().st_size / (1024 * 1024), 2),
                "iteration": int(meta.get("iteration", 0)),
                "target_iters": int(meta.get("target_iters", 0)),
                "resolution": int(meta.get("resolution", 224)),
                "loss": meta.get("loss"),
                "updated_at": meta.get("updated_at", ""),
                "preview_url": file_url(prev) if prev.is_file() else None,
            }
        )
    return ckpts


class _DummyNumpyObj:
    def __init__(self, *args, **kwargs):
        self.code = str(args[0]) if args else ""

    def __setstate__(self, state):
        pass

    def __call__(self, *args, **kwargs):
        return 0


def _decode_np_scalar(dt, raw=b""):
    try:
        if isinstance(raw, (bytes, bytearray)):
            code = getattr(dt, "code", "")
            if len(raw) == 4:
                return struct.unpack("<f" if "f" in code else "<i", raw)[0]
            if len(raw) == 8:
                return struct.unpack("<d" if "f" in code else "<q", raw)[0]
            if len(raw) == 1:
                return raw[0]
    except Exception:
        pass
    return 0


class _NumpySafeUnpickler(pickle.Unpickler):
    """Unpickle DFL *_data.dat metadata cleanly even in venvs without numpy installed."""

    def find_class(self, module: str, name: str):
        if module.startswith("numpy"):
            if name == "scalar":
                return _decode_np_scalar
            return _DummyNumpyObj
        return super().find_class(module, name)


def _read_dfl_summary_opts(folder: Path, stem: str) -> Dict[str, Any]:
    """Fast stdlib fallback parser for DFL *_summary.txt (0 dependencies, <1ms)."""
    summary_file = folder / f"{stem}_summary.txt"
    out: Dict[str, Any] = {}
    if not summary_file.is_file():
        return out
    try:
        for line in summary_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            k = k.strip().strip("=").strip().lower()
            v = v.strip().strip("=").strip()
            if k in ("current iteration", "当前迭代") and v.isdigit():
                out["iterations"] = int(v)
            elif k == "resolution" and v.isdigit():
                out["resolution"] = int(v)
            elif k == "face_type":
                out["face_type"] = v
            elif k == "archi":
                out["archi"] = v
    except Exception:
        pass
    return out


def _list_pretrained_models() -> List[dict]:
    pdir = get_tool5_dir() / "pretrained"
    if not pdir.is_dir():
        return []
    out: List[dict] = []
    for sub in sorted(pdir.iterdir()):
        if not sub.is_dir() or sub.name.startswith("_"):
            continue
        dat_files = [p for p in sorted(sub.glob("*_data.dat")) if "xseg" not in p.name.lower()]
        if not dat_files:
            continue
        dat = dat_files[0]
        stem = dat.name[: -len("_data.dat")]
        cache_file = sub / "pretrained_meta.json"
        cached: Optional[dict] = None
        if cache_file.is_file():
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
            except Exception:
                cached = None

        if cached and cached.get("stem") == stem:
            iters = int(cached.get("iterations", 0))
            res = int(cached.get("resolution", 256))
            face_type = str(cached.get("face_type", "wf")).upper()
            archi = str(cached.get("archi", "liae-udt")).lower()
        else:
            # Prefer instant summary.txt parsing, then numpy-safe unpickle if needed
            s_opts = _read_dfl_summary_opts(sub, stem)
            iters = int(s_opts.get("iterations", 0))
            res = int(s_opts.get("resolution", 0))
            face_type = str(s_opts.get("face_type", "")).upper()
            archi = str(s_opts.get("archi", "")).lower()
            if not res or not iters:
                try:
                    with dat.open("rb") as f:
                        data = _NumpySafeUnpickler(f).load()
                    opts = data.get("options", {}) or {}
                    iters = iters or int(data.get("iter", 0) or 0)
                    res = res or int(opts.get("resolution", 256) or 256)
                    face_type = face_type or str(opts.get("face_type", "wf")).upper()
                    archi = archi or str(opts.get("archi", "liae-udt")).lower()
                except Exception:
                    res = res or 256
                    face_type = face_type or "WF"
                    archi = archi or "liae-udt"
            try:
                cache_file.write_text(
                    json.dumps({"stem": stem, "iterations": iters, "resolution": res, "face_type": face_type, "archi": archi}, indent=2),
                    encoding="utf-8",
                )
            except OSError:
                pass

        is_amp = "_AMP" in dat.name or (sub / f"{stem}_inter_src.npy").is_file()
        is_liae = "_SAEHD" in dat.name or (sub / f"{stem}_inter_AB.npy").is_file()
        if is_amp:
            req_files = [sub / f"{stem}_{k}.npy" for k in ("encoder", "inter_src", "inter_dst", "decoder")]
            if not all(p.is_file() for p in req_files):
                continue
            arch_type, arch_label = "dfl_amp", "AMP · Reusable .dfm"
        elif is_liae:
            req_files = [sub / f"{stem}_{k}.npy" for k in ("encoder", "inter_AB", "inter_B", "decoder")]
            if "liae" not in (archi or "liae-udt") or not all(p.is_file() for p in req_files):
                continue
            arch_type, arch_label = "dfl_liae_udt", f"SAEHD {(archi or 'liae-udt').upper()} · Max Detail"
        else:
            continue

        weight_mb = round(sum(p.stat().st_size for p in req_files) / (1024 * 1024), 1)
        iter_tag = f"{iters / 1_000_000:.1f}M iters" if iters >= 1_000_000 else (f"{iters // 1000}k iters" if iters >= 1000 else f"{iters} iters")
        out.append(
            {
                "name": sub.name,
                "arch_type": arch_type,
                "arch_label": arch_label,
                "resolution": res,
                "face_type": face_type,
                "iterations": iters,
                "weight_mb": weight_mb,
                "label": f"{sub.name} ({arch_label} · {res}px · {iter_tag})",
            }
        )
    return out


@app.get("/api/characters")
def get_characters():
    gd_dir = get_tool5_dir() / "generic_dst"
    gd_count = sum(1 for p in gd_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS) if gd_dir.is_dir() else 0
    return {
        "characters": _list_characters(),
        "angle_packs": _list_angle_packs(),
        "checkpoints": _list_checkpoints(),
        "pretrained_models": _list_pretrained_models(),
        "characters_dir": str(get_characters_dir()),
        "angle_packs_dir": str(get_angle_packs_dir()),
        "checkpoints_dir": str(get_checkpoints_dir()),
        "generic_dst_count": gd_count,
        "generic_dst_dir": str(gd_dir),
    }


class ExportCheckpointReq(BaseModel):
    checkpoint_path: str


@app.post("/api/checkpoints/export")
def export_checkpoint_api(req: ExportCheckpointReq):
    ckpt_dir = resolve_virtual_path(req.checkpoint_path, allowed_keys=("checkpoints",))
    if not ckpt_dir.is_dir() or not (ckpt_dir / "checkpoint.pt").is_file():
        raise HTTPException(status_code=404, detail="Checkpoint not found.")
    bins = get_tool_bins()
    out_dfm = get_characters_dir() / f"{ckpt_dir.name}.dfm"
    cmd = [
        str(bins["t5_py"]), str(bins["t5_dir"] / "run_forge.py"), "export",
        "--checkpoint-dir", str(ckpt_dir),
        "--out-dfm", str(out_dfm),
    ]
    proc = subprocess.run(cmd, cwd=str(bins["t5_dir"]), capture_output=True, text=True, timeout=120)
    if proc.returncode != 0 or not out_dfm.is_file():
        raise HTTPException(status_code=500, detail=proc.stderr or proc.stdout or "Failed to export .dfm.")
    return {
        "exported": {
            "name": out_dfm.name,
            "stem": out_dfm.stem,
            "rel_path": to_virtual_path(out_dfm),
            "size_mb": round(out_dfm.stat().st_size / (1024 * 1024), 2),
        }
    }


@app.delete("/api/checkpoints")
def delete_checkpoint_api(path: str = Query(...)):
    target = resolve_virtual_path(path, allowed_keys=("checkpoints",))
    if not target.is_dir() or target == get_checkpoints_dir():
        raise HTTPException(status_code=404, detail="Checkpoint folder not found.")
    shutil.rmtree(target)
    return {"deleted": path}


@app.post("/api/characters/import-dfm")
async def import_character_dfm(
    file: UploadFile = File(...),
    name: str = Form(""),
):
    raw_name = (file.filename or "character.dfm").strip()
    if not raw_name.lower().endswith(".dfm"):
        raise HTTPException(status_code=400, detail="Only .dfm character model files can be imported here.")
    stem = sanitize_output_stem(name) if name.strip() else sanitize_output_stem(Path(raw_name).stem)
    if not stem:
        stem = f"character_{int(time.time())}"
    dest = unique_output_path(get_characters_dir(), stem, ".dfm")
    content = await file.read()
    if len(content) < 1024:
        raise HTTPException(status_code=400, detail="Uploaded .dfm file appears empty or invalid.")
    dest.write_bytes(content)
    return {
        "imported": {
            "name": dest.name,
            "stem": dest.stem,
            "rel_path": to_virtual_path(dest),
            "size_mb": round(dest.stat().st_size / (1024 * 1024), 2),
        }
    }


@app.delete("/api/characters")
def delete_character(path: str = Query(...)):
    target = resolve_virtual_path(path, allowed_keys=("characters",))
    if not target.is_file() or target.suffix.lower() != ".dfm":
        raise HTTPException(status_code=404, detail="Character .dfm file not found.")
    target.unlink()
    for ext in (".json", ".jpg", ".jpeg", ".png", ".webp"):
        sib = target.with_suffix(ext)
        if sib.is_file():
            sib.unlink(missing_ok=True)
    # Remove staged copy in FaceFusion custom/ if present
    t1_dir, _, _ = get_tool_dirs()
    staged = t1_dir / "facefusion" / ".assets" / "models" / "custom" / target.name
    if staged.is_file():
        staged.unlink(missing_ok=True)
    return {"deleted": path}


@app.delete("/api/angle-packs")
def delete_angle_pack(path: str = Query(...)):
    target = resolve_virtual_path(path, allowed_keys=("angle_packs",))
    if not target.is_dir() or target == get_angle_packs_dir():
        raise HTTPException(status_code=404, detail="Angle pack folder not found.")
    shutil.rmtree(target)
    return {"deleted": path}


@app.get("/api/outputs")
def get_outputs():
    out_dir = get_outputs_dir()
    dirs = [
        ("Outputs · Images", out_dir / "images"),
        ("Outputs · Videos", out_dir / "videos"),
        ("Outputs · Tests", out_dir / "tests"),
    ]
    items = []
    for source_label, d in dirs:
        if not d.is_dir():
            continue
        for p in d.iterdir():
            if not p.is_file():
                continue
            ext = p.suffix.lower()
            if ext in IMAGE_EXTS:
                kind = "image"
            elif ext in VIDEO_EXTS:
                kind = "video"
            else:
                continue
            items.append(
                {
                    "name": p.name,
                    "source": source_label,
                    "kind": kind,
                    "rel_path": to_virtual_path(p),
                    "url": file_url(p),
                    "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                    "mtime": p.stat().st_mtime,
                }
            )
    items.sort(key=lambda x: x["mtime"], reverse=True)
    return {
        "outputs": items[:120],
        "characters": _list_characters(),
        "angle_packs": _list_angle_packs(),
        "outputs_dir": str(out_dir),
        "characters_dir": str(get_characters_dir()),
        "angle_packs_dir": str(get_angle_packs_dir()),
    }


class DetectFacesReq(BaseModel):
    video_path: str
    frame_number: int = 0
    score: float = 0.35
    auto_find: bool = True


def _probe_video_frame_faces(video_file: Path, frame_number: int, out_dir: Path, score: float = 0.35, auto_find: bool = False) -> dict:
    bins = get_tool_bins()
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(bins["t3_py"]),
        str(STUDIO_ROOT / "detect_frame_faces.py"),
        "--video", str(video_file),
        "--frame", str(frame_number),
        "--out-dir", str(out_dir),
        "--score", str(score),
    ]
    if auto_find:
        cmd.append("--auto-find")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr or proc.stdout or "Face detection failed.")
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    if "error" in data:
        raise RuntimeError(data["error"])
    return data


@app.post("/api/video/detect-faces")
def detect_video_faces(req: DetectFacesReq):
    video_file = resolve_virtual_path(req.video_path, allowed_keys=("session", "outputs"))
    if not video_file.is_file():
        raise HTTPException(status_code=404, detail="Video file not found.")

    out_dir = get_temp_dir() / f"detect_{int(time.time() * 1000)}"
    try:
        data = _probe_video_frame_faces(
            video_file,
            req.frame_number,
            out_dir,
            score=req.score,
            auto_find=bool(req.auto_find and req.frame_number == 0),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    data["preview_url"] = file_url(Path(data["preview"]))
    for f in data["faces"]:
        f["thumb_url"] = file_url(Path(f["thumb"]))
    return data


class SubjectMapping(BaseModel):
    position: int
    source_batch: Optional[str] = None
    dfm_model: Optional[str] = None


class RunJobReq(BaseModel):
    job_type: str  # prepare | cut_clip | image_pipeline | video_pipeline | stabilize_only
    source_batch: Optional[str] = None
    dfm_model: Optional[str] = None
    dfm_morph: int = 100
    start_time: str = "00:00:05"
    duration: int = 10
    stabilize_input: Optional[str] = None
    target_images: List[str] = []
    clothes_path: Optional[str] = None
    pose_path: Optional[str] = None
    hair_ref_paths: List[str] = []
    ref_path: Optional[str] = None
    edit_size: int = 1024
    use_lora: bool = True
    apply_faceswap: bool = True
    target_video: Optional[str] = None
    video_mode: str = "test"
    reference_frame: int = 0
    single_subject_lock: bool = True
    subjects: List[SubjectMapping] = []
    ref_distance: float = 0.75
    swapper: str = "hyperswap_1a_256"
    enhancer: str = "gpen_bfr_512"
    enhancer_blend: int = 55
    no_enhance: bool = False
    restore_expr: bool = True
    expr_factor: int = 80
    occluder: str = "xseg_3"
    accessory_path: Optional[str] = None
    accessory_type: str = "eyes"
    accessory_scale: float = 1.0
    accessory_x_offset: float = 0.0
    accessory_y_offset: float = 0.0
    accessory_occlusion: bool = True
    fx_smooth: float = 0.65
    stabilize: bool = False
    stab_strength: float = 0.55
    stab_radius: int = 2
    output_name: str = ""
    forge_name: str = ""
    forge_angle_count: int = 72
    forge_yaw_max: float = 48.0
    forge_pitch_max: float = 20.0
    forge_expressions: bool = True
    forge_lighting_aug: bool = False
    forge_min_id: float = 0.45
    forge_resolution: int = 224
    forge_iters: int = 20000
    forge_batch_size: int = 8
    forge_resume: bool = True
    forge_pretrained: Optional[str] = None
    forge_two_stage: bool = True
    forge_videos: List[str] = []
    forge_video_step: float = 0.35
    forge_video_max_frames: int = 240
    dst_video: Optional[str] = None


@app.post("/api/jobs/run")
def run_job(req: RunJobReq):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    custom_stem = sanitize_output_stem(req.output_name)
    bins = get_tool_bins()
    ses_dir = get_session_dir()
    tmp_dir = get_temp_dir()
    out_root = get_outputs_dir()

    if req.job_type == "forge_extract_dst":
        if not req.dst_video:
            raise HTTPException(status_code=400, detail="Upload a video to extract generic target faces from.")
        vid_path = resolve_virtual_path(req.dst_video, allowed_keys=("session", "outputs"))
        if not vid_path.is_file():
            raise HTTPException(status_code=404, detail="Selected generic target video not found.")
        if not bins["t5_py"].is_file() or not (bins["t5_dir"] / "run_forge.py").is_file():
            raise HTTPException(status_code=500, detail="Character Forge engine is not installed.")
        gd_dir = bins["t5_dir"] / "generic_dst"
        step_val = max(0.1, min(5.0, float(req.forge_video_step)))
        max_fr = max(20, min(1000, int(req.forge_video_max_frames)))

        def task(jm: JobManager) -> None:
            jm.step_total = 1
            jm.step_index = 1
            cmd = [
                str(bins["t5_py"]), str(bins["t5_dir"] / "run_forge.py"), "extract-dst",
                "--video", str(vid_path),
                "--out-dir", str(gd_dir),
                "--step-sec", str(step_val),
                "--max-frames", str(max_fr),
            ]
            rc = jm.run_cmd(cmd, bins["t5_dir"], f"Extract Generic Target Faces ({vid_path.name})")
            if rc != 0 or jm.cancel_requested:
                raise RuntimeError(f"Generic target extraction failed (exit {rc})")

        return {"job_id": jobs.start(f"Extract Generic Target Faces ({vid_path.name})", task)}

    if req.job_type == "forge_angles":
        batch_path: Optional[Path] = None
        if req.source_batch:
            batch_path = resolve_virtual_path(req.source_batch, allowed_keys=("session", "angle_packs"))
            if not batch_path.is_dir() or not _list_media(batch_path, IMAGE_EXTS):
                raise HTTPException(status_code=400, detail="Selected source batch has no photos.")
        vid_paths: List[Path] = []
        for vp in (req.forge_videos or []):
            p = resolve_virtual_path(vp, allowed_keys=("session", "outputs"))
            if p.is_file():
                vid_paths.append(p)
        if batch_path is None and not vid_paths:
            raise HTTPException(status_code=400, detail="Upload Face Source photo(s), Training Video(s), or both first.")
        if not bins["t5_py"].is_file() or not (bins["t5_dir"] / "run_forge.py").is_file():
            raise HTTPException(status_code=500, detail="Character Forge engine is not installed or configured.")

        fallback_stem = batch_path.name if batch_path is not None else vid_paths[0].stem
        pack_name = sanitize_output_stem(req.forge_name) or sanitize_output_stem(fallback_stem) or f"character_{ts}"
        packs_root = get_angle_packs_dir()
        packs_root.mkdir(parents=True, exist_ok=True)
        final_pack_dir = packs_root / pack_name
        idx = 2
        while final_pack_dir.exists():
            final_pack_dir = packs_root / f"{pack_name}_{idx}"
            idx += 1
        v_step = max(0.1, min(5.0, float(req.forge_video_step)))
        v_max = max(15, min(600, int(req.forge_video_max_frames)))

        def task(jm: JobManager) -> None:
            jm.step_total = 1
            jm.step_index = 1
            work_pack = tmp_dir / f"forge_angles_{ts}"
            cmd = [
                str(bins["t5_py"]), str(bins["t5_dir"] / "run_forge.py"), "angles",
                "--name", final_pack_dir.name,
                "--out-dir", str(work_pack),
                "--count", str(max(12, min(200, int(req.forge_angle_count)))),
                "--yaw-max", str(max(15.0, min(55.0, float(req.forge_yaw_max)))),
                "--pitch-max", str(max(8.0, min(28.0, float(req.forge_pitch_max)))),
                "--min-id", str(max(0.2, min(0.85, float(req.forge_min_id)))),
            ]
            if batch_path is not None:
                cmd += ["--source-dir", str(batch_path)]
            if vid_paths:
                cmd += ["--source-videos", *[str(p) for p in vid_paths], "--video-step", str(v_step), "--video-max-frames", str(v_max)]
            if not req.forge_expressions:
                cmd.append("--no-expressions")
            if req.forge_lighting_aug:
                cmd.append("--lighting-aug")
            rc = jm.run_cmd(cmd, bins["t5_dir"], f"Generate 3D Angle Pack ({final_pack_dir.name})")
            if rc != 0 or jm.cancel_requested:
                shutil.rmtree(work_pack, ignore_errors=True)
                raise RuntimeError(f"3D angle pack generation failed (exit {rc})")
            shutil.move(str(work_pack), str(final_pack_dir))
            jm.log(f"[DONE] Saved 3D Angle Pack -> {final_pack_dir}")
            sheet = final_pack_dir / "_meta" / "contact_sheet.jpg"
            if sheet.is_file():
                jm.add_output(sheet, "image")

        return {"job_id": jobs.start(f"3D Angle Pack ({final_pack_dir.name})", task)}

    if req.job_type in ("forge_train", "forge_a_to_c1"):
        batch_path = None
        if req.source_batch:
            batch_path = resolve_virtual_path(req.source_batch, allowed_keys=("session", "angle_packs"))
            if not batch_path.is_dir() or not _list_media(batch_path, IMAGE_EXTS):
                raise HTTPException(status_code=400, detail="Selected source folder has no photos.")
        vid_paths = []
        for vp in (req.forge_videos or []):
            p = resolve_virtual_path(vp, allowed_keys=("session", "outputs"))
            if p.is_file():
                vid_paths.append(p)
        if batch_path is None and not vid_paths:
            raise HTTPException(status_code=400, detail="Select a Source Photo Batch / Angle Pack, upload Training Video(s), or combine both.")
        if not bins["t5_py"].is_file() or not (bins["t5_dir"] / "run_forge.py").is_file():
            raise HTTPException(status_code=500, detail="Character Forge engine is not installed.")

        fallback_stem = batch_path.name if batch_path is not None else vid_paths[0].stem
        char_name = sanitize_output_stem(req.forge_name) or sanitize_output_stem(fallback_stem) or f"character_{ts}"
        ckpt_dir = get_checkpoints_dir() / char_name
        out_dfm = get_characters_dir() / f"{char_name}.dfm"
        res_val = 320 if int(req.forge_resolution) >= 320 else (256 if int(req.forge_resolution) >= 256 else 224)
        iters_val = max(200, min(500000, int(req.forge_iters)))
        bs_val = max(2, min(32, int(req.forge_batch_size)))
        v_step = max(0.1, min(5.0, float(req.forge_video_step)))
        v_max = max(15, min(600, int(req.forge_video_max_frames)))
        run_opt_a = req.job_type == "forge_a_to_c1"

        pre_dir: Optional[Path] = None
        if req.forge_pretrained and req.forge_pretrained.strip():
            pre_root = (bins["t5_dir"] / "pretrained").resolve()
            cand = (pre_root / req.forge_pretrained.strip()).resolve()
            if pre_root not in cand.parents or not cand.is_dir():
                raise HTTPException(status_code=400, detail=f"Selected pretrained model not found: {req.forge_pretrained}")
            pre_dir = cand

        def task(jm: JobManager) -> None:
            jm.step_total = 2 if run_opt_a else 1
            step_num = 0
            train_source_dir: Optional[Path] = batch_path
            train_source_videos: List[Path] = list(vid_paths)

            if run_opt_a:
                step_num += 1
                jm.step_index = step_num
                packs_root = get_angle_packs_dir()
                packs_root.mkdir(parents=True, exist_ok=True)
                final_pack_dir = packs_root / char_name
                idx = 2
                while final_pack_dir.exists():
                    final_pack_dir = packs_root / f"{char_name}_{idx}"
                    idx += 1
                work_pack = tmp_dir / f"forge_angles_{ts}"
                cmd_a = [
                    str(bins["t5_py"]), str(bins["t5_dir"] / "run_forge.py"), "angles",
                    "--name", final_pack_dir.name,
                    "--out-dir", str(work_pack),
                    "--count", str(max(12, min(200, int(req.forge_angle_count)))),
                    "--yaw-max", str(max(15.0, min(55.0, float(req.forge_yaw_max)))),
                    "--pitch-max", str(max(8.0, min(28.0, float(req.forge_pitch_max)))),
                    "--min-id", str(max(0.2, min(0.85, float(req.forge_min_id)))),
                ]
                if batch_path is not None:
                    cmd_a += ["--source-dir", str(batch_path)]
                if vid_paths:
                    cmd_a += ["--source-videos", *[str(p) for p in vid_paths], "--video-step", str(v_step), "--video-max-frames", str(v_max)]
                if not req.forge_expressions:
                    cmd_a.append("--no-expressions")
                if req.forge_lighting_aug:
                    cmd_a.append("--lighting-aug")
                rc_a = jm.run_cmd(cmd_a, bins["t5_dir"], f"Step 1/2 · Generate 3D Angle Pack ({final_pack_dir.name})")
                if rc_a != 0 or jm.cancel_requested:
                    shutil.rmtree(work_pack, ignore_errors=True)
                    raise RuntimeError(f"3D angle pack generation failed (exit {rc_a})")
                shutil.move(str(work_pack), str(final_pack_dir))
                # Pack already contains extracted video frames + photos + 3D angles
                train_source_dir = final_pack_dir
                train_source_videos = []
                sheet = final_pack_dir / "_meta" / "contact_sheet.jpg"
                if sheet.is_file():
                    jm.add_output(sheet, "image")

            step_num += 1
            jm.step_index = step_num
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            with jm.lock:
                jm.live_preview_path = ckpt_dir / "preview.jpg"

            cmd_c1 = [
                str(bins["t5_py"]), str(bins["t5_dir"] / "run_forge.py"), "train",
                "--name", char_name,
                "--checkpoint-dir", str(ckpt_dir),
                "--out-dfm", str(out_dfm),
                "--resolution", str(res_val),
                "--iters", str(iters_val),
                "--batch-size", str(bs_val),
            ]
            if train_source_dir is not None:
                cmd_c1 += ["--source-dir", str(train_source_dir)]
            if train_source_videos:
                cmd_c1 += ["--source-videos", *[str(p) for p in train_source_videos], "--video-step", str(v_step), "--video-max-frames", str(v_max)]
            if pre_dir is not None:
                cmd_c1 += ["--pretrained", str(pre_dir)]
            if not req.forge_two_stage:
                cmd_c1.append("--no-two-stage")
            if not req.forge_resume:
                cmd_c1.append("--fresh")
            pre_tag = f" · {pre_dir.name}" if pre_dir is not None else f" · {res_val}px"
            lbl = f"{'Step 2/2 · ' if run_opt_a else ''}Train Character .dfm ({char_name}{pre_tag})"
            rc_c1 = jm.run_cmd(cmd_c1, bins["t5_dir"], lbl)
            if rc_c1 != 0 or jm.cancel_requested:
                raise RuntimeError(f"Character training stopped (exit {rc_c1}). Checkpoint saved in outputs/checkpoints/{char_name} if reached.")
            prev_img = ckpt_dir / "preview.jpg"
            if prev_img.is_file():
                jm.add_output(prev_img, "image")

        title = f"Character Forge · {char_name}.dfm (Angles → Train)" if run_opt_a else f"Train Character · {char_name}.dfm"
        return {"job_id": jobs.start(title, task)}

    if req.job_type == "prepare":
        if not req.source_batch:
            raise HTTPException(status_code=400, detail="Drop face photos into a batch first.")
        batch_path = resolve_virtual_path(req.source_batch, allowed_keys=("session",))
        if not batch_path.is_dir():
            raise HTTPException(status_code=404, detail="Selected face batch not found.")
        curated_out = ses_dir / "face_batches_curated" / batch_path.name

        def task(jm: JobManager) -> None:
            jm.step_total = 1
            jm.step_index = 1
            cmd = [
                str(bins["t1_py"]), str(bins["t1_dir"] / "run_swap.py"), "prepare",
                "--source-dir", str(batch_path),
                "--out-dir", str(curated_out),
            ]
            rc = jm.run_cmd(cmd, bins["t1_dir"], f"Curate & add angles ({batch_path.name})")
            if rc != 0:
                raise RuntimeError(f"prepare failed (exit {rc})")

        return {"job_id": jobs.start(f"Prepare Batch: {batch_path.name}", task)}

    if req.job_type == "cut_clip":
        if not req.target_video:
            raise HTTPException(status_code=400, detail="Upload a target video first.")
        video_file = resolve_virtual_path(req.target_video, allowed_keys=("session",))
        if not video_file.is_file():
            raise HTTPException(status_code=404, detail="Target video not found.")
        clip_out = ses_dir / "target_videos" / f"{video_file.stem}_clip_{req.duration}s.mp4"

        def task(jm: JobManager) -> None:
            jm.step_total = 1
            jm.step_index = 1
            cmd = [
                str(bins["ffmpeg"]), "-y",
                "-ss", req.start_time,
                "-i", str(video_file),
                "-t", str(req.duration),
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "16",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                "-b:a", "192k",
                "-movflags", "+faststart",
                str(clip_out),
            ]
            rc = jm.run_cmd(cmd, STUDIO_ROOT, f"Cut {req.duration}s clip from {video_file.name}")
            if rc != 0:
                raise RuntimeError(f"FFmpeg clip cut failed (exit {rc})")
            jm.add_output(clip_out, "video")

        return {"job_id": jobs.start(f"Cut {req.duration}s Clip", task)}

    if req.job_type == "stabilize_only":
        if not req.stabilize_input:
            raise HTTPException(status_code=400, detail="stabilize_input is required.")
        inp = resolve_virtual_path(req.stabilize_input, allowed_keys=("outputs", "session"))

        def task(jm: JobManager) -> None:
            jm.step_total = 1
            jm.step_index = 1
            out = unique_output_path(inp.parent, f"{inp.stem}_stabilized", ".mp4")
            cmd = [
                str(bins["t1_py"]), str(bins["t1_dir"] / "run_swap.py"), "stabilize", str(inp),
                "-o", str(out), "--radius", str(req.stab_radius), "--strength", str(req.stab_strength),
            ]
            rc = jm.run_cmd(cmd, bins["t1_dir"], f"Optical-Flow Deflicker ({inp.name})")
            if rc != 0:
                raise RuntimeError(f"stabilize failed (exit {rc})")
            jm.add_output(out, "video")

        return {"job_id": jobs.start(f"Deflicker {inp.name}", task)}

    if req.job_type == "image_pipeline":
        if not req.target_images:
            raise HTTPException(status_code=400, detail="Upload and select at least one target image.")
        targets = [resolve_virtual_path(p, allowed_keys=("session",)) for p in req.target_images]
        dfm_file = resolve_virtual_path(req.dfm_model, allowed_keys=("characters",)) if req.dfm_model else None
        source_dir = resolve_virtual_path(req.source_batch, allowed_keys=("session", "angle_packs")) if (req.source_batch and not dfm_file) else None
        if req.apply_faceswap:
            if dfm_file is not None:
                if not dfm_file.is_file() or dfm_file.suffix.lower() != ".dfm":
                    raise HTTPException(status_code=404, detail="Selected Character .dfm file not found.")
            elif source_dir is None or not source_dir.is_dir() or not _list_media(source_dir, IMAGE_EXTS):
                raise HTTPException(status_code=400, detail="Upload Face Source photo(s) or select a Saved Character (.dfm).")

        has_tool2 = bool(req.clothes_path or req.pose_path or req.hair_ref_paths or req.ref_path)
        has_tool3 = bool(req.accessory_path)

        def task(jm: JobManager) -> None:
            steps_per_img = (1 if has_tool2 else 0) + (1 if req.apply_faceswap else 0) + (1 if has_tool3 else 0)
            if steps_per_img == 0:
                raise RuntimeError("Enable Face Swap or upload at least one optional Clothes / Pose / Hair / Reference / Accessory file.")
            jm.step_total = len(targets) * steps_per_img
            step_num = 0
            work_dir = tmp_dir / f"work_img_{ts}"
            work_dir.mkdir(parents=True, exist_ok=True)
            out_dir = out_root / "images"

            for img_idx, img in enumerate(targets, 1):
                cur_img = img
                if custom_stem:
                    final_stem = f"{custom_stem}_{img_idx}" if len(targets) > 1 else custom_stem
                else:
                    final_stem = f"{img.stem}_{ts}"

                last_step = "tool3" if has_tool3 else ("tool1" if req.apply_faceswap else "tool2")

                if has_tool2:
                    step_num += 1
                    jm.step_index = step_num
                    edit_out = (
                        unique_output_path(out_dir, final_stem, ".png")
                        if last_step == "tool2"
                        else (work_dir / f"{img_idx}_edit.png")
                    )
                    cmd = [
                        str(bins["t2_py"]), str(bins["t2_dir"] / "run_image_edit.py"), "edit",
                        "--target", str(cur_img),
                        "--size", str(req.edit_size),
                        "--output", str(edit_out),
                    ]
                    if req.clothes_path:
                        cmd.extend(["--clothes", str(resolve_virtual_path(req.clothes_path, allowed_keys=("session",)))])
                    if req.pose_path:
                        cmd.extend(["--pose", str(resolve_virtual_path(req.pose_path, allowed_keys=("session",)))])
                    if req.hair_ref_paths:
                        cmd.append("--hair-ref")
                        cmd.extend([str(resolve_virtual_path(hp, allowed_keys=("session",))) for hp in req.hair_ref_paths])
                    if req.ref_path:
                        cmd.extend(["--ref", str(resolve_virtual_path(req.ref_path, allowed_keys=("session",)))])
                    if not req.use_lora:
                        cmd.append("--no-lora")
                    rc = jm.run_cmd(cmd, bins["t2_dir"], f"Image Edit: {img.name}")
                    if rc != 0:
                        raise RuntimeError(f"Image edit failed on {img.name} (exit {rc})")
                    cur_img = edit_out

                if req.apply_faceswap and (dfm_file is not None or source_dir is not None):
                    step_num += 1
                    jm.step_index = step_num
                    swap_ext = cur_img.suffix.lower() or ".png"
                    swap_out = (
                        unique_output_path(out_dir, final_stem, swap_ext)
                        if last_step == "tool1"
                        else (work_dir / f"{img_idx}_swapped{swap_ext}")
                    )
                    cmd = [
                        str(bins["t1_py"]), str(bins["t1_dir"] / "run_swap.py"), "image",
                        "--target", str(cur_img),
                        "--output", str(swap_out),
                        "--enhancer", req.enhancer,
                        "--blend", str(req.enhancer_blend),
                        "--occluder", req.occluder,
                    ]
                    if dfm_file is not None:
                        cmd.extend(["--dfm-model", str(dfm_file), "--dfm-morph", str(req.dfm_morph)])
                    else:
                        cmd.extend(["--source-dir", str(source_dir), "--swapper", req.swapper])
                    if req.restore_expr:
                        cmd.extend(["--restore-expr", "--expr-factor", str(req.expr_factor)])
                    if req.no_enhance:
                        cmd.append("--no-enhance")
                    swap_lbl = f"Face Swap ({dfm_file.stem}.dfm) → {img.name}" if dfm_file else f"Face Swap → {img.name}"
                    rc = jm.run_cmd(cmd, bins["t1_dir"], swap_lbl)
                    if rc != 0:
                        raise RuntimeError(f"Image face swap failed on {img.name} (exit {rc})")
                    cur_img = swap_out

                if has_tool3:
                    step_num += 1
                    jm.step_index = step_num
                    fx_out = unique_output_path(out_dir, final_stem, ".png")
                    cmd = [
                        str(bins["t3_py"]), str(bins["t3_dir"] / "run_video_fx.py"), "apply",
                        "--image", str(cur_img),
                        "--output", str(fx_out),
                        "--accessory", str(resolve_virtual_path(req.accessory_path, allowed_keys=("session",))),
                        "--accessory-type", req.accessory_type,
                        "--accessory-scale", str(req.accessory_scale),
                        "--accessory-x-offset", str(req.accessory_x_offset),
                        "--accessory-y-offset", str(req.accessory_y_offset),
                    ]
                    if not req.accessory_occlusion:
                        cmd.append("--no-occlusion")
                    rc = jm.run_cmd(cmd, bins["t3_dir"], f"Accessory Overlay → {img.name}")
                    if rc != 0:
                        raise RuntimeError(f"Accessory overlay failed on {img.name} (exit {rc})")
                    cur_img = fx_out

                jm.add_output(cur_img, "image")

        return {"job_id": jobs.start(f"Image Pipeline ({len(targets)} image(s))", task)}

    if req.job_type == "video_pipeline":
        if not req.target_video:
            raise HTTPException(status_code=400, detail="Upload a target video first.")
        video_file = resolve_virtual_path(req.target_video, allowed_keys=("session",))
        if not video_file.is_file():
            raise HTTPException(status_code=404, detail="Target video not found.")

        has_explicit_subjects = bool(req.subjects)
        mappings = list(req.subjects)
        if not mappings:
            if req.dfm_model:
                dfm_p = resolve_virtual_path(req.dfm_model, allowed_keys=("characters",))
                if not dfm_p.is_file() or dfm_p.suffix.lower() != ".dfm":
                    raise HTTPException(status_code=404, detail="Selected Character .dfm file not found.")
                mappings = [SubjectMapping(position=0, dfm_model=req.dfm_model)]
            elif req.source_batch:
                batch_p = resolve_virtual_path(req.source_batch, allowed_keys=("session", "angle_packs"))
                if batch_p.is_dir() and _list_media(batch_p, IMAGE_EXTS):
                    mappings = [SubjectMapping(position=0, source_batch=req.source_batch)]
        has_tool3 = bool(req.accessory_path)
        if not mappings and not has_tool3 and not req.stabilize:
            raise HTTPException(status_code=400, detail="Upload Face Source photo(s), select a Saved Character (.dfm), upload an Accessory PNG, or enable Deflicker.")

        def task(jm: JobManager) -> None:
            jm.step_total = len(mappings) + (1 if has_tool3 else 0) + (1 if req.stabilize else 0)
            step_num = 0
            cur_video = video_file
            work_dir = tmp_dir / f"work_vid_{ts}"
            work_dir.mkdir(parents=True, exist_ok=True)
            out_base = out_root / ("videos" if req.video_mode == "full" else "tests")
            out_base.mkdir(parents=True, exist_ok=True)

            final_stem = custom_stem if custom_stem else f"{video_file.stem}_{ts}"

            # Decide selector mode safely:
            # - Single subject without explicit multi-subject mapping (or Single-Subject Lock ON) -> mode=one
            #   so blank/intro/no-face frames at Frame #0 NEVER silently skip the entire video!
            # - Multi-subject or explicit reference-mode -> verify reference_frame actually contains face(s)
            #   in <1s BEFORE launching a long GPU render.
            use_one_mode = (len(mappings) == 1) and (req.single_subject_lock or not has_explicit_subjects)
            effective_ref_frame = req.reference_frame

            if mappings and not use_one_mode:
                jm.log(f"[Pre-flight] Verifying faces on reference Frame #{effective_ref_frame}...")
                probe_dir = work_dir / "preflight_ref"
                probe = _probe_video_frame_faces(
                    cur_video,
                    effective_ref_frame,
                    probe_dir,
                    score=0.35,
                    auto_find=False,
                )
                needed = max(m.position for m in mappings) + 1
                found_count = len(probe.get("faces", []))
                if found_count < needed:
                    # Try auto-finding a face frame so we can report the exact frame to use
                    hint_probe = _probe_video_frame_faces(
                        cur_video,
                        effective_ref_frame,
                        work_dir / "preflight_hint",
                        score=0.35,
                        auto_find=True,
                    )
                    hint_faces = len(hint_probe.get("faces", []))
                    hint_frame = hint_probe.get("frame_number")
                    hint_msg = (
                        f" First detected face is at Frame #{hint_frame} ({hint_faces} face(s)). "
                        f"Click 'Detect Subjects in Frame' or enable 'Single-Subject Lock (mode=one)'."
                        if hint_faces > 0
                        else " No faces were detected anywhere in the scanned frames."
                    )
                    raise RuntimeError(
                        f"Pre-flight aborted: Reference Frame #{effective_ref_frame} has {found_count} face(s), "
                        f"but Subject #{needed - 1} requires at least {needed}.{hint_msg}"
                    )
                jm.log(f"[Pre-flight] OK — {found_count} face(s) confirmed on Frame #{effective_ref_frame}.")
            elif mappings:
                jm.log("[Pre-flight] Using Single-Subject Lock (mode=one) — swaps primary face on every frame where a face appears.")

            for idx, subj in enumerate(mappings, 1):
                step_num += 1
                jm.step_index = step_num
                swap_ext = cur_video.suffix.lower() or ".mp4"
                swap_out = work_dir / f"swap_s{subj.position}_{idx}{swap_ext}"
                selector = "one" if use_one_mode else "reference"

                cmd = [
                    str(bins["t1_py"]), str(bins["t1_dir"] / "run_swap.py"),
                    "full" if req.video_mode == "full" else "test",
                    "--video", str(cur_video),
                    "--output", str(swap_out),
                    "--enhancer", req.enhancer,
                    "--blend", str(req.enhancer_blend),
                    "--occluder", req.occluder,
                    "--face-selector", selector,
                    "--ref-position", str(subj.position),
                    "--ref-distance", str(req.ref_distance),
                    "--ref-frame", str(effective_ref_frame),
                ]
                if subj.dfm_model:
                    dfm_path = resolve_virtual_path(subj.dfm_model, allowed_keys=("characters",))
                    if not dfm_path.is_file() or dfm_path.suffix.lower() != ".dfm":
                        raise RuntimeError(f"Character .dfm model '{dfm_path.name}' not found.")
                    cmd.extend(["--dfm-model", str(dfm_path), "--dfm-morph", str(req.dfm_morph)])
                    step_label = f"Swap Subject #{subj.position} ({dfm_path.stem}.dfm)"
                else:
                    if not subj.source_batch:
                        raise RuntimeError(f"No face batch or character .dfm assigned for Subject #{subj.position}.")
                    batch_dir = resolve_virtual_path(subj.source_batch, allowed_keys=("session", "angle_packs"))
                    if not batch_dir.is_dir() or not _list_media(batch_dir, IMAGE_EXTS):
                        raise RuntimeError(f"Face batch '{batch_dir.name}' has no photos.")
                    cmd.extend(["--source-dir", str(batch_dir), "--swapper", req.swapper])
                    step_label = f"Swap Subject #{subj.position} ({batch_dir.name})"

                if req.restore_expr:
                    cmd.extend(["--restore-expr", "--expr-factor", str(req.expr_factor)])
                if req.no_enhance:
                    cmd.append("--no-enhance")

                rc = jm.run_cmd(cmd, bins["t1_dir"], step_label)
                if rc != 0:
                    raise RuntimeError(f"Video face swap failed on Subject #{subj.position} (exit {rc})")
                cur_video = swap_out

            if has_tool3:
                step_num += 1
                jm.step_index = step_num
                fx_out = work_dir / "fx.mp4"
                cmd = [
                    str(bins["t3_py"]), str(bins["t3_dir"] / "run_video_fx.py"), "apply",
                    "--video", str(cur_video),
                    "--output", str(fx_out),
                    "--smooth", str(req.fx_smooth),
                    "--accessory", str(resolve_virtual_path(req.accessory_path, allowed_keys=("session",))),
                    "--accessory-type", req.accessory_type,
                    "--accessory-scale", str(req.accessory_scale),
                    "--accessory-x-offset", str(req.accessory_x_offset),
                    "--accessory-y-offset", str(req.accessory_y_offset),
                ]
                if not req.accessory_occlusion:
                    cmd.append("--no-occlusion")
                rc = jm.run_cmd(cmd, bins["t3_dir"], "Apply Accessory Overlay")
                if rc != 0:
                    raise RuntimeError(f"Accessory overlay failed (exit {rc})")
                cur_video = fx_out

            if req.stabilize:
                step_num += 1
                jm.step_index = step_num
                stab_out = work_dir / "stabilized.mp4"
                cmd = [
                    str(bins["t1_py"]), str(bins["t1_dir"] / "run_swap.py"), "stabilize", str(cur_video),
                    "-o", str(stab_out),
                    "--radius", str(req.stab_radius),
                    "--strength", str(req.stab_strength),
                ]
                rc = jm.run_cmd(cmd, bins["t1_dir"], "Optical-Flow Temporal Deflicker")
                if rc != 0:
                    raise RuntimeError(f"Temporal stabilization failed (exit {rc})")
                cur_video = stab_out

            # Atomic publish to outputs/ ONLY after all steps succeeded (prevents corrupt partial .mp4 on cancel)
            if jm.cancel_requested or not cur_video.is_file():
                raise RuntimeError("Job cancelled before output completed.")
            final_ext = cur_video.suffix.lower() or ".mp4"
            final_out = unique_output_path(out_base, final_stem, final_ext)
            shutil.move(str(cur_video), str(final_out))
            jm.log(f"[DONE] Saved finished video -> {final_out}")
            jm.add_output(final_out, "video")

        return {"job_id": jobs.start(f"Video Pipeline ({video_file.name})", task)}

    raise HTTPException(status_code=400, detail=f"Unknown job_type '{req.job_type}'.")


@app.get("/api/jobs/current")
def get_current_job():
    return jobs.snapshot()


@app.post("/api/jobs/cancel")
def cancel_current_job():
    return jobs.cancel()
