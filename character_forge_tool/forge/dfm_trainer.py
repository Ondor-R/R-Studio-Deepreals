"""
Option C1: Native PyTorch RTX 5060 Ti Universal .dfm Character Template Trainer & ONNX Exporter.

Trains a DeepFaceLab AMP-style dual-inter encoder-decoder in native PyTorch (bf16 Tensor Cores)
and exports a standard ONNX .dfm model directly compatible with FaceFusion's built-in `deep_swapper`:
  - Inputs : `in_face:0` [1, H, W, 3] float32 BGR in [0,1], `morph_value:0` [1] float32 in [0,1]
  - Outputs: `out_face_mask` [1, H, W, 1], `out_celeb_face` [1, H, W, 3], `out_celeb_face_mask` [1, H, W, 1]
  - Template: `dfl_whole_face`
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import signal
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}


# ==================== MODEL ARCHITECTURE (AMP-STYLE DUAL-INTER) ====================
class PixelNorm(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(torch.mean(x * x, dim=1, keepdim=True) + 1e-6)


class DownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=5, stride=2, padding=2)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.res = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.conv(x))
        return self.act(h + self.res(h))


class ResBlock(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1),
        )
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class UpBlock(nn.Module):
    """Sub-pixel (PixelShuffle) upsampling block for artifact-free facial detail."""

    def __init__(self, in_ch: int, out_ch: int, with_res: bool = True) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch * 4, kernel_size=3, stride=1, padding=1)
        self.ps = nn.PixelShuffle(2)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.res = ResBlock(out_ch) if with_res else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.ps(self.conv(x)))
        return self.res(h)


class InterBranch(nn.Module):
    """Bottleneck branch mapping shared spatial features into identity/pose latent."""

    def __init__(self, in_ch: int, out_ch: int, grid_size: int) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.pool_dim = 256
        self.proj_spatial = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            ResBlock(out_ch),
        )
        # Global identity/structure modulator (GlobalAveragePool exports cleanly to ONNX for both 224 & 256px)
        self.global_fc = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(in_ch, self.pool_dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(self.pool_dim, out_ch * 2),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.proj_spatial(z)
        g = self.global_fc(z)
        scale, bias = g.chunk(2, dim=1)
        scale = scale.unsqueeze(-1).unsqueeze(-1)
        bias = bias.unsqueeze(-1).unsqueeze(-1)
        return h * (1.0 + 0.25 * torch.tanh(scale)) + 0.25 * bias


class FaceDecoder(nn.Module):
    def __init__(self, in_ch: int, base_ch: int = 64) -> None:
        super().__init__()
        # 4 PixelShuffle stages: H/16 -> H/8 -> H/4 -> H/2 -> H
        self.up1 = UpBlock(in_ch, base_ch * 8, with_res=True)     # 512
        self.up2 = UpBlock(base_ch * 8, base_ch * 4, with_res=True)  # 256
        self.up3 = UpBlock(base_ch * 4, base_ch * 2, with_res=True)  # 128
        self.up4 = UpBlock(base_ch * 2, base_ch, with_res=True)      # 64
        self.out_rgb = nn.Conv2d(base_ch, 3, kernel_size=3, stride=1, padding=1)

        # Clean smooth mask decoder branch
        self.m_up1 = UpBlock(in_ch, base_ch * 2, with_res=False)
        self.m_up2 = UpBlock(base_ch * 2, base_ch, with_res=False)
        self.m_up3 = UpBlock(base_ch, base_ch // 2, with_res=False)
        self.m_up4 = UpBlock(base_ch // 2, base_ch // 4, with_res=False)
        self.out_mask = nn.Conv2d(base_ch // 4, 1, kernel_size=3, stride=1, padding=1)

    def forward(self, code: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.up4(self.up3(self.up2(self.up1(code))))
        rgb = torch.sigmoid(self.out_rgb(h))
        m = self.m_up4(self.m_up3(self.m_up2(self.m_up1(code))))
        mask = torch.sigmoid(self.out_mask(m))
        return rgb, mask


class UniversalAMPNet(nn.Module):
    def __init__(self, resolution: int = 224, e_ch: int = 64, ae_ch: int = 192, d_ch: int = 48) -> None:
        super().__init__()
        assert resolution in (224, 256), f"Unsupported resolution {resolution}; use 224 or 256."
        self.resolution = resolution
        grid_size = resolution // 16

        self.encoder = nn.Sequential(
            DownBlock(3, e_ch),
            DownBlock(e_ch, e_ch * 2),
            DownBlock(e_ch * 2, e_ch * 4),
            DownBlock(e_ch * 4, e_ch * 6),
            PixelNorm(),
        )
        enc_out = e_ch * 6
        self.inter_src = InterBranch(enc_out, ae_ch, grid_size)
        self.inter_dst = InterBranch(enc_out, ae_ch, grid_size)
        self.decoder = FaceDecoder(ae_ch * 2, base_ch=d_ch)

    def forward_src(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        c_src = self.inter_src(z)
        return self.decoder(torch.cat([c_src, c_src], dim=1))

    def forward_dst(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        c_dst = self.inter_dst(z)
        return self.decoder(torch.cat([c_dst, c_dst], dim=1))

    def forward_swap(self, x: torch.Tensor, morph: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        c_src = self.inter_src(z)
        c_dst = self.inter_dst(z)
        m = morph.view(-1, 1, 1, 1)
        c_mix = c_dst * (1.0 - m) + c_src * m
        celeb_face, celeb_mask = self.decoder(torch.cat([c_mix, c_src], dim=1))
        _, target_mask = self.decoder(torch.cat([c_dst, c_dst], dim=1))
        return target_mask, celeb_face, celeb_mask


class DFMExportWrapper(nn.Module):
    """Wraps UniversalAMPNet to match FaceFusion deep_swapper NHWC BGR ONNX contract."""

    def __init__(self, net: UniversalAMPNet) -> None:
        super().__init__()
        self.net = net

    def forward(self, in_face: torch.Tensor, morph_value: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # in_face: [1, H, W, 3] float32 [0,1] BGR -> NCHW
        x = in_face.permute(0, 3, 1, 2).contiguous()
        target_mask, celeb_face, celeb_mask = self.net.forward_swap(x, morph_value)
        return (
            target_mask.permute(0, 2, 3, 1).contiguous(),
            celeb_face.permute(0, 2, 3, 1).contiguous(),
            celeb_mask.permute(0, 2, 3, 1).contiguous(),
        )


# ==================== LOSSES (DSSIM + SOBEL EDGE + EYES/MOUTH PRIORITY) ====================
def _ssim_map(x: torch.Tensor, y: torch.Tensor, window_size: int = 7) -> torch.Tensor:
    pad = window_size // 2
    mu_x = F.avg_pool2d(x, window_size, stride=1, padding=pad)
    mu_y = F.avg_pool2d(y, window_size, stride=1, padding=pad)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = F.avg_pool2d(x * x, window_size, stride=1, padding=pad) - mu_x2
    sigma_y2 = F.avg_pool2d(y * y, window_size, stride=1, padding=pad) - mu_y2
    sigma_xy = F.avg_pool2d(x * y, window_size, stride=1, padding=pad) - mu_xy

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim = ((2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)) / ((mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2) + 1e-6)
    return torch.clamp((1.0 - ssim) * 0.5, 0.0, 1.0)


def _sobel_edges(x: torch.Tensor) -> torch.Tensor:
    gx = x[:, :, :, 1:] - x[:, :, :, :-1]
    gy = x[:, :, 1:, :] - x[:, :, :-1, :]
    return F.pad(gx.abs(), (0, 1, 0, 0)) + F.pad(gy.abs(), (0, 0, 0, 1))


def build_feature_priority_map(res: int, device: torch.device) -> torch.Tensor:
    """Extra weight on eyes, nose, and mouth region in dfl_whole_face coordinates."""
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, res, device=device),
        torch.linspace(0.0, 1.0, res, device=device),
        indexing="ij",
    )
    # Eyes around y=0.39, x=0.35 & 0.63; Mouth around y=0.69, x=0.49
    eyes = torch.exp(-(((yy - 0.39) / 0.11) ** 2 + ((xx - 0.49) / 0.24) ** 2))
    mouth = torch.exp(-(((yy - 0.68) / 0.10) ** 2 + ((xx - 0.49) / 0.18) ** 2))
    w = 1.0 + 1.8 * eyes + 1.4 * mouth
    return w.view(1, 1, res, res)


def face_recon_loss(
    pred_rgb: torch.Tensor,
    pred_mask: torch.Tensor,
    tgt_rgb: torch.Tensor,
    tgt_mask: torch.Tensor,
    prio_map: torch.Tensor,
) -> torch.Tensor:
    # Weighted mask: 1.0 inside face (boosted on eyes/mouth), 0.12 outside face for smooth edges
    m_blur = F.avg_pool2d(tgt_mask, 5, stride=1, padding=2)
    weight = (0.12 + 0.88 * m_blur) * prio_map

    l1 = (torch.abs(pred_rgb - tgt_rgb) * weight).mean()
    dssim_7 = (_ssim_map(pred_rgb, tgt_rgb, 7) * weight).mean()
    dssim_11 = (_ssim_map(pred_rgb, tgt_rgb, 11) * weight).mean()
    edge = (torch.abs(_sobel_edges(pred_rgb) - _sobel_edges(tgt_rgb)) * weight).mean()
    mask_loss = F.l1_loss(pred_mask, tgt_mask) + 0.25 * F.binary_cross_entropy(pred_mask.clamp(1e-4, 1.0 - 1e-4), tgt_mask)
    return 10.0 * l1 + 6.0 * (dssim_7 + dssim_11) + 2.5 * edge + 2.5 * mask_loss


# ==================== DATASET & ELASTIC WARP AUGMENTATION ====================
def _random_elastic_warp(img: np.ndarray, mask: np.ndarray, res: int, use_warp: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Produce (warped_input, target_img, target_mask) following DeepFaceLab warp -> polish training."""
    if img.shape[0] != res or img.shape[1] != res:
        img = cv2.resize(img, (res, res), interpolation=cv2.INTER_AREA)
    if mask.shape[0] != res or mask.shape[1] != res:
        mask = cv2.resize(mask, (res, res), interpolation=cv2.INTER_LINEAR)

    # Random horizontal flip (50%)
    if random.random() < 0.5:
        img = cv2.flip(img, 1)
        mask = cv2.flip(mask, 1)

    # Mild shared affine transform (tighter during Polish stage)
    ang_lim = 12.0 if use_warp else 6.0
    sc_lim = 0.07 if use_warp else 0.03
    tr_lim = 0.05 if use_warp else 0.02
    angle = random.uniform(-ang_lim, ang_lim)
    scale = random.uniform(1.0 - sc_lim, 1.0 + sc_lim)
    tx = random.uniform(-tr_lim, tr_lim) * res
    ty = random.uniform(-tr_lim, tr_lim) * res
    mat = cv2.getRotationMatrix2D((res * 0.5, res * 0.5), angle, scale)
    mat[0, 2] += tx
    mat[1, 2] += ty
    tgt_img = cv2.warpAffine(img, mat, (res, res), borderMode=cv2.BORDER_REPLICATE)
    tgt_mask = cv2.warpAffine(mask, mat, (res, res), borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    if use_warp:
        # Stage 1 (Warp): Elastic grid warp applied ONLY to encoder input (forces real pose/expression learning)
        grid_n = 5
        cell = res / (grid_n - 1)
        gx = np.linspace(0, res - 1, grid_n, dtype=np.float32)
        gy = np.linspace(0, res - 1, grid_n, dtype=np.float32)
        mx, my = np.meshgrid(gx, gy)
        jitter = cell * 0.18
        dx = np.random.uniform(-jitter, jitter, size=mx.shape).astype(np.float32)
        dy = np.random.uniform(-jitter, jitter, size=my.shape).astype(np.float32)
        dx[0, :] = dx[-1, :] = dx[:, 0] = dx[:, -1] = 0.0
        dy[0, :] = dy[-1, :] = dy[:, 0] = dy[:, -1] = 0.0
        map_x = cv2.resize(mx + dx, (res, res), interpolation=cv2.INTER_CUBIC)
        map_y = cv2.resize(my + dy, (res, res), interpolation=cv2.INTER_CUBIC)
        warped = cv2.remap(tgt_img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    else:
        # Stage 2 (Polish): Disable elastic warp so model locks in razor-sharp eyes, teeth, and skin pores
        warped = tgt_img

    # Color / lighting + FaceFusion unsharp-mask jitter on encoder input
    inp_f = warped.astype(np.float32)
    if random.random() < (0.7 if use_warp else 0.45):
        alpha = random.uniform(0.84, 1.16) if use_warp else random.uniform(0.92, 1.08)
        beta = random.uniform(-14.0, 14.0) if use_warp else random.uniform(-7.0, 7.0)
        ch_mul = np.array([random.uniform(0.92, 1.08) for _ in range(3)], dtype=np.float32)
        inp_f = np.clip(inp_f * alpha * ch_mul + beta, 0.0, 255.0)
    if random.random() < 0.35:
        # Match FaceFusion deep_swapper prepare_crop_frame unsharp mask
        blur = cv2.GaussianBlur(inp_f, (0, 0), 2.0)
        inp_f = np.clip(inp_f * 1.75 - blur * 0.75, 0.0, 255.0)

    return inp_f.astype(np.uint8), tgt_img, tgt_mask


def _domain_randomize_as_dst(img: np.ndarray, mask: np.ndarray, res: int, use_warp: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fallback generic dst synthesizer when user hasn't added a separate generic_dst folder yet."""
    sx = random.uniform(0.86, 1.14)
    sy = random.uniform(0.86, 1.14)
    h, w = img.shape[:2]
    mat = np.array([[sx, 0.0, w * (1 - sx) * 0.5], [0.0, sy, h * (1 - sy) * 0.5]], dtype=np.float32)
    d_img = cv2.warpAffine(img, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
    d_mask = cv2.warpAffine(mask, mat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    hsv = cv2.cvtColor(d_img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-12.0, 12.0)) % 180.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.75, 1.25), 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * random.uniform(0.75, 1.25), 0, 255)
    d_img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return _random_elastic_warp(d_img, d_mask, res, use_warp=use_warp)


def prepare_aligned_faceset(raw_dir: Path, cache_dir: Path, res: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Load an Option A Angle Pack (already dfl_whole_face aligned + masks/) OR auto-align
    any raw photo folder using yoloface_8n + 2dfan4 + xseg_3 into RAM for blazing-fast GPU training.
    """
    masks_dir = raw_dir / "masks"
    meta_file = raw_dir / "_meta" / "pack_meta.json"
    is_aligned_pack = masks_dir.is_dir() and meta_file.is_file()

    pairs: List[Tuple[np.ndarray, np.ndarray]] = []

    if is_aligned_pack:
        imgs = sorted(p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        for p in imgs:
            im = cv2.imread(str(p))
            if im is None:
                continue
            mp = masks_dir / f"{p.stem}.png"
            mk = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) if mp.is_file() else None
            if mk is None:
                mk = np.full(im.shape[:2], 255, dtype=np.uint8)
            pairs.append((cv2.resize(im, (res, res), interpolation=cv2.INTER_AREA), cv2.resize(mk, (res, res), interpolation=cv2.INTER_LINEAR)))
        return pairs

    # Raw unaligned photo folder -> align cleanly once & cache into cache_dir
    cache_imgs = cache_dir / "imgs"
    cache_masks = cache_dir / "masks"
    cache_imgs.mkdir(parents=True, exist_ok=True)
    cache_masks.mkdir(parents=True, exist_ok=True)

    raw_files = sorted(p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not raw_files:
        return []

    from .angle_engine import AngleForgeEngine, lm68_to_lm5, warp_by_lm5

    print(f"Auto-aligning {len(raw_files)} photo(s) from {raw_dir.name} to dfl_whole_face ({res}px) + xseg_3 masks...")
    eng = AngleForgeEngine(use_cuda=True)
    kept = 0
    for idx, p in enumerate(raw_files, 1):
        im = cv2.imread(str(p))
        if im is None:
            continue
        det = eng.detect_primary_face(im, score_thresh=0.35)
        if det is None:
            continue
        bbox, _ = det
        lm68 = eng.detect_lm68(im, bbox)
        lm5 = lm68_to_lm5(lm68)
        aligned, _ = warp_by_lm5(im, lm5, "dfl_whole_face", (res, res))
        mask = cv2.resize(eng.get_xseg_mask(aligned), (res, res), interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(str(cache_imgs / f"f_{idx:04d}.jpg"), aligned, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(cache_masks / f"f_{idx:04d}.png"), mask)
        pairs.append((aligned, mask))
        kept += 1
    del eng
    print(f"Aligned {kept}/{len(raw_files)} faces.")
    return pairs


def extract_dst_from_video(video_path: Path, out_dir: Path, max_frames: int = 240, step_sec: float = 0.5) -> int:
    """Extract aligned dfl_whole_face crops + xseg_3 masks from a local video into generic_dst."""
    from .angle_engine import AngleForgeEngine, lm68_to_lm5, warp_by_lm5

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(fps * max(0.1, step_sec))))

    out_dir.mkdir(parents=True, exist_ok=True)
    masks_dir = out_dir / "masks"
    meta_dir = out_dir / "_meta"
    masks_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    eng = AngleForgeEngine(use_cuda=True)
    saved = 0
    last_small: Optional[np.ndarray] = None
    prefix = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in video_path.stem)[:20] or "vid"
    for fidx in range(0, total, step):
        if saved >= max_frames:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        det = eng.detect_primary_face(frame, score_thresh=0.45)
        if det is None:
            continue
        bbox, _ = det
        if min(bbox[2] - bbox[0], bbox[3] - bbox[1]) < 80:
            continue
        lm68 = eng.detect_lm68(frame, bbox)
        lm5 = lm68_to_lm5(lm68)
        aligned, _ = warp_by_lm5(frame, lm5, "dfl_whole_face", (256, 256))
        gray_small = cv2.resize(cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY), (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
        if last_small is not None and float(np.mean(np.abs(gray_small - last_small))) < 4.5:
            continue
        last_small = gray_small
        mask = eng.get_xseg_mask(aligned)
        stem = f"{prefix}_{fidx:06d}"
        cv2.imwrite(str(out_dir / f"{stem}.jpg"), aligned, [cv2.IMWRITE_JPEG_QUALITY, 94])
        cv2.imwrite(str(masks_dir / f"{stem}.png"), mask)
        saved += 1
    cap.release()
    del eng
    gc.collect()
    total_bank = sum(1 for p in out_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    (meta_dir / "pack_meta.json").write_text(
        json.dumps({"last_source_video": video_path.name, "added": saved, "total_bank_faces": total_bank}, indent=2),
        encoding="utf-8",
    )
    print(f"Extracted {saved} new aligned generic_dst faces from {video_path.name} -> {out_dir} (total bank: {total_bank} faces)")
    return saved


# ==================== MODEL FACTORY, EXPORT & PREVIEW HELPERS ====================
def _build_model_from_ckpt(ckpt: dict) -> nn.Module:
    arch_type = str(ckpt.get("arch_type", "universal_amp"))
    if arch_type == "dfl_amp":
        from .dfl_pretrained import DFLAmpNet

        cfg = ckpt["arch_cfg"]
        return DFLAmpNet(**cfg)
    if arch_type == "dfl_liae_udt":
        from .dfl_pretrained import DFLLiaeUDTNet

        cfg = ckpt["arch_cfg"]
        return DFLLiaeUDTNet(**cfg)
    res = int(ckpt["resolution"])
    e_ch = int(ckpt.get("e_ch", 64))
    ae_ch = int(ckpt.get("ae_ch", 192))
    d_ch = int(ckpt.get("d_ch", 48))
    return UniversalAMPNet(resolution=res, e_ch=e_ch, ae_ch=ae_ch, d_ch=d_ch)


def export_checkpoint_to_dfm(
    ckpt_path: Path,
    out_dfm_path: Path,
    preview_src_img: Optional[Path] = None,
) -> dict:
    """Export a saved PyTorch checkpoint (scratch or pretrained DFL AMP/LIAE-UDT) to a FaceFusion-ready ONNX .dfm."""
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    res = int(ckpt["resolution"])
    arch_type = str(ckpt.get("arch_type", "universal_amp"))

    net = _build_model_from_ckpt(ckpt).eval()
    net.load_state_dict(ckpt["model_state"])
    wrapper = DFMExportWrapper(net).eval()

    out_dfm_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dfm = out_dfm_path.with_suffix(".dfm.tmp")
    dummy_face = torch.rand(1, res, res, 3, dtype=torch.float32)
    dummy_morph = torch.tensor([1.0], dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        (dummy_face, dummy_morph),
        str(tmp_dfm),
        input_names=["in_face:0", "morph_value:0"],
        output_names=["out_face_mask", "out_celeb_face", "out_celeb_face_mask"],
        opset_version=17,
        dynamo=False,
    )
    os.replace(str(tmp_dfm), str(out_dfm_path))

    # Save preview thumbnail & metadata next to .dfm
    if preview_src_img and preview_src_img.is_file():
        thumb = cv2.imread(str(preview_src_img))
        if thumb is not None:
            cv2.imwrite(str(out_dfm_path.with_suffix(".jpg")), cv2.resize(thumb, (256, 256), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 92])

    meta = {
        "name": out_dfm_path.stem,
        "resolution": res,
        "iterations": int(ckpt.get("iteration", 0)),
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "size_mb": round(out_dfm_path.stat().st_size / (1024 * 1024), 2),
        "template": "dfl_whole_face",
        "arch": arch_type,
        "pretrained_base": ckpt.get("pretrained_base", ""),
    }
    out_dfm_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[EXPORT] Ready .dfm character -> {out_dfm_path} ({meta['size_mb']} MB, {res}px, {arch_type}, {meta['iterations']} iters)")
    return meta


@torch.no_grad()
def save_training_preview(
    net: UniversalAMPNet,
    src_samples: List[Tuple[np.ndarray, np.ndarray]],
    dst_samples: List[Tuple[np.ndarray, np.ndarray]],
    out_path: Path,
    device: torch.device,
    iteration: int,
    loss_val: float,
) -> None:
    net.eval()
    rows = []
    n_rows = min(4, len(src_samples))
    res = net.resolution
    morph = torch.tensor([1.0], dtype=torch.float32, device=device)

    for i in range(n_rows):
        s_img, _ = src_samples[i % len(src_samples)]
        d_img, _ = dst_samples[i % len(dst_samples)]
        s_t = torch.from_numpy(s_img.transpose(2, 0, 1)).float().unsqueeze(0).to(device) / 255.0
        d_t = torch.from_numpy(d_img.transpose(2, 0, 1)).float().unsqueeze(0).to(device) / 255.0

        rec_s, _ = net.forward_src(s_t)
        _, swap_d, swap_m = net.forward_swap(d_t, morph)

        def _to_u8(t: torch.Tensor) -> np.ndarray:
            arr = (t[0].detach().cpu().clamp(0, 1).numpy().transpose(1, 2, 0) * 255.0).astype(np.uint8)
            if arr.shape[2] == 1:
                arr = np.repeat(arr, 3, axis=2)
            return arr

        row = np.concatenate([s_img, _to_u8(rec_s), d_img, _to_u8(swap_d), _to_u8(swap_m)], axis=1)
        rows.append(row)

    grid = np.concatenate(rows, axis=0)
    # Add crisp top header bar with iteration & loss
    header = np.full((30, grid.shape[1], 3), (14, 16, 21), dtype=np.uint8)
    label = f"Iter {iteration:,} | Loss {loss_val:.4f} | [Src] [Src Recon] [Target] [Swapped .dfm] [Mask]"
    cv2.putText(header, label, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 246, 0), 1, cv2.LINE_AA)
    out = np.concatenate([header, grid], axis=0)
    tmp = out_path.with_suffix(".tmp.jpg")
    cv2.imwrite(str(tmp), out, [cv2.IMWRITE_JPEG_QUALITY, 90])
    os.replace(str(tmp), str(out_path))
    net.train()


# ==================== MAIN TRAINING LOOP ====================
def train_character_dfm(
    name: str,
    source_dir: Optional[Path],
    checkpoint_dir: Path,
    out_dfm_path: Path,
    generic_dst_dir: Optional[Path] = None,
    resolution: int = 224,
    target_iters: int = 20000,
    batch_size: int = 8,
    lr: Optional[float] = None,
    save_every: int = 500,
    preview_every: int = 250,
    resume: bool = True,
    source_videos: Optional[List[Path]] = None,
    video_step_sec: float = 0.35,
    video_max_faces: int = 240,
    pretrained_dir: Optional[Path] = None,
    two_stage: bool = True,
    polish_ratio: float = 0.25,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.backends.cudnn.benchmark = True

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_dir / "checkpoint.pt"
    preview_path = checkpoint_dir / "preview.jpg"

    # Determine target resolution & architecture BEFORE preparing datasets so crops match exact model size
    resuming_ckpt: Optional[dict] = None
    pretrained_info: Optional[dict] = None
    arch_type = "universal_amp"
    arch_cfg: dict = {}
    pretrained_base_name = ""

    if pretrained_dir and pretrained_dir.is_dir():
        from .dfl_pretrained import inspect_pretrained_dir

        pretrained_info = inspect_pretrained_dir(pretrained_dir)
        if pretrained_info is None:
            raise RuntimeError(f"Unsupported or incomplete pretrained model folder: {pretrained_dir}")
        resolution = int(pretrained_info["resolution"])
        arch_type = str(pretrained_info["arch_type"])
        pretrained_base_name = pretrained_dir.name

    if resume and ckpt_path.is_file():
        loaded_ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        ckpt_arch = str(loaded_ckpt.get("arch_type", "universal_amp"))
        ckpt_res = int(loaded_ckpt.get("resolution", 0))
        ckpt_pre = str(loaded_ckpt.get("pretrained_base", ""))
        # Resume if architecture & resolution match (or no conflicting pretrained base requested)
        if ckpt_res == resolution and (not pretrained_base_name or ckpt_pre == pretrained_base_name) and (not pretrained_info or ckpt_arch == arch_type):
            resuming_ckpt = loaded_ckpt
            arch_type = ckpt_arch
            arch_cfg = dict(loaded_ckpt.get("arch_cfg", {}))
            pretrained_base_name = ckpt_pre
            resolution = ckpt_res
        else:
            print(f"[INFO] Existing checkpoint ({ckpt_arch} {ckpt_res}px) differs from requested ({arch_type} {resolution}px); starting fresh.")

    src_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    photo_count = 0
    video_face_count = 0

    if source_dir and source_dir.is_dir():
        photo_pairs = prepare_aligned_faceset(source_dir, checkpoint_dir / "_src_cache", resolution)
        src_pairs.extend(photo_pairs)
        photo_count = len(photo_pairs)

    valid_videos = [Path(v) for v in (source_videos or []) if Path(v).is_file()]
    if valid_videos:
        from .angle_engine import AngleForgeEngine, lm68_to_lm5
        from .video_extractor import extract_character_faces_from_videos

        eng = AngleForgeEngine(use_cuda=(device.type == "cuda"))
        ref_emb: Optional[np.ndarray] = None
        if src_pairs:
            embs = []
            for im, _ in src_pairs[: min(10, len(src_pairs))]:
                det = eng.detect_primary_face(im, score_thresh=0.30)
                if det is None:
                    continue
                lm68 = eng.detect_lm68(im, det[0])
                embs.append(eng.get_embedding(im, lm68_to_lm5(lm68)))
            if embs:
                ref_emb = np.mean(embs, axis=0)
                ref_emb = ref_emb / (np.linalg.norm(ref_emb) + 1e-8)

        vid_items = extract_character_faces_from_videos(
            eng,
            valid_videos,
            align_size=resolution,
            step_sec=video_step_sec,
            max_faces=video_max_faces,
            ref_embedding=ref_emb,
        )
        del eng

        vid_cache_imgs = checkpoint_dir / "_src_vid_cache" / "imgs"
        vid_cache_masks = checkpoint_dir / "_src_vid_cache" / "masks"
        vid_cache_imgs.mkdir(parents=True, exist_ok=True)
        vid_cache_masks.mkdir(parents=True, exist_ok=True)
        for idx, vf in enumerate(vid_items, 1):
            im = cv2.resize(vf["aligned"], (resolution, resolution), interpolation=cv2.INTER_AREA)
            mk = cv2.resize(vf["mask"], (resolution, resolution), interpolation=cv2.INTER_LINEAR)
            cv2.imwrite(str(vid_cache_imgs / f"v_{idx:04d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 94])
            cv2.imwrite(str(vid_cache_masks / f"v_{idx:04d}.png"), mk)
            src_pairs.append((im, mk))
        video_face_count = len(vid_items)

    if not src_pairs:
        raise RuntimeError("No usable faces found in source photos/pack or training video(s).")

    # Load optional generic_dst faceset (if user provided diverse target faces)
    dst_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    if generic_dst_dir and generic_dst_dir.is_dir():
        dst_pairs = prepare_aligned_faceset(generic_dst_dir, checkpoint_dir / "_dst_cache", resolution)

    # Free temporary ONNX extraction VRAM before initializing PyTorch trainer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Build or load PyTorch model
    start_iter = 0
    if resuming_ckpt is not None:
        net = _build_model_from_ckpt(resuming_ckpt).to(device)
        net.load_state_dict(resuming_ckpt["model_state"])
        start_iter = int(resuming_ckpt.get("iteration", 0))
        arch_type = str(resuming_ckpt.get("arch_type", "universal_amp"))
        arch_cfg = dict(resuming_ckpt.get("arch_cfg", getattr(net, "arch_cfg", {})))
    elif pretrained_dir and pretrained_info is not None:
        from .dfl_pretrained import load_pretrained_dfl_model

        net, pinfo = load_pretrained_dfl_model(pretrained_dir)
        net = net.to(device)
        arch_type = getattr(net, "arch_type", pinfo["arch_type"])
        arch_cfg = dict(getattr(net, "arch_cfg", {}))
    else:
        net = UniversalAMPNet(resolution=resolution).to(device)
        arch_type = "universal_amp"
        arch_cfg = {"resolution": resolution, "e_ch": 64, "ae_ch": 192, "d_ch": 48}

    # Official DFL AMP freezes inter_src & inter_dst projections (matches DFL Model_AMP & saves ~1.5 GB VRAM!)
    if arch_type == "dfl_amp":
        for p in net.inter_src.parameters():
            p.requires_grad = False
        for p in net.inter_dst.parameters():
            p.requires_grad = False
        # Safe VRAM guard for high-dim AMP 256 (1.8 GB weights) on 16 GB GPUs
        if device.type == "cuda":
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if vram_gb < 20.0 and batch_size > 6:
                print(f"[VRAM GUARD] High-dims AMP ({resolution}px) on {vram_gb:.1f} GB GPU: capping batch_size {batch_size} -> 6.")
                batch_size = 6

    base_lr = float(lr) if lr is not None else (5e-5 if arch_type in ("dfl_amp", "dfl_liae_udt") else 1.5e-4)
    trainable_params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=base_lr, betas=(0.5, 0.999), weight_decay=1e-4)

    if resuming_ckpt is not None:
        if "optimizer_state" in resuming_ckpt:
            try:
                optimizer.load_state_dict(resuming_ckpt["optimizer_state"])
            except Exception as e:
                print(f"[INFO] Could not restore optimizer state ({e}); continuing with fresh AdamW state.")
        print(f"[RESUME] Loaded checkpoint at iteration {start_iter:,} ({arch_type})")
        del resuming_ckpt
        gc.collect()

    has_real_dst = len(dst_pairs) >= 8
    src_desc_parts = []
    if photo_count > 0:
        src_desc_parts.append(f"{photo_count} from {source_dir.name if source_dir else 'photos'}")
    if video_face_count > 0:
        src_desc_parts.append(f"{video_face_count} from {len(valid_videos)} video(s)")
    polish_start = int(target_iters * (1.0 - max(0.05, min(0.5, polish_ratio)))) if (two_stage and target_iters >= 200) else target_iters + 1
    print("=" * 68)
    print(f"Option C1 · Native PyTorch .dfm Character Template Trainer")
    print(f"Character    : {name}")
    print(f"Architecture : {arch_type}" + (f" (pretrained: {pretrained_base_name})" if pretrained_base_name else " (from scratch)"))
    print(f"Device       : {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'} (bf16={'ON' if use_bf16 else 'OFF'})")
    print(f"Resolution   : {resolution}x{resolution} (dfl_whole_face)")
    print(f"Source faces : {len(src_pairs)} aligned faces ({' + '.join(src_desc_parts)})")
    print(f"Target dst   : {len(dst_pairs)} real generic faces" if has_real_dst else "Auto Domain-Randomized Universal Mode (add diverse videos/photos to generic_dst for even stronger generalization)")
    print(f"Schedule     : {target_iters:,} iters | batch={batch_size} | lr={base_lr:.1e} | 2-Stage Polish={'ON (starts @ ' + str(polish_start) + ')' if polish_start <= target_iters else 'OFF'}")
    print(f"Checkpoint   : {ckpt_path}")
    print("=" * 68)

    prio_map = build_feature_priority_map(resolution, device)

    # Save clean reference thumbnail from sharpest source face
    thumb_path = checkpoint_dir / "thumb.jpg"
    cv2.imwrite(str(thumb_path), src_pairs[0][0], [cv2.IMWRITE_JPEG_QUALITY, 92])

    stop_requested = [False]

    def _handle_stop(_sig, _frame):
        stop_requested[0] = True
        print("\n[PAUSE] Stop signal received — saving checkpoint cleanly before exiting...")

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    # Fixed preview samples
    prev_src = src_pairs[: min(4, len(src_pairs))]
    prev_dst = dst_pairs[: min(4, len(dst_pairs))] if has_real_dst else [
        _domain_randomize_as_dst(src_pairs[i % len(src_pairs)][0], src_pairs[i % len(src_pairs)][1], resolution, use_warp=False)[1:]
        for i in range(4)
    ]

    def _sample_batch(pairs: List[Tuple[np.ndarray, np.ndarray]], is_fallback_dst: bool = False, use_warp: bool = True):
        inps, tgts, masks = [], [], []
        for _ in range(batch_size):
            im, mk = random.choice(pairs)
            if is_fallback_dst:
                w_im, t_im, t_mk = _domain_randomize_as_dst(im, mk, resolution, use_warp=use_warp)
            else:
                w_im, t_im, t_mk = _random_elastic_warp(im, mk, resolution, use_warp=use_warp)
            inps.append(w_im.transpose(2, 0, 1))
            tgts.append(t_im.transpose(2, 0, 1))
            masks.append(t_mk[None, :, :])
        x_in = torch.from_numpy(np.stack(inps)).float().to(device, non_blocking=True) / 255.0
        x_tg = torch.from_numpy(np.stack(tgts)).float().to(device, non_blocking=True) / 255.0
        m_tg = torch.from_numpy(np.stack(masks)).float().to(device, non_blocking=True) / 255.0
        return x_in, x_tg, m_tg

    def _save_ckpt(it: int, cur_loss: float) -> None:
        tmp_ckpt = ckpt_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "name": name,
                "arch_type": arch_type,
                "arch_cfg": arch_cfg,
                "pretrained_base": pretrained_base_name,
                "resolution": resolution,
                "e_ch": 64,
                "ae_ch": 192,
                "d_ch": 48,
                "iteration": it,
                "loss": float(cur_loss),
                "model_state": net.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "updated_at": datetime.now().isoformat(timespec="seconds"),
            },
            str(tmp_ckpt),
        )
        os.replace(str(tmp_ckpt), str(ckpt_path))
        (checkpoint_dir / "meta.json").write_text(
            json.dumps(
                {
                    "name": name,
                    "arch_type": arch_type,
                    "pretrained_base": pretrained_base_name,
                    "resolution": resolution,
                    "iteration": it,
                    "target_iters": target_iters,
                    "loss": round(float(cur_loss), 5),
                    "updated_at": datetime.now().isoformat(timespec="seconds"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    net.train()
    t0 = time.time()
    last_log_t = t0
    ema_loss = 0.0
    in_polish = False

    if start_iter >= target_iters:
        print(f"Checkpoint already at {start_iter:,} >= target {target_iters:,}; exporting .dfm directly...")
    else:
        for it in range(start_iter + 1, target_iters + 1):
            use_warp = it <= polish_start
            if not use_warp and not in_polish:
                in_polish = True
                for pg in optimizer.param_groups:
                    pg["lr"] = base_lr * 0.5
                print(
                    f"\n[STAGE 2 · POLISH @ Iter {it:,}] Elastic warp OFF | LR lowered to {base_lr * 0.5:.1e} for crisp eyes, teeth & skin detail!",
                    flush=True,
                )

            s_in, s_tg, s_mk = _sample_batch(src_pairs, is_fallback_dst=False, use_warp=use_warp)
            d_in, d_tg, d_mk = _sample_batch(dst_pairs if has_real_dst else src_pairs, is_fallback_dst=not has_real_dst, use_warp=use_warp)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                pred_s_rgb, pred_s_mk = net.forward_src(s_in)
                pred_d_rgb, pred_d_mk = net.forward_dst(d_in)
                if arch_type == "universal_amp":
                    morph_one = torch.ones((batch_size,), dtype=torch.float32, device=device)
                    _, swap_s_rgb, swap_s_mk = net.forward_swap(s_in, morph_one)
                else:
                    swap_s_rgb = None
                    swap_s_mk = None

            # Compute DSSIM + Sobel + BCE mask losses in full FP32 for numerical stability
            loss_src = face_recon_loss(pred_s_rgb.float(), pred_s_mk.float(), s_tg, s_mk, prio_map)
            loss_dst = face_recon_loss(pred_d_rgb.float(), pred_d_mk.float(), d_tg, d_mk, prio_map)
            if swap_s_rgb is not None and swap_s_mk is not None:
                loss_swap = face_recon_loss(swap_s_rgb.float(), swap_s_mk.float(), s_tg, s_mk, prio_map)
                loss = loss_src + 0.65 * loss_dst + 0.55 * loss_swap
            else:
                loss = loss_src + 0.65 * loss_dst

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 2.0)
            optimizer.step()

            lv = float(loss.item())
            ema_loss = lv if ema_loss == 0.0 else (0.95 * ema_loss + 0.05 * lv)

            now = time.time()
            if it == start_iter + 1 or it % 50 == 0 or (now - last_log_t) >= 4.0 or it == target_iters:
                ips = (it - start_iter) / max(now - t0, 1e-3)
                eta_min = ((target_iters - it) / max(ips, 1e-3)) / 60.0
                stage_tag = "POLISH" if in_polish else "WARP"
                print(
                    f"[Iter {it:6d}/{target_iters} · {stage_tag}] loss={ema_loss:.4f} (src={loss_src.item():.3f}, dst={loss_dst.item():.3f}) "
                    f"| {ips:.1f} it/s | ETA {eta_min:.1f} min",
                    flush=True,
                )
                last_log_t = now

            if it % preview_every == 0 or it == start_iter + 1 or it == target_iters:
                save_training_preview(net, prev_src, prev_dst, preview_path, device, it, ema_loss)

            if it % save_every == 0 or it == target_iters or stop_requested[0]:
                _save_ckpt(it, ema_loss)
                if stop_requested[0]:
                    print(f"[PAUSED] Saved resumable checkpoint at iteration {it:,}.")
                    break

    # Free GPU training state before CPU ONNX export
    del optimizer
    net.cpu()
    del net
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Always export usable .dfm at end of run (even after clean pause if at least 1 checkpoint saved!)
    meta = export_checkpoint_to_dfm(ckpt_path, out_dfm_path, preview_src_img=thumb_path)
    return meta
