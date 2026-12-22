"""
Native PyTorch implementation & exact weight loader for DeepFaceLab pretrained models:
  - DFL AMP (e.g. AMP_256_WF — reusable universal character .dfm with morph slider)
  - DFL SAEHD LIAE-UDT / LIAE-UD (e.g. SAEHD_256_WF_LIAE_UDT — high-detail 1-to-1)

Matches DeepFaceLab's exact TensorFlow graph:
  - TF SAME asymmetric padding for stride=2, kernel=5 convolutions
  - TF NCHW DepthToSpace (DCR channel layout)
  - Exact TF Conv2D (kH,kW,in,out) -> PyTorch (out,in,kH,kW) and Dense (in,out) -> (out,in)
  - Standard forward_src / forward_dst / forward_swap interface compatible with DFMExportWrapper
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==================== DFL EXACT BUILDING BLOCKS ====================
def dfl_pixel_norm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(torch.mean(x * x, dim=1, keepdim=True) + 1e-6)


def dfl_depth_to_space_dcr(x: torch.Tensor, block: int = 2) -> torch.Tensor:
    """Exact TensorFlow NCHW depth_to_space (DCR layout) — exports cleanly to ONNX opset 17."""
    b, c, h, w = x.shape
    c_out = c // (block * block)
    x = x.view(b, block, block, c_out, h, w)
    x = x.permute(0, 3, 4, 1, 5, 2).contiguous()
    return x.view(b, c_out, h * block, w * block)


class DFLDownscale(nn.Module):
    """DFL Downscale: Conv2d(k=5, s=2, TF SAME padding) + LeakyReLU(0.1)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=5, stride=2, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TF SAME for k=5, s=2 on even spatial dims: pad (left=1, right=2, top=1, bottom=2)
        x = F.pad(x, (1, 2, 1, 2))
        return F.leaky_relu(self.conv1(x), 0.1)


class DFLResidualBlock(nn.Module):
    """DFL ResidualBlock: conv1(3x3) -> lrelu(0.2) -> conv2(3x3) -> + x -> lrelu(0.2)."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.leaky_relu(self.conv1(x), 0.2)
        h = self.conv2(h)
        return F.leaky_relu(x + h, 0.2)


class DFLUpscale(nn.Module):
    """DFL Upscale: Conv2d(in, out*4, k=3) -> LeakyReLU(0.1) -> DCR DepthToSpace(2)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch * 4, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return dfl_depth_to_space_dcr(F.leaky_relu(self.conv1(x), 0.1), 2)


class DFLDecoderUDT(nn.Module):
    """Shared DFL -udt decoder used by both SAEHD LIAE-UDT and AMP."""

    def __init__(self, in_ch: int, d_dims: int, d_mask_dims: int, use_t: bool = True, use_d: bool = True) -> None:
        super().__init__()
        self.use_t = use_t
        self.use_d = use_d

        if use_t:
            self.upscale0 = DFLUpscale(in_ch, d_dims * 8)
            self.res0 = DFLResidualBlock(d_dims * 8)
            self.upscale1 = DFLUpscale(d_dims * 8, d_dims * 8)
            self.res1 = DFLResidualBlock(d_dims * 8)
            self.upscale2 = DFLUpscale(d_dims * 8, d_dims * 4)
            self.res2 = DFLResidualBlock(d_dims * 4)
            self.upscale3 = DFLUpscale(d_dims * 4, d_dims * 2)
            self.res3 = DFLResidualBlock(d_dims * 2)
            final_ch = d_dims * 2
        else:
            self.upscale0 = DFLUpscale(in_ch, d_dims * 8)
            self.res0 = DFLResidualBlock(d_dims * 8)
            self.upscale1 = DFLUpscale(d_dims * 8, d_dims * 4)
            self.res1 = DFLResidualBlock(d_dims * 4)
            self.upscale2 = DFLUpscale(d_dims * 4, d_dims * 2)
            self.res2 = DFLResidualBlock(d_dims * 2)
            final_ch = d_dims * 2

        if use_d:
            self.out_conv = nn.Conv2d(final_ch, 3, kernel_size=1, stride=1, padding=0)
            self.out_conv1 = nn.Conv2d(final_ch, 3, kernel_size=3, stride=1, padding=1)
            self.out_conv2 = nn.Conv2d(final_ch, 3, kernel_size=3, stride=1, padding=1)
            self.out_conv3 = nn.Conv2d(final_ch, 3, kernel_size=3, stride=1, padding=1)
        else:
            self.out_conv = nn.Conv2d(final_ch, 3, kernel_size=1, stride=1, padding=0)

        # Mask branch
        if use_t:
            self.upscalem0 = DFLUpscale(in_ch, d_mask_dims * 8)
            self.upscalem1 = DFLUpscale(d_mask_dims * 8, d_mask_dims * 8)
            self.upscalem2 = DFLUpscale(d_mask_dims * 8, d_mask_dims * 4)
            self.upscalem3 = DFLUpscale(d_mask_dims * 4, d_mask_dims * 2)
            if use_d:
                self.upscalem4 = DFLUpscale(d_mask_dims * 2, d_mask_dims)
                self.out_convm = nn.Conv2d(d_mask_dims, 1, kernel_size=1, stride=1, padding=0)
            else:
                self.out_convm = nn.Conv2d(d_mask_dims * 2, 1, kernel_size=1, stride=1, padding=0)
        else:
            self.upscalem0 = DFLUpscale(in_ch, d_mask_dims * 8)
            self.upscalem1 = DFLUpscale(d_mask_dims * 8, d_mask_dims * 4)
            self.upscalem2 = DFLUpscale(d_mask_dims * 4, d_mask_dims * 2)
            if use_d:
                self.upscalem3 = DFLUpscale(d_mask_dims * 2, d_mask_dims)
                self.out_convm = nn.Conv2d(d_mask_dims, 1, kernel_size=1, stride=1, padding=0)
            else:
                self.out_convm = nn.Conv2d(d_mask_dims * 2, 1, kernel_size=1, stride=1, padding=0)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.res0(self.upscale0(z))
        x = self.res1(self.upscale1(x))
        x = self.res2(self.upscale2(x))
        if self.use_t:
            x = self.res3(self.upscale3(x))

        if self.use_d:
            x0 = self.out_conv(x)
            x1 = self.out_conv1(x)
            x2 = self.out_conv2(x)
            x3 = self.out_conv3(x)
            rgb = torch.sigmoid(dfl_depth_to_space_dcr(torch.cat([x0, x1, x2, x3], dim=1), 2))
        else:
            rgb = torch.sigmoid(self.out_conv(x))

        m = self.upscalem0(z)
        m = self.upscalem1(m)
        m = self.upscalem2(m)
        if self.use_t:
            m = self.upscalem3(m)
            if self.use_d:
                m = self.upscalem4(m)
        elif self.use_d:
            m = self.upscalem3(m)
        mask = torch.sigmoid(self.out_convm(m))
        return rgb, mask


# ==================== DFL AMP MODEL (UNIVERSAL MORPHING .DFM) ====================
class DFLAmpEncoder(nn.Module):
    def __init__(self, resolution: int, e_dims: int, ae_dims: int) -> None:
        super().__init__()
        self.lowest_res = resolution // 32
        self.down1 = DFLDownscale(3, e_dims)
        self.res1 = DFLResidualBlock(e_dims)
        self.down2 = DFLDownscale(e_dims, e_dims * 2)
        self.down3 = DFLDownscale(e_dims * 2, e_dims * 4)
        self.down4 = DFLDownscale(e_dims * 4, e_dims * 8)
        self.down5 = DFLDownscale(e_dims * 8, e_dims * 8)
        self.res5 = DFLResidualBlock(e_dims * 8)
        flat_dim = (e_dims * 8) * self.lowest_res * self.lowest_res
        self.dense1 = nn.Linear(flat_dim, ae_dims)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.res1(self.down1(x))
        x = self.down2(x)
        x = self.down3(x)
        x = self.down4(x)
        x = self.res5(self.down5(x))
        x = x.reshape(x.shape[0], -1)
        x = x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + 1e-6)
        x = self.dense1(x)
        return x


class DFLAmpInter(nn.Module):
    def __init__(self, ae_dims: int, inter_dims: int, lowest_res: int) -> None:
        super().__init__()
        self.inter_dims = inter_dims
        self.lowest_res = lowest_res
        self.dense2 = nn.Linear(ae_dims, inter_dims * lowest_res * lowest_res)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dense2(x)
        return x.view(x.shape[0], self.inter_dims, self.lowest_res, self.lowest_res)


class DFLAmpNet(nn.Module):
    """Exact PyTorch replica of DeepFaceLab AMP architecture."""

    def __init__(
        self,
        resolution: int = 256,
        ae_dims: int = 512,
        inter_dims: int = 2048,
        e_dims: int = 128,
        d_dims: int = 128,
        d_mask_dims: int = 72,
    ) -> None:
        super().__init__()
        self.resolution = resolution
        self.arch_type = "dfl_amp"
        self.arch_cfg = {
            "resolution": resolution,
            "ae_dims": ae_dims,
            "inter_dims": inter_dims,
            "e_dims": e_dims,
            "d_dims": d_dims,
            "d_mask_dims": d_mask_dims,
        }
        lowest_res = resolution // 32
        self.encoder = DFLAmpEncoder(resolution, e_dims, ae_dims)
        self.inter_src = DFLAmpInter(ae_dims, inter_dims, lowest_res)
        self.inter_dst = DFLAmpInter(ae_dims, inter_dims, lowest_res)
        self.decoder = DFLDecoderUDT(inter_dims, d_dims, d_mask_dims, use_t=True, use_d=True)

    def forward_src(self, x: torch.Tensor, morph_factor: float = 0.5) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        c_src = self.inter_src(z)
        if self.training and morph_factor < 1.0:
            c_dst = self.inter_dst(z)
            b, ch = c_src.shape[0], c_src.shape[1]
            k = max(1, min(ch, int(round(ch * morph_factor))))
            # Official DFL AMP binomial channel mask per sample
            mask = torch.zeros((b, ch), dtype=c_src.dtype, device=c_src.device)
            for i in range(b):
                idx = torch.randperm(ch, device=c_src.device)[:k]
                mask[i, idx] = 1.0
            mask = mask.view(b, ch, 1, 1)
            return self.decoder(c_src * mask + c_dst * (1.0 - mask))
        return self.decoder(c_src)

    def forward_dst(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        return self.decoder(self.inter_dst(z))

    def forward_swap(self, x: torch.Tensor, morph: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        c_src = self.inter_src(z)
        c_dst = self.inter_dst(z)
        ch = int(self.inter_src.inter_dims)
        # Differentiable & ONNX-clean channel slice mask matching DFL AMP morph_value slice:
        # channels [0 .. morph*ch) from inter_src, [morph*ch .. ch) from inter_dst
        ch_pos = torch.arange(ch, device=x.device, dtype=torch.float32).view(1, ch, 1, 1)
        cutoff = morph.view(-1, 1, 1, 1) * float(ch)
        sel = (ch_pos < cutoff).to(c_src.dtype)
        c_mix = c_src * sel + c_dst * (1.0 - sel)
        celeb_face, celeb_mask = self.decoder(c_mix)
        _, target_mask = self.decoder(c_dst)
        return target_mask, celeb_face, celeb_mask


# ==================== DFL SAEHD LIAE-UDT MODEL ====================
class DFLLiaeEncoder(nn.Module):
    def __init__(self, resolution: int, e_dims: int, use_u: bool = True, use_t: bool = True) -> None:
        super().__init__()
        self.use_u = use_u
        self.use_t = use_t
        self.down1 = DFLDownscale(3, e_dims)
        if use_t:
            self.res1 = DFLResidualBlock(e_dims)
        self.down2 = DFLDownscale(e_dims, e_dims * 2)
        self.down3 = DFLDownscale(e_dims * 2, e_dims * 4)
        self.down4 = DFLDownscale(e_dims * 4, e_dims * 8)
        if use_t:
            self.down5 = DFLDownscale(e_dims * 8, e_dims * 8)
            self.res5 = DFLResidualBlock(e_dims * 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.down1(x)
        if self.use_t:
            x = self.res1(x)
        x = self.down2(x)
        x = self.down3(x)
        x = self.down4(x)
        if self.use_t:
            x = self.res5(self.down5(x))
        x = x.reshape(x.shape[0], -1)
        if self.use_u:
            x = x * torch.rsqrt(torch.mean(x * x, dim=1, keepdim=True) + 1e-6)
        return x


class DFLLiaeInter(nn.Module):
    def __init__(self, in_dim: int, ae_dims: int, out_ch: int, lowest_res: int) -> None:
        super().__init__()
        self.out_ch = out_ch
        self.lowest_res = lowest_res
        self.dense1 = nn.Linear(in_dim, ae_dims)
        self.dense2 = nn.Linear(ae_dims, out_ch * lowest_res * lowest_res)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dense1(x)
        x = self.dense2(x)
        return x.view(x.shape[0], self.out_ch, self.lowest_res, self.lowest_res)


class DFLLiaeUDTNet(nn.Module):
    """Exact PyTorch replica of DeepFaceLab SAEHD LIAE-UDT architecture."""

    def __init__(
        self,
        resolution: int = 256,
        ae_dims: int = 256,
        e_dims: int = 64,
        d_dims: int = 64,
        d_mask_dims: int = 22,
        inter_out_ch: int = 512,
    ) -> None:
        super().__init__()
        self.resolution = resolution
        self.arch_type = "dfl_liae_udt"
        self.arch_cfg = {
            "resolution": resolution,
            "ae_dims": ae_dims,
            "e_dims": e_dims,
            "d_dims": d_dims,
            "d_mask_dims": d_mask_dims,
            "inter_out_ch": inter_out_ch,
        }
        lowest_res = resolution // 32
        flat_dim = (e_dims * 8) * lowest_res * lowest_res
        self.encoder = DFLLiaeEncoder(resolution, e_dims, use_u=True, use_t=True)
        self.inter_AB = DFLLiaeInter(flat_dim, ae_dims, inter_out_ch, lowest_res)
        self.inter_B = DFLLiaeInter(flat_dim, ae_dims, inter_out_ch, lowest_res)
        self.decoder = DFLDecoderUDT(inter_out_ch * 2, d_dims, d_mask_dims, use_t=True, use_d=True)

    def forward_src(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        ab = self.inter_AB(z)
        return self.decoder(torch.cat([ab, ab], dim=1))

    def forward_dst(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        ab = self.inter_AB(z)
        b = self.inter_B(z)
        return self.decoder(torch.cat([b, ab], dim=1))

    def forward_swap(self, x: torch.Tensor, morph: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        ab = self.inter_AB(z)
        b = self.inter_B(z)
        m = morph.view(-1, 1, 1, 1)
        # At morph=1.0 -> standard LIAE swap [ab, ab]; morph<1 blends smoothly with target [b, ab]
        first = b * (1.0 - m) + ab * m
        celeb_face, celeb_mask = self.decoder(torch.cat([first, ab], dim=1))
        _, target_mask = self.decoder(torch.cat([b, ab], dim=1))
        return target_mask, celeb_face, celeb_mask


# ==================== WEIGHT LOADING FROM DFL .NPY FILES ====================
def _load_dfl_pickle_dict(path: Path) -> Dict[str, np.ndarray]:
    with path.open("rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected dict in {path}, got {type(obj)}")
    return obj


def _assign_dfl_weights(module: nn.Module, raw_dict: Dict[str, np.ndarray], tag: str) -> int:
    """
    Map DeepFaceLab TF key names (e.g. 'upscale0/conv1/weight:0') to PyTorch state_dict keys
    ('upscale0.conv1.weight') with exact TF->PyTorch axis transposition.
    """
    sd = module.state_dict()
    loaded = 0
    missing_in_pt = []

    for tf_key, arr in raw_dict.items():
        pt_key = tf_key.split(":")[0].replace("/", ".")
        if pt_key not in sd:
            missing_in_pt.append(tf_key)
            continue
        target = sd[pt_key]
        t = np.asarray(arr, dtype=np.float32)
        if t.ndim == 4:
            # TF Conv2D (kH, kW, in_ch, out_ch) -> PyTorch (out_ch, in_ch, kH, kW)
            t = np.transpose(t, (3, 2, 0, 1))
        elif t.ndim == 2:
            # TF Dense (in_features, out_features) -> PyTorch (out_features, in_features)
            t = np.transpose(t, (1, 0))
        if tuple(t.shape) != tuple(target.shape):
            raise ValueError(f"[{tag}] Shape mismatch for {pt_key}: DFL {tuple(t.shape)} vs PyTorch {tuple(target.shape)}")
        sd[pt_key] = torch.from_numpy(t.copy())
        loaded += 1

    if missing_in_pt:
        raise ValueError(f"[{tag}] Unmapped DFL tensors: {missing_in_pt[:8]}")
    if loaded != len(sd):
        raise ValueError(f"[{tag}] Loaded {loaded} tensors, expected {len(sd)}")

    module.load_state_dict(sd, strict=True)
    return loaded


def inspect_pretrained_dir(folder: Path) -> Optional[Dict[str, Any]]:
    """Inspect a folder under character_forge_tool/pretrained/ and return clean metadata if valid."""
    if not folder.is_dir() or folder.name.startswith("_"):
        return None
    dat_files = [p for p in sorted(folder.glob("*_data.dat")) if "xseg" not in p.name.lower()]
    if not dat_files:
        return None
    dat_path = dat_files[0]
    try:
        with dat_path.open("rb") as f:
            data = pickle.load(f)
    except Exception:
        return None
    opts = data.get("options", {}) or {}
    stem = dat_path.name[: -len("_data.dat")]
    iters = int(data.get("iter", 0))
    res = int(opts.get("resolution", 256))
    face_type = str(opts.get("face_type", "wf"))

    if "_AMP" in dat_path.name or (folder / f"{stem}_inter_src.npy").is_file():
        enc = folder / f"{stem}_encoder.npy"
        isrc = folder / f"{stem}_inter_src.npy"
        idst = folder / f"{stem}_inter_dst.npy"
        dec = folder / f"{stem}_decoder.npy"
        if not all(p.is_file() for p in (enc, isrc, idst, dec)):
            return None
        weight_mb = sum(p.stat().st_size for p in (enc, isrc, idst, dec)) / (1024 * 1024)
        return {
            "name": folder.name,
            "path": str(folder),
            "arch_type": "dfl_amp",
            "arch_label": "AMP",
            "resolution": res,
            "face_type": face_type,
            "iterations": iters,
            "weight_mb": round(weight_mb, 1),
            "stem": stem,
            "options": {
                "resolution": res,
                "ae_dims": int(opts.get("ae_dims", 512)),
                "inter_dims": int(opts.get("inter_dims", 2048)),
                "e_dims": int(opts.get("e_dims", 128)),
                "d_dims": int(opts.get("d_dims", 128)),
                "d_mask_dims": int(opts.get("d_mask_dims", 72)),
            },
            "files": {"encoder": enc, "inter_src": isrc, "inter_dst": idst, "decoder": dec},
        }

    if "_SAEHD" in dat_path.name or (folder / f"{stem}_inter_AB.npy").is_file():
        archi = str(opts.get("archi", "liae-udt")).lower()
        if "liae" not in archi or "t" not in archi or "d" not in archi:
            return None
        enc = folder / f"{stem}_encoder.npy"
        iab = folder / f"{stem}_inter_AB.npy"
        ib = folder / f"{stem}_inter_B.npy"
        dec = folder / f"{stem}_decoder.npy"
        if not all(p.is_file() for p in (enc, iab, ib, dec)):
            return None
        weight_mb = sum(p.stat().st_size for p in (enc, iab, ib, dec)) / (1024 * 1024)
        return {
            "name": folder.name,
            "path": str(folder),
            "arch_type": "dfl_liae_udt",
            "arch_label": archi.upper(),
            "resolution": res,
            "face_type": face_type,
            "iterations": iters,
            "weight_mb": round(weight_mb, 1),
            "stem": stem,
            "options": {
                "resolution": res,
                "ae_dims": int(opts.get("ae_dims", 256)),
                "e_dims": int(opts.get("e_dims", 64)),
                "d_dims": int(opts.get("d_dims", 64)),
                "d_mask_dims": int(opts.get("d_mask_dims", 22)),
            },
            "files": {"encoder": enc, "inter_AB": iab, "inter_B": ib, "decoder": dec},
        }

    return None


def list_pretrained_models(pretrained_root: Path) -> List[Dict[str, Any]]:
    if not pretrained_root.is_dir():
        return []
    out = []
    for sub in sorted(pretrained_root.iterdir()):
        info = inspect_pretrained_dir(sub)
        if info:
            # Strip non-JSON Path objects for API callers
            clean = {k: v for k, v in info.items() if k != "files"}
            out.append(clean)
    return out


def load_pretrained_dfl_model(pretrained_dir: Path) -> Tuple[nn.Module, Dict[str, Any]]:
    """Build exact PyTorch architecture and load all weights from a DFL pretrained folder."""
    info = inspect_pretrained_dir(pretrained_dir)
    if info is None:
        raise ValueError(f"Not a supported DFL AMP or SAEHD LIAE-UDT pretrained folder: {pretrained_dir}")

    opts = info["options"]
    files = info["files"]

    if info["arch_type"] == "dfl_amp":
        net = DFLAmpNet(
            resolution=opts["resolution"],
            ae_dims=opts["ae_dims"],
            inter_dims=opts["inter_dims"],
            e_dims=opts["e_dims"],
            d_dims=opts["d_dims"],
            d_mask_dims=opts["d_mask_dims"],
        )
        n_enc = _assign_dfl_weights(net.encoder, _load_dfl_pickle_dict(files["encoder"]), "AMP.encoder")
        n_src = _assign_dfl_weights(net.inter_src, _load_dfl_pickle_dict(files["inter_src"]), "AMP.inter_src")
        n_dst = _assign_dfl_weights(net.inter_dst, _load_dfl_pickle_dict(files["inter_dst"]), "AMP.inter_dst")
        n_dec = _assign_dfl_weights(net.decoder, _load_dfl_pickle_dict(files["decoder"]), "AMP.decoder")
        print(
            f"[PRETRAINED] Loaded DFL AMP ({info['name']} | {opts['resolution']}px | {info['iterations']:,} iters | "
            f"{n_enc + n_src + n_dst + n_dec} tensors, {info['weight_mb']} MB)",
            flush=True,
        )
        return net, info

    if info["arch_type"] == "dfl_liae_udt":
        # Infer inter_out_ch directly from dense2 output shape (e.g. 32768 / (8*8) = 512)
        iab_dict = _load_dfl_pickle_dict(files["inter_AB"])
        lowest_res = opts["resolution"] // 32
        inter_out_ch = int(iab_dict["dense2/bias:0"].shape[0]) // (lowest_res * lowest_res)
        net = DFLLiaeUDTNet(
            resolution=opts["resolution"],
            ae_dims=opts["ae_dims"],
            e_dims=opts["e_dims"],
            d_dims=opts["d_dims"],
            d_mask_dims=opts["d_mask_dims"],
            inter_out_ch=inter_out_ch,
        )
        n_enc = _assign_dfl_weights(net.encoder, _load_dfl_pickle_dict(files["encoder"]), "LIAE.encoder")
        n_ab = _assign_dfl_weights(net.inter_AB, iab_dict, "LIAE.inter_AB")
        n_b = _assign_dfl_weights(net.inter_B, _load_dfl_pickle_dict(files["inter_B"]), "LIAE.inter_B")
        n_dec = _assign_dfl_weights(net.decoder, _load_dfl_pickle_dict(files["decoder"]), "LIAE.decoder")
        print(
            f"[PRETRAINED] Loaded DFL SAEHD {info['arch_label']} ({info['name']} | {opts['resolution']}px | {info['iterations']:,} iters | "
            f"{n_enc + n_ab + n_b + n_dec} tensors, {info['weight_mb']} MB)",
            flush=True,
        )
        return net, info

    raise ValueError(f"Unsupported arch_type: {info['arch_type']}")
