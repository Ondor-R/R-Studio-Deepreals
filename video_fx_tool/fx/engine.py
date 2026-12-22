#!/usr/bin/env python3
"""
Core offline GPU ONNX Video & Image FX Engine for Tool 3: video_fx_tool.
  - Face detection: yoloface_8n.onnx
  - 68 facial landmarks: 2dfan4.onnx
  - Occlusion masking: xseg_3.onnx (so hands/objects pass IN FRONT of face accessories)
  - Hair segmentation: bisenet_resnet_34.onnx (CelebAMask-HQ class 17 = hair)
  - General multi-anchor accessory placement: eyes, head, ears, left_ear, right_ear, neck, mouth, forehead
  - Temporal landmark & mask smoothing for zero-flicker video results.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

ort.set_default_logger_severity(3)

HAIR_COLOR_PRESETS: Dict[str, Tuple[int, int, int]] = {
    "black": (20, 20, 24),
    "jet_black": (15, 15, 20),
    "brown": (88, 56, 36),
    "chestnut": (118, 62, 38),
    "auburn": (145, 58, 34),
    "copper": (184, 88, 42),
    "red": (165, 34, 38),
    "burgundy": (118, 24, 48),
    "blonde": (212, 184, 122),
    "platinum": (222, 220, 224),
    "silver": (188, 192, 200),
    "rose_pink": (210, 128, 152),
    "violet": (115, 62, 148),
    "blue": (46, 92, 168),
    "midnight_blue": (28, 46, 92),
    "emerald": (32, 118, 86),
}


def parse_hair_color(spec: str) -> Tuple[int, int, int]:
    """Parse preset name or #RRGGBB hex string into (R, G, B)."""
    s = spec.strip().lower()
    if s in HAIR_COLOR_PRESETS:
        return HAIR_COLOR_PRESETS[s]
    h = s.lstrip("#")
    if len(h) == 6:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    raise ValueError(
        f"Unknown hair color '{spec}'. Use #RRGGBB hex or one of: {', '.join(sorted(HAIR_COLOR_PRESETS))}"
    )


ACCESSORY_TYPES = (
    "eyes",      # Glasses, sunglasses, eyewear
    "head",      # Hat, cap, crown, headband, tiara
    "ears",      # Pair of earrings (both ears, auto-mirrored)
    "left_ear",  # Single earring (viewer's left ear)
    "right_ear", # Single earring (viewer's right ear)
    "neck",      # Necklace, choker, scarf, bowtie
    "mouth",     # Face mask, mustache, lower-face accessory
    "forehead",  # Forehead gem, sticker, headband center
)


def load_rgba_accessory(path: Path) -> np.ndarray:
    """Load transparent PNG/WebP accessory as tightly-cropped BGRA uint8 preserving native aspect ratio."""
    im = Image.open(path).convert("RGBA")
    rgba = np.array(im, dtype=np.uint8)
    bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
    alpha = bgra[:, :, 3]
    ys, xs = np.where(alpha > 8)
    if len(xs) > 0 and len(ys) > 0:
        bgra = bgra[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].copy()
    return bgra


class AdaptiveLandmarkSmoother:
    """Velocity-adaptive EMA smoother for 68 landmarks + short-gap occlusion carry-over."""

    def __init__(self, smooth: float = 0.65, max_gap: int = 8) -> None:
        self.smooth = float(np.clip(smooth, 0.0, 0.95))
        self.max_gap = max_gap
        self.prev_lm: Optional[np.ndarray] = None
        self.prev_bbox: Optional[np.ndarray] = None
        self.missed = 0

    def update(self, bbox: Optional[np.ndarray], lm68: Optional[np.ndarray]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if bbox is None or lm68 is None:
            self.missed += 1
            if self.prev_lm is not None and self.missed <= self.max_gap:
                return self.prev_bbox, self.prev_lm
            self.prev_lm = None
            self.prev_bbox = None
            return None, None

        self.missed = 0
        if self.prev_lm is None or self.smooth <= 0.0:
            self.prev_lm = lm68.copy()
            self.prev_bbox = bbox.copy()
            return self.prev_bbox, self.prev_lm

        # Adapt smoothing: higher smoothing when steady, faster response during rapid head movement
        face_scale = max(float(np.linalg.norm(bbox[2:] - bbox[:2])), 20.0)
        motion = float(np.mean(np.linalg.norm(lm68 - self.prev_lm, axis=1))) / face_scale
        # At tiny jitter (motion < 0.015), keep full smooth; at fast whip (motion > 0.08), reduce lag
        eff_smooth = self.smooth * float(np.exp(-motion * 10.0))
        alpha = 1.0 - eff_smooth

        self.prev_lm = self.prev_lm * (1.0 - alpha) + lm68 * alpha
        self.prev_bbox = self.prev_bbox * (1.0 - alpha) + bbox * alpha
        return self.prev_bbox, self.prev_lm


class VideoFXEngine:
    def __init__(self, models_dir: Path, use_cuda: bool = True) -> None:
        self.models_dir = models_dir
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda else ["CPUExecutionProvider"]

        self.detector = ort.InferenceSession(str(models_dir / "yoloface_8n.onnx"), providers=providers)
        self.landmarker = ort.InferenceSession(str(models_dir / "2dfan4.onnx"), providers=providers)
        self.occluder: Optional[ort.InferenceSession] = None
        self.parser: Optional[ort.InferenceSession] = None
        self.providers = providers
        self._prev_hair_mask: Optional[np.ndarray] = None

    def _ensure_occluder(self) -> ort.InferenceSession:
        if self.occluder is None:
            self.occluder = ort.InferenceSession(str(self.models_dir / "xseg_3.onnx"), providers=self.providers)
        return self.occluder

    def _ensure_parser(self) -> ort.InferenceSession:
        if self.parser is None:
            self.parser = ort.InferenceSession(str(self.models_dir / "bisenet_resnet_34.onnx"), providers=self.providers)
        return self.parser

    def reset_temporal_state(self) -> None:
        self._prev_hair_mask = None

    def detect_primary_face(self, frame: np.ndarray, score_thresh: float = 0.35) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Detect largest confident face via yoloface_8n.onnx and return (bbox [x1,y1,x2,y2], lm5)."""
        fh, fw = frame.shape[:2]
        det_size = 640
        scale = min(det_size / fw, det_size / fh)
        tw, th = max(1, int(round(fw * scale))), max(1, int(round(fh * scale)))
        resized = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)

        canvas = np.zeros((det_size, det_size, 3), dtype=np.float32)
        canvas[:th, :tw, :] = resized
        inp = np.expand_dims(canvas.transpose(2, 0, 1), axis=0) / 255.0

        det = self.detector.run(None, {"input": inp})[0]
        det = np.squeeze(det).T
        boxes_raw, scores_raw, lm5_raw = np.split(det, [4, 5], axis=1)
        keep = np.where(scores_raw.ravel() > score_thresh)[0]
        if len(keep) == 0:
            return None, None

        ratio_w = fw / tw
        ratio_h = fh / th
        boxes_k = boxes_raw[keep]
        scores_k = scores_raw[keep].ravel()
        lm5_k = lm5_raw[keep]

        # Convert xywh -> xyxy
        xyxy = np.stack(
            [
                (boxes_k[:, 0] - boxes_k[:, 2] / 2) * ratio_w,
                (boxes_k[:, 1] - boxes_k[:, 3] / 2) * ratio_h,
                (boxes_k[:, 0] + boxes_k[:, 2] / 2) * ratio_w,
                (boxes_k[:, 1] + boxes_k[:, 3] / 2) * ratio_h,
            ],
            axis=1,
        )
        # Apply OpenCV NMS
        nms_boxes = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in xyxy]
        idxs = cv2.dnn.NMSBoxes(nms_boxes, scores_k.tolist(), score_thresh, 0.4)
        if len(idxs) == 0:
            return None, None
        idxs = np.array(idxs).ravel()

        # Select largest face by area
        best_i = max(idxs, key=lambda i: (xyxy[i, 2] - xyxy[i, 0]) * (xyxy[i, 3] - xyxy[i, 1]))
        bbox = np.clip(xyxy[best_i], [0, 0, 0, 0], [fw - 1, fh - 1, fw - 1, fh - 1]).astype(np.float32)
        lm = lm5_k[best_i].reshape(-1, 3)[:, :2].astype(np.float32)
        lm[:, 0] *= ratio_w
        lm[:, 1] *= ratio_h
        return bbox, lm

    def detect_landmarks_68(self, frame: np.ndarray, bbox: np.ndarray) -> np.ndarray:
        """Extract 68 facial landmarks via 2dfan4.onnx."""
        model_size = 256
        scale = 195.0 / max(float(np.max(bbox[2:] - bbox[:2])), 1.0)
        tx = (model_size - (bbox[0] + bbox[2]) * scale) * 0.5
        ty = (model_size - (bbox[1] + bbox[3]) * scale) * 0.5
        M = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float32)
        crop = cv2.warpAffine(frame, M, (model_size, model_size), borderMode=cv2.BORDER_REPLICATE)

        inp = np.expand_dims(crop.transpose(2, 0, 1).astype(np.float32) / 255.0, axis=0)
        lm68_out = self.landmarker.run(None, {"input": inp})[0]
        pts = lm68_out[0, :, :2] / 64.0 * 256.0
        M_inv = cv2.invertAffineTransform(M)
        ones = np.ones((pts.shape[0], 1), dtype=np.float32)
        pts_full = (np.hstack([pts, ones]) @ M_inv.T).astype(np.float32)
        return pts_full

    def compute_occlusion_mask(self, frame: np.ndarray, bbox: np.ndarray) -> np.ndarray:
        """Return full-frame float32 face visibility mask in [0, 1] using xseg_3.onnx (0 = occluded)."""
        sess = self._ensure_occluder()
        fh, fw = frame.shape[:2]
        cx = 0.5 * (bbox[0] + bbox[2])
        cy = 0.5 * (bbox[1] + bbox[3])
        size = max(bbox[2] - bbox[0], bbox[3] - bbox[1]) * 1.55
        scale = 256.0 / max(size, 1.0)
        tx = 128.0 - cx * scale
        ty = 128.0 - cy * scale
        M = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float32)
        crop = cv2.warpAffine(frame, M, (256, 256), borderMode=cv2.BORDER_REPLICATE)

        inp = np.expand_dims(crop.astype(np.float32) / 255.0, axis=0)
        pred = sess.run(None, {"input": inp})[0][0]
        if pred.ndim == 3:
            pred = pred[..., 0] if pred.shape[-1] == 1 else pred[0]
        mask_crop = np.clip(pred, 0.0, 1.0).astype(np.float32)
        mask_crop = (cv2.GaussianBlur(mask_crop, (0, 0), 3).clip(0.35, 1.0) - 0.35) / 0.65

        M_inv = cv2.invertAffineTransform(M)
        full_mask = cv2.warpAffine(mask_crop, M_inv, (fw, fh), flags=cv2.INTER_LINEAR, borderValue=1.0)
        return np.clip(full_mask, 0.0, 1.0)

    def _composite_quad(
        self,
        frame: np.ndarray,
        bgra: np.ndarray,
        center: np.ndarray,
        half_w: float,
        half_h: float,
        u: np.ndarray,
        v: np.ndarray,
        yaw_ratio: float,
        eye_dist: float,
        bbox: np.ndarray,
        opacity: float,
        use_occlusion: bool,
        occ_mask: Optional[np.ndarray] = None,
        perspective: bool = True,
    ) -> np.ndarray:
        fh, fw = frame.shape[:2]
        sh, sw = bgra.shape[:2]
        if sw < 2 or sh < 2 or half_w < 2.0 or half_h < 2.0 or opacity <= 0.01:
            return frame

        if perspective:
            left_scale = 1.0 - 0.14 * yaw_ratio
            right_scale = 1.0 + 0.14 * yaw_ratio
            left_w = half_w * (1.0 - 0.22 * yaw_ratio)
            right_w = half_w * (1.0 + 0.22 * yaw_ratio)
        else:
            left_scale = right_scale = 1.0
            left_w = right_w = half_w

        dst_pts = np.array(
            [
                center - u * left_w - v * (half_h * left_scale),
                center + u * right_w - v * (half_h * right_scale),
                center + u * right_w + v * (half_h * right_scale),
                center - u * left_w + v * (half_h * left_scale),
            ],
            dtype=np.float32,
        )
        src_pts = np.array([[0, 0], [sw - 1, 0], [sw - 1, sh - 1], [0, sh - 1]], dtype=np.float32)

        H_mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(
            bgra,
            H_mat,
            (fw, fh),
            flags=cv2.INTER_AREA,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )

        # Match ambient brightness around anchor so accessory blends naturally
        sx0 = max(0, int(center[0] - max(half_w, eye_dist)))
        sx1 = min(fw, int(center[0] + max(half_w, eye_dist)))
        sy0 = max(0, int(center[1] - max(half_h, eye_dist * 0.5)))
        sy1 = min(fh, int(center[1] + max(half_h, eye_dist * 0.5)))
        roi = frame[sy0:sy1, sx0:sx1]
        if roi.size > 0:
            mean_luma = float(np.mean(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)))
            gain = float(np.clip(0.55 + (mean_luma / 145.0) * 0.55, 0.55, 1.15))
        else:
            gain = 1.0

        fg_bgr = np.clip(warped[:, :, :3].astype(np.float32) * gain, 0, 255)
        alpha = (warped[:, :, 3].astype(np.float32) / 255.0) * float(np.clip(opacity, 0.0, 1.0))

        if use_occlusion:
            mask = occ_mask if occ_mask is not None else self.compute_occlusion_mask(frame, bbox)
            alpha = alpha * mask

        shadow_shift = max(2, int(round(eye_dist * 0.045)))
        M_sh = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, float(shadow_shift)]], dtype=np.float32)
        shadow_alpha = cv2.warpAffine(alpha, M_sh, (fw, fh), borderValue=0.0)
        shadow_alpha = cv2.GaussianBlur(shadow_alpha, (0, 0), max(2.0, eye_dist * 0.05)) * 0.25

        out = frame.astype(np.float32)
        out = out * (1.0 - shadow_alpha[..., None])
        out = fg_bgr * alpha[..., None] + out * (1.0 - alpha[..., None])
        return np.clip(out, 0, 255).astype(np.uint8)

    def apply_accessory(
        self,
        frame: np.ndarray,
        accessory_bgra: np.ndarray,
        bbox: np.ndarray,
        lm68: np.ndarray,
        accessory_type: str = "eyes",
        scale_mul: float = 1.0,
        x_offset: float = 0.0,
        y_offset: float = 0.0,
        opacity: float = 0.96,
        use_occlusion: bool = True,
    ) -> np.ndarray:
        """Warp and composite any transparent PNG accessory onto an anatomical face/head anchor."""
        acc_type = (accessory_type or "eyes").strip().lower()
        if acc_type not in ACCESSORY_TYPES:
            acc_type = "eyes"

        left_eye = lm68[36:42].mean(axis=0)
        right_eye = lm68[42:48].mean(axis=0)
        nose_bridge = lm68[27]
        nose_tip = lm68[30]
        brow_mid = lm68[17:27].mean(axis=0)
        chin = lm68[8]
        left_temple = lm68[0]
        right_temple = lm68[16]

        eye_vec = right_eye - left_eye
        eye_dist = float(np.linalg.norm(eye_vec))
        if eye_dist < 8.0:
            return frame

        u = eye_vec / eye_dist
        v = np.array([-u[1], u[0]], dtype=np.float32)

        jaw_width = max(float(np.linalg.norm(right_temple - left_temple)), eye_dist * 1.6)
        face_h = max(float(np.linalg.norm(chin - brow_mid)), eye_dist * 1.4)

        d_left = float(np.linalg.norm(left_eye - left_temple))
        d_right = float(np.linalg.norm(right_temple - right_eye))
        yaw_ratio = float(np.clip((d_right - d_left) / max(d_right + d_left, 1.0), -0.45, 0.45))

        sh, sw = accessory_bgra.shape[:2]
        aspect = float(sh) / max(float(sw), 1.0)
        nudge = u * (x_offset * eye_dist) + v * (y_offset * eye_dist)

        if acc_type == "eyes":
            center = 0.5 * (left_eye + right_eye) * 0.72 + nose_bridge * 0.28 + nudge
            half_w = 1.24 * eye_dist * scale_mul
            half_h = half_w * aspect
            return self._composite_quad(
                frame, accessory_bgra, center, half_w, half_h, u, v, yaw_ratio,
                eye_dist, bbox, opacity, use_occlusion, perspective=True,
            )

        if acc_type == "head":
            half_w = 0.85 * jaw_width * scale_mul
            half_h = half_w * aspect
            center = brow_mid - v * (0.42 * face_h + 0.52 * half_h) + nudge
            return self._composite_quad(
                frame, accessory_bgra, center, half_w, half_h, u, v, yaw_ratio,
                eye_dist, bbox, opacity, use_occlusion, perspective=True,
            )

        if acc_type in ("ears", "left_ear", "right_ear"):
            half_h = 0.18 * face_h * scale_mul
            half_w = half_h / max(aspect, 0.15)
            out = frame
            occ_mask = self.compute_occlusion_mask(frame, bbox) if use_occlusion else None

            if acc_type in ("ears", "left_ear"):
                # Fade viewer-left ear smoothly when head turns strongly to viewer's left (yaw_ratio > 0.25)
                vis_l = float(np.clip(1.0 - max(0.0, yaw_ratio - 0.18) * 3.2, 0.0, 1.0))
                left_ear_pt = lm68[2] - u * (0.12 * jaw_width) + v * (0.08 * face_h + half_h * 0.45) + nudge
                out = self._composite_quad(
                    out, accessory_bgra, left_ear_pt, half_w, half_h, u, v, 0.0,
                    eye_dist, bbox, opacity * vis_l, use_occlusion, occ_mask=occ_mask, perspective=False,
                )

            if acc_type in ("ears", "right_ear"):
                vis_r = float(np.clip(1.0 - max(0.0, -yaw_ratio - 0.18) * 3.2, 0.0, 1.0))
                right_ear_pt = lm68[14] + u * (0.12 * jaw_width) + v * (0.08 * face_h + half_h * 0.45) + u * (-x_offset * eye_dist) + v * (y_offset * eye_dist)
                flipped = cv2.flip(accessory_bgra, 1) if acc_type == "ears" else accessory_bgra
                out = self._composite_quad(
                    out, flipped, right_ear_pt, half_w, half_h, u, v, 0.0,
                    eye_dist, bbox, opacity * vis_r, use_occlusion, occ_mask=occ_mask, perspective=False,
                )
            return out

        if acc_type == "neck":
            half_w = 0.62 * jaw_width * scale_mul
            half_h = half_w * aspect
            center = chin + v * (0.28 * face_h + 0.35 * half_h) + nudge
            return self._composite_quad(
                frame, accessory_bgra, center, half_w, half_h, u, v, yaw_ratio * 0.5,
                eye_dist, bbox, opacity, use_occlusion, perspective=True,
            )

        if acc_type == "mouth":
            half_w = 0.58 * jaw_width * scale_mul
            half_h = half_w * aspect
            center = 0.55 * nose_tip + 0.45 * chin + nudge
            return self._composite_quad(
                frame, accessory_bgra, center, half_w, half_h, u, v, yaw_ratio,
                eye_dist, bbox, opacity, use_occlusion, perspective=True,
            )

        # forehead
        half_w = 0.45 * eye_dist * scale_mul
        half_h = half_w * aspect
        center = brow_mid - v * (0.26 * face_h) + nudge
        return self._composite_quad(
            frame, accessory_bgra, center, half_w, half_h, u, v, yaw_ratio,
            eye_dist, bbox, opacity, use_occlusion, perspective=True,
        )

    def apply_glasses(
        self,
        frame: np.ndarray,
        glasses_bgra: np.ndarray,
        bbox: np.ndarray,
        lm68: np.ndarray,
        scale_mul: float = 1.0,
        y_offset: float = 0.0,
        opacity: float = 0.96,
        use_occlusion: bool = True,
    ) -> np.ndarray:
        """Backward-compatible wrapper for eye-anchored accessories."""
        return self.apply_accessory(
            frame,
            glasses_bgra,
            bbox,
            lm68,
            accessory_type="eyes",
            scale_mul=scale_mul,
            x_offset=0.0,
            y_offset=y_offset,
            opacity=opacity,
            use_occlusion=use_occlusion,
        )

    def apply_hair_color(
        self,
        frame: np.ndarray,
        bbox: np.ndarray,
        target_rgb: Tuple[int, int, int],
        strength: float = 0.6,
        temporal_smooth: float = 0.6,
    ) -> np.ndarray:
        """Segment hair via bisenet_resnet_34.onnx (class 17) and recolor in LAB space preserving texture."""
        sess = self._ensure_parser()
        fh, fw = frame.shape[:2]

        # Generous head crop shifted slightly upward to capture full hairstyle
        cx = 0.5 * (bbox[0] + bbox[2])
        cy = 0.5 * (bbox[1] + bbox[3]) - 0.22 * (bbox[3] - bbox[1])
        size = max(bbox[2] - bbox[0], bbox[3] - bbox[1]) * 2.6
        scale = 512.0 / max(size, 1.0)
        tx = 256.0 - cx * scale
        ty = 256.0 - cy * scale
        M = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float32)
        crop = cv2.warpAffine(frame, M, (512, 512), borderMode=cv2.BORDER_REPLICATE)

        inp = crop[:, :, ::-1].astype(np.float32) / 255.0
        inp = (inp - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
        inp = np.expand_dims(inp.transpose(2, 0, 1), axis=0)

        logits = sess.run(None, {"input": inp})[0][0]
        seg = np.argmax(logits, axis=0)
        hair_crop = (seg == 17).astype(np.float32)
        hair_crop = cv2.GaussianBlur(hair_crop, (0, 0), 3.0)

        M_inv = cv2.invertAffineTransform(M)
        hair_mask = cv2.warpAffine(hair_crop, M_inv, (fw, fh), flags=cv2.INTER_LINEAR, borderValue=0.0)
        hair_mask = np.clip(hair_mask, 0.0, 1.0)

        if self._prev_hair_mask is not None and self._prev_hair_mask.shape == hair_mask.shape and temporal_smooth > 0:
            hair_mask = self._prev_hair_mask * temporal_smooth + hair_mask * (1.0 - temporal_smooth)
        self._prev_hair_mask = hair_mask.copy()

        # Luminance-preserving CIELAB recoloring keeps hair shine & strand texture natural
        target_bgr_px = np.uint8([[[target_rgb[2], target_rgb[1], target_rgb[0]]]])
        target_lab = cv2.cvtColor(target_bgr_px, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)

        frame_lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        recolored_lab = frame_lab.copy()
        # Gently pull L toward target lightness while preserving highlight contrast
        recolored_lab[:, :, 0] = np.clip(frame_lab[:, :, 0] * 0.72 + target_lab[0] * 0.28, 0, 255)
        recolored_lab[:, :, 1] = target_lab[1]
        recolored_lab[:, :, 2] = target_lab[2]
        recolored_bgr = cv2.cvtColor(recolored_lab.astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)

        blend = (hair_mask * float(np.clip(strength, 0.0, 1.0)))[..., None]
        out = recolored_bgr * blend + frame.astype(np.float32) * (1.0 - blend)
        return np.clip(out, 0, 255).astype(np.uint8)
