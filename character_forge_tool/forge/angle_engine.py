"""
Option A: 3D-Aware Multi-Angle Face Pack Synthesizer.

Uses LivePortrait's 3D canonical feature volume + 3D Euler head rotation +
expression/eye/lip retargeting in a single persistent GPU CUDA session to
expand limited photos (e.g. 5-25 images) into a balanced, identity-verified,
dfl_whole_face-aligned 512x512 multi-angle dataset with xseg_3 face masks.
"""

from __future__ import annotations

import json
import math
import shutil
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from .models_env import resolve_all_option_a_models

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}

WARP_TEMPLATES = {
    "arcface_112_v2": np.array(
        [
            [0.34191607, 0.46157411],
            [0.65653393, 0.45983393],
            [0.50022500, 0.64050536],
            [0.37097589, 0.82469196],
            [0.63151696, 0.82325089],
        ],
        dtype=np.float32,
    ),
    "dfl_whole_face": np.array(
        [
            [0.35342266, 0.39285716],
            [0.62797622, 0.39285716],
            [0.48660713, 0.54017860],
            [0.38839287, 0.68750011],
            [0.59821427, 0.68750011],
        ],
        dtype=np.float32,
    ),
    "ffhq_512": np.array(
        [
            [0.37691676, 0.46864664],
            [0.62285697, 0.46912813],
            [0.50123859, 0.61331904],
            [0.39308822, 0.72541100],
            [0.61150205, 0.72490465],
        ],
        dtype=np.float32,
    ),
}

EXPRESSION_MIN = np.array(
    [
        [
            [-2.88067125e-02, -8.12731311e-02, -1.70541159e-03],
            [-4.88598682e-02, -3.32196616e-02, -1.67431499e-04],
            [-6.75425082e-02, -4.28681746e-02, -1.98950816e-04],
            [-7.23103955e-02, -3.28503326e-02, -7.31324719e-04],
            [-3.87073644e-02, -6.01546466e-02, -5.50269964e-04],
            [-6.38048723e-02, -2.23840728e-01, -7.13261834e-04],
            [-3.02710701e-02, -3.93195450e-02, -8.24086510e-06],
            [-2.95799859e-02, -5.39318882e-02, -1.74219604e-04],
            [-2.92359516e-02, -1.53050944e-02, -6.30460854e-05],
            [-5.56493877e-03, -2.34344602e-02, -1.26858242e-04],
            [-4.37593013e-02, -2.77768299e-02, -2.70503685e-02],
            [-1.76926646e-02, -1.91676542e-02, -1.15090821e-04],
            [-8.34268332e-03, -3.99775570e-03, -3.27481248e-05],
            [-3.40162888e-02, -2.81868968e-02, -1.96679524e-04],
            [-2.91855410e-02, -3.97511162e-02, -2.81230678e-05],
            [-1.50395725e-02, -2.49494594e-02, -9.42573533e-05],
            [-1.67938769e-02, -2.00953931e-02, -4.00750607e-04],
            [-1.86435618e-02, -2.48535164e-02, -2.74416432e-02],
            [-4.61211195e-03, -1.21660791e-02, -2.93173041e-04],
            [-4.10017073e-02, -7.43824020e-02, -4.42762971e-02],
            [-1.90370996e-02, -3.74363363e-02, -1.34740388e-02],
        ]
    ],
    dtype=np.float32,
)

EXPRESSION_MAX = np.array(
    [
        [
            [4.46682945e-02, 7.08772913e-02, 4.08344204e-04],
            [2.14308221e-02, 6.15894832e-02, 4.85319615e-05],
            [3.02363783e-02, 4.45043296e-02, 1.28298725e-05],
            [3.05869691e-02, 3.79812494e-02, 6.57040102e-04],
            [4.45670523e-02, 3.97259220e-02, 7.10966764e-04],
            [9.43699256e-02, 9.85926315e-02, 2.02551950e-04],
            [1.61131397e-02, 2.92906128e-02, 3.44733417e-06],
            [5.23825921e-02, 1.07065082e-01, 6.61510974e-04],
            [2.85718683e-03, 8.32320191e-03, 2.39314613e-04],
            [2.57947259e-02, 1.60935968e-02, 2.41853559e-05],
            [4.90833223e-02, 3.43903080e-02, 3.22353356e-02],
            [1.44766076e-02, 3.39248963e-02, 1.42291479e-04],
            [8.75749043e-04, 6.82212645e-03, 2.76097053e-05],
            [1.86958015e-02, 3.84016186e-02, 7.33085908e-05],
            [2.01714113e-02, 4.90544215e-02, 2.34028921e-05],
            [2.46518422e-02, 3.29151377e-02, 3.48571630e-05],
            [2.22457591e-02, 1.21796541e-02, 1.56396593e-04],
            [1.72109623e-02, 3.01626958e-02, 1.36556877e-02],
            [1.83460284e-02, 1.61141958e-02, 2.87440169e-04],
            [3.57594155e-02, 1.80554688e-01, 2.75554154e-02],
            [2.17450950e-02, 8.66811201e-02, 3.34241726e-02],
        ]
    ],
    dtype=np.float32,
)


@dataclass
class PoseSpec:
    yaw: float
    pitch: float
    roll: float = 0.0
    smile: float = 0.0
    lip_open: float = 0.0
    eye_open: float = 0.0
    gaze_h: float = 0.0
    gaze_v: float = 0.0
    eyebrow: float = 0.0
    tag: str = "neutral"


def create_rotation(pitch: float, yaw: float, roll: float) -> np.ndarray:
    return Rotation.from_euler("xyz", [pitch, yaw, roll], degrees=True).as_matrix().astype(np.float32)


def limit_angle(
    base_pitch: float, base_yaw: float, base_roll: float,
    out_pitch: float, out_yaw: float, out_roll: float,
) -> Tuple[float, float, float]:
    p_min = min(base_pitch, -28.0) if base_pitch < 0 else -28.0
    p_max = max(base_pitch, 28.0) if base_pitch > 0 else 28.0
    y_min = min(base_yaw, -55.0) if base_yaw < 0 else -55.0
    y_max = max(base_yaw, 55.0) if base_yaw > 0 else 55.0
    r_min = min(base_roll, -18.0) if base_roll < 0 else -18.0
    r_max = max(base_roll, 18.0) if base_roll > 0 else 18.0
    return (
        float(np.clip(out_pitch, p_min, p_max)),
        float(np.clip(out_yaw, y_min, y_max)),
        float(np.clip(out_roll, r_min, r_max)),
    )


def scale_lm5(lm5: np.ndarray, factor: float) -> np.ndarray:
    center = lm5.mean(axis=0, keepdims=True)
    return ((lm5 - center) * factor + center).astype(np.float32)


def lm68_to_lm5(lm68: np.ndarray) -> np.ndarray:
    return np.array(
        [
            lm68[36:42].mean(axis=0),
            lm68[42:48].mean(axis=0),
            lm68[30],
            lm68[48],
            lm68[54],
        ],
        dtype=np.float32,
    )


def warp_by_lm5(frame: np.ndarray, lm5: np.ndarray, template_name: str, size: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    tpl = WARP_TEMPLATES[template_name] * np.array(size, dtype=np.float32)
    mat, _ = cv2.estimateAffinePartial2D(lm5.astype(np.float32), tpl, method=cv2.RANSAC, ransacReprojThreshold=100)
    if mat is None:
        mat, _ = cv2.estimateAffinePartial2D(lm5.astype(np.float32), tpl)
    crop = cv2.warpAffine(frame, mat, size, borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_AREA)
    return crop, mat


def transform_points(pts: np.ndarray, mat: np.ndarray) -> np.ndarray:
    return cv2.transform(pts.reshape(1, -1, 2), mat).reshape(-1, 2)


def calc_dist_ratio(lm68: np.ndarray, top_i: int, bot_i: int, left_i: int, right_i: int) -> float:
    v = lm68[top_i] - lm68[bot_i]
    h = lm68[left_i] - lm68[right_i]
    return float(np.linalg.norm(v) / (np.linalg.norm(h) + 1e-6))


def apply_lighting_jitter(bgr: np.ndarray, variant_idx: int) -> np.ndarray:
    """Subtle realistic color/exposure jitter so C1 .dfm generalizes across lighting."""
    presets = [
        (1.0, 0.0, 1.0, 1.0),     # neutral
        (1.08, 6.0, 1.04, 0.97),  # slightly brighter warm
        (0.92, -6.0, 0.96, 1.04), # slightly cooler dim
        (1.05, -4.0, 1.0, 1.0),   # slight contrast boost
        (0.95, 5.0, 1.02, 0.98),  # soft fill light
    ]
    alpha, beta, r_mul, b_mul = presets[variant_idx % len(presets)]
    out = bgr.astype(np.float32) * alpha + beta
    out[:, :, 2] *= r_mul
    out[:, :, 0] *= b_mul
    return np.clip(out, 0, 255).astype(np.uint8)


def build_pose_schedule(count: int, yaw_max: float = 48.0, pitch_max: float = 20.0, with_expressions: bool = True) -> List[PoseSpec]:
    """Generate a well-balanced 3D yaw/pitch/roll + expression schedule of exact target size."""
    specs: List[PoseSpec] = []

    # Expression presets to interleave across poses
    expr_bank = (
        [
            dict(tag="neutral"),
            dict(tag="smile", smile=0.45, eyebrow=0.15),
            dict(tag="open", lip_open=0.35, smile=0.15),
            dict(tag="gaze_l", gaze_h=-0.55),
            dict(tag="gaze_r", gaze_h=0.55),
            dict(tag="serious", smile=-0.25, eyebrow=-0.25),
            dict(tag="squint", eye_open=-0.35, smile=0.25),
            dict(tag="look_up", gaze_v=0.45, eyebrow=0.25),
        ]
        if with_expressions
        else [dict(tag="neutral")]
    )

    if count <= 36:
        yaws = np.linspace(-yaw_max, yaw_max, 9)
        pitches = [-pitch_max * 0.85, 0.0, pitch_max * 0.85]
        rolls = [0.0, -8.0, 8.0]
    elif count <= 72:
        yaws = np.linspace(-yaw_max, yaw_max, 11)
        pitches = [-pitch_max, -pitch_max * 0.45, 0.0, pitch_max * 0.45, pitch_max]
        rolls = [0.0, -10.0, 10.0]
    else:
        yaws = np.linspace(-yaw_max, yaw_max, 15)
        pitches = [-pitch_max, -pitch_max * 0.5, 0.0, pitch_max * 0.5, pitch_max]
        rolls = [0.0, -12.0, 12.0, -6.0, 6.0]

    # Core grid (yaw x pitch) with varied expressions
    e_idx = 0
    for p in pitches:
        for y in yaws:
            # Avoid extreme corner combinations (max yaw + max pitch simultaneously distorts 3D volume)
            if abs(y) > yaw_max * 0.78 and abs(p) > pitch_max * 0.75:
                continue
            ep = expr_bank[e_idx % len(expr_bank)]
            roll_val = rolls[e_idx % len(rolls)] if abs(y) < yaw_max * 0.6 else 0.0
            specs.append(PoseSpec(yaw=float(y), pitch=float(p), roll=float(roll_val), **ep))
            e_idx += 1

    # Top up with extra frontal/mid-angle expression & roll variations if count > grid size
    extra_yaws = [0.0, -15.0, 15.0, -30.0, 30.0, -42.0, 42.0]
    extra_pitches = [0.0, -10.0, 10.0, -16.0, 16.0]
    k = 0
    while len(specs) < count:
        y = extra_yaws[k % len(extra_yaws)]
        p = extra_pitches[(k // len(extra_yaws)) % len(extra_pitches)]
        r = rolls[(k + 1) % len(rolls)]
        ep = expr_bank[(k + 1) % len(expr_bank)]
        specs.append(PoseSpec(yaw=float(y), pitch=float(p), roll=float(r), **ep))
        k += 1

    # Prioritize balanced spread across the full range if grid exceeded count
    if len(specs) > count:
        indices = np.linspace(0, len(specs) - 1, count).round().astype(int)
        specs = [specs[i] for i in indices]

    return specs


class AngleForgeEngine:
    def __init__(self, use_cuda: bool = True) -> None:
        import onnxruntime as ort

        ort.set_default_logger_severity(3)
        self.models = resolve_all_option_a_models()
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda else ["CPUExecutionProvider"]

        def _load(name: str):
            return ort.InferenceSession(str(self.models[name]), providers=providers)

        self.yolo = _load("yoloface_8n.onnx")
        self.fan = _load("2dfan4.onnx")
        self.arcface = _load("arcface_w600k_r50.onnx")
        self.xseg = _load("xseg_3.onnx")
        self.lp_feat = _load("live_portrait_feature_extractor.onnx")
        self.lp_motion = _load("live_portrait_motion_extractor.onnx")
        self.lp_eye = _load("live_portrait_eye_retargeter.onnx")
        self.lp_lip = _load("live_portrait_lip_retargeter.onnx")
        self.lp_stitch = _load("live_portrait_stitcher.onnx")
        self.lp_gen = _load("live_portrait_generator.onnx")
        self.active_providers = self.lp_gen.get_providers()

    def detect_primary_face(self, bgr: np.ndarray, score_thresh: float = 0.35) -> Optional[Tuple[np.ndarray, float]]:
        fh, fw = bgr.shape[:2]
        det_size = 640
        scale = min(det_size / fw, det_size / fh)
        tw, th = max(1, int(round(fw * scale))), max(1, int(round(fh * scale)))
        resized = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((det_size, det_size, 3), dtype=np.float32)
        canvas[:th, :tw, :] = resized
        inp = np.expand_dims(canvas.transpose(2, 0, 1), axis=0) / 255.0
        det = self.yolo.run(None, {"input": inp})[0]
        det = np.squeeze(det).T
        boxes_raw, scores_raw, _ = np.split(det, [4, 5], axis=1)
        keep = np.where(scores_raw.ravel() > score_thresh)[0]
        if len(keep) == 0:
            return None
        rw, rh = fw / tw, fh / th
        bk = boxes_raw[keep]
        sk = scores_raw[keep].ravel()
        xyxy = np.stack(
            [
                (bk[:, 0] - bk[:, 2] / 2) * rw,
                (bk[:, 1] - bk[:, 3] / 2) * rh,
                (bk[:, 0] + bk[:, 2] / 2) * rw,
                (bk[:, 1] + bk[:, 3] / 2) * rh,
            ],
            axis=1,
        )
        nms_boxes = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in xyxy]
        idxs = cv2.dnn.NMSBoxes(nms_boxes, sk.tolist(), score_thresh, 0.4)
        if len(idxs) == 0:
            return None
        idxs = np.array(idxs).ravel()
        best = max(idxs, key=lambda i: (xyxy[i, 2] - xyxy[i, 0]) * (xyxy[i, 3] - xyxy[i, 1]))
        bbox = np.clip(xyxy[best], [0, 0, 0, 0], [fw - 1, fh - 1, fw - 1, fh - 1]).astype(np.float32)
        return bbox, float(sk[best])

    def detect_lm68(self, bgr: np.ndarray, bbox: np.ndarray) -> np.ndarray:
        msize = 256
        scale = 195.0 / max(float(max(bbox[2] - bbox[0], bbox[3] - bbox[1])), 1.0)
        tx = (msize - (bbox[0] + bbox[2]) * scale) * 0.5
        ty = (msize - (bbox[1] + bbox[3]) * scale) * 0.5
        mat = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float32)
        crop = cv2.warpAffine(bgr, mat, (msize, msize), borderMode=cv2.BORDER_REPLICATE)
        inp = np.expand_dims(crop.transpose(2, 0, 1).astype(np.float32) / 255.0, axis=0)
        out_lm, _ = self.fan.run(None, {"input": inp})
        lm68 = (out_lm[:, :, :2][0] / 64.0 * 256.0).astype(np.float32)
        return transform_points(lm68, cv2.invertAffineTransform(mat))

    def get_embedding(self, bgr: np.ndarray, lm5: np.ndarray) -> np.ndarray:
        crop, _ = warp_by_lm5(bgr, lm5, "arcface_112_v2", (112, 112))
        inp = (crop.astype(np.float32) / 127.5 - 1.0)[:, :, ::-1].transpose(2, 0, 1)
        emb = self.arcface.run(None, {"input": np.expand_dims(inp, axis=0)})[0].ravel()
        return emb / (np.linalg.norm(emb) + 1e-8)

    def get_xseg_mask(self, aligned_bgr: np.ndarray) -> np.ndarray:
        crop = cv2.resize(aligned_bgr, (256, 256), interpolation=cv2.INTER_AREA)
        inp = np.expand_dims(crop.astype(np.float32) / 255.0, axis=0)
        mask = self.xseg.run(None, {"input": inp})[0][0]
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        mask = np.clip(mask, 0.0, 1.0)
        mask = cv2.GaussianBlur(mask, (5, 5), 1.0)
        return (mask * 255.0).clip(0, 255).astype(np.uint8)

    def extract_3d_state(self, bgr: np.ndarray, lm5: np.ndarray, lm68: np.ndarray) -> dict:
        crop_512, _ = warp_by_lm5(bgr, scale_lm5(lm5, 1.5), "ffhq_512", (512, 512))
        crop_256 = cv2.resize(crop_512, (256, 256), interpolation=cv2.INTER_AREA)
        inp = np.expand_dims((crop_256[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1), axis=0)

        feature_volume = self.lp_feat.run(None, {"input": inp})[0]
        pitch, yaw, roll, scale, translation, expression, motion_points = self.lp_motion.run(None, {"input": inp})
        p_val = float(np.asarray(pitch).item())
        y_val = float(np.asarray(yaw).item())
        r_val = float(np.asarray(roll).item())
        base_rot = create_rotation(p_val, y_val, r_val)
        motion_target = scale * (motion_points @ base_rot.T + expression) + translation

        # Also transform lm68 into the 512 crop for eye/lip ratios
        _, mat_512 = warp_by_lm5(bgr, scale_lm5(lm5, 1.5), "ffhq_512", (512, 512))
        lm68_crop = transform_points(lm68, mat_512)
        return {
            "feature_volume": feature_volume,
            "pitch": p_val,
            "yaw": y_val,
            "roll": r_val,
            "scale": scale,
            "translation": translation,
            "expression": expression,
            "motion_points": motion_points,
            "motion_target": motion_target,
            "lm68_crop": lm68_crop,
        }

    def render_3d_pose(self, state: dict, pose: PoseSpec) -> np.ndarray:
        expr = state["expression"].copy()

        # Eye gaze
        if pose.gaze_h != 0.0:
            if pose.gaze_h > 0:
                expr[0, 11, 0] += np.interp(pose.gaze_h, [-1, 1], [-0.015, 0.015])
                expr[0, 15, 0] += np.interp(pose.gaze_h, [-1, 1], [-0.020, 0.020])
            else:
                expr[0, 11, 0] += np.interp(pose.gaze_h, [-1, 1], [-0.020, 0.020])
                expr[0, 15, 0] += np.interp(pose.gaze_h, [-1, 1], [-0.015, 0.015])
        if pose.gaze_v != 0.0:
            expr[0, 1, 1] += np.interp(pose.gaze_v, [-1, 1], [-0.0025, 0.0025])
            expr[0, 2, 1] -= np.interp(pose.gaze_v, [-1, 1], [-0.0025, 0.0025])
            expr[0, 11, 1] -= np.interp(pose.gaze_v, [-1, 1], [-0.010, 0.010])
            expr[0, 13, 1] -= np.interp(pose.gaze_v, [-1, 1], [-0.005, 0.005])
            expr[0, 15, 1] -= np.interp(pose.gaze_v, [-1, 1], [-0.010, 0.010])
            expr[0, 16, 1] -= np.interp(pose.gaze_v, [-1, 1], [-0.005, 0.005])

        # Eyebrow direction
        if pose.eyebrow != 0.0:
            if pose.eyebrow > 0:
                expr[0, 1, 1] += np.interp(pose.eyebrow, [-1, 1], [-0.015, 0.015])
                expr[0, 2, 1] -= np.interp(pose.eyebrow, [-1, 1], [-0.020, 0.020])
            else:
                expr[0, 1, 0] -= np.interp(pose.eyebrow, [-1, 1], [-0.015, 0.015])
                expr[0, 2, 0] += np.interp(pose.eyebrow, [-1, 1], [-0.020, 0.020])
                expr[0, 1, 1] += np.interp(pose.eyebrow, [-1, 1], [-0.005, 0.005])
                expr[0, 2, 1] -= np.interp(pose.eyebrow, [-1, 1], [-0.005, 0.005])

        # Smile
        if pose.smile != 0.0:
            if pose.smile > 0:
                expr[0, 20, 1] -= np.interp(pose.smile, [-1, 1], [-0.015, 0.015])
                expr[0, 14, 1] -= np.interp(pose.smile, [-1, 1], [-0.025, 0.025])
                expr[0, 17, 1] += np.interp(pose.smile, [-1, 1], [-0.01, 0.01])
                expr[0, 17, 2] += np.interp(pose.smile, [-1, 1], [-0.004, 0.004])
                expr[0, 3, 1] -= np.interp(pose.smile, [-1, 1], [-0.0045, 0.0045])
                expr[0, 7, 1] -= np.interp(pose.smile, [-1, 1], [-0.0045, 0.0045])
            else:
                expr[0, 14, 1] -= np.interp(pose.smile, [-1, 1], [-0.02, 0.02])
                expr[0, 17, 1] += np.interp(pose.smile, [-1, 1], [-0.003, 0.003])
                expr[0, 19, 1] += np.interp(pose.smile, [-1, 1], [-0.02, 0.02])
                expr[0, 19, 2] -= np.interp(pose.smile, [-1, 1], [-0.005, 0.005])
                expr[0, 20, 2] += np.interp(pose.smile, [-1, 1], [-0.01, 0.01])
                expr[0, 3, 1] += np.interp(pose.smile, [-1, 1], [-0.0045, 0.0045])
                expr[0, 7, 1] += np.interp(pose.smile, [-1, 1], [-0.0045, 0.0045])

        expr = np.clip(expr, EXPRESSION_MIN, EXPRESSION_MAX).astype(np.float32)

        # Absolute target pose clamped cleanly from base pose
        ep, ey, er = limit_angle(
            state["pitch"], state["yaw"], state["roll"],
            pose.pitch, pose.yaw, pose.roll,
        )
        rot = create_rotation(ep, ey, er)
        mp_src = (state["motion_points"] @ rot.T + expr) * state["scale"] + state["translation"]

        lm68 = state["lm68_crop"]
        if pose.eye_open != 0.0:
            le = calc_dist_ratio(lm68, 37, 40, 39, 36)
            re = calc_dist_ratio(lm68, 43, 46, 45, 42)
            tgt = 0.0 if pose.eye_open < 0 else 0.6
            eye_in = np.concatenate([state["motion_target"].ravel(), [le, re, tgt]]).reshape(1, -1).astype(np.float32)
            eye_delta = self.lp_eye.run(None, {"input": eye_in})[0] * abs(pose.eye_open)
            mp_src = mp_src + eye_delta.reshape(-1, 21, 3)

        if pose.lip_open != 0.0:
            lr = calc_dist_ratio(lm68, 62, 66, 54, 48)
            tgt = 0.0 if pose.lip_open < 0 else 1.0
            lip_in = np.concatenate([state["motion_target"].ravel(), [lr, tgt]]).reshape(1, -1).astype(np.float32)
            lip_delta = self.lp_lip.run(None, {"input": lip_in})[0] * abs(pose.lip_open)
            mp_src = mp_src + lip_delta.reshape(-1, 21, 3)

        mp_stitched = self.lp_stitch.run(None, {"source": mp_src.astype(np.float32), "target": state["motion_target"].astype(np.float32)})[0]
        gen = self.lp_gen.run(
            None,
            {
                "feature_volume": state["feature_volume"],
                "source": mp_stitched,
                "target": state["motion_target"].astype(np.float32),
            },
        )[0][0]
        bgr = (gen.transpose(1, 2, 0).clip(0.0, 1.0) * 255.0).astype(np.uint8)[:, :, ::-1]
        return bgr

    def generate_angle_pack(
        self,
        source_dir: Optional[Path],
        out_dir: Path,
        name: str,
        target_count: int = 72,
        yaw_max: float = 48.0,
        pitch_max: float = 20.0,
        with_expressions: bool = True,
        lighting_aug: bool = False,
        min_identity: float = 0.45,
        align_size: int = 512,
        max_bases: int = 4,
        source_videos: Optional[List[Path]] = None,
        video_step_sec: float = 0.35,
        video_max_faces: int = 120,
    ) -> dict:
        t0 = time.time()
        files = sorted(p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS) if (source_dir and source_dir.is_dir()) else []
        valid_videos = [Path(v) for v in (source_videos or []) if Path(v).is_file()]
        if not files and not valid_videos:
            raise FileNotFoundError("No source photos or training videos provided for Option A.")

        print("=" * 68)
        print(f"Option A · 3D-Aware Multi-Angle Pack Generator")
        print(f"Character    : {name}")
        print(f"Input photos : {len(files)} file(s)" + (f" from {source_dir}" if files else " (none)"))
        print(f"Input videos : {len(valid_videos)} file(s)" + (f" ({', '.join(v.name for v in valid_videos)})" if valid_videos else " (none)"))
        print(f"Target count : {target_count} 3D angles (+ curated real faces)")
        print(f"Pose range   : yaw ±{yaw_max:.0f}°, pitch ±{pitch_max:.0f}° | expressions={'ON' if with_expressions else 'OFF'} | lighting={'ON' if lighting_aug else 'OFF'}")
        print(f"Providers    : {self.active_providers}")
        print("=" * 68)

        # Stage 1a: Analyze all real input photos
        analyzed = []
        c0, c1 = int(align_size * 0.18), int(align_size * 0.82)
        for p in files:
            bgr = cv2.imread(str(p))
            if bgr is None:
                continue
            h, w = bgr.shape[:2]
            if min(h, w) < 120:
                continue
            det = self.detect_primary_face(bgr, score_thresh=0.35)
            if det is None:
                continue
            bbox, det_score = det
            bw, bh = float(bbox[2] - bbox[0]), float(bbox[3] - bbox[1])
            if min(bw, bh) < 70:
                continue
            lm68 = self.detect_lm68(bgr, bbox)
            lm5 = lm68_to_lm5(lm68)
            emb = self.get_embedding(bgr, lm5)
            aligned, _ = warp_by_lm5(bgr, lm5, "dfl_whole_face", (align_size, align_size))
            gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray[c0:c1, c0:c1], cv2.CV_64F).var())
            # Estimate frontalness from eye/nose horizontal symmetry
            eye_mid_x = 0.5 * (lm5[0, 0] + lm5[1, 0])
            eye_dist = max(float(np.linalg.norm(lm5[1] - lm5[0])), 1.0)
            frontal_pen = abs(float(lm5[2, 0]) - eye_mid_x) / eye_dist
            quality = sharpness * min(min(bw, bh) / 256.0, 1.4) * (1.0 / (1.0 + frontal_pen * 1.5))
            analyzed.append(
                {
                    "source_name": p.name,
                    "from_video": False,
                    "bgr": bgr,
                    "lm68": lm68,
                    "lm5": lm5,
                    "emb": emb,
                    "aligned": aligned,
                    "mask": None,
                    "sharpness": sharpness,
                    "frontal_pen": frontal_pen,
                    "quality": quality,
                    "det_score": det_score,
                }
            )

        photo_ref_emb: Optional[np.ndarray] = None
        if analyzed:
            analyzed.sort(key=lambda x: x["quality"], reverse=True)
            top_photo_ref = analyzed[: min(8, len(analyzed))]
            photo_ref_emb = np.mean([x["emb"] for x in top_photo_ref], axis=0)
            photo_ref_emb = photo_ref_emb / (np.linalg.norm(photo_ref_emb) + 1e-8)

        # Stage 1b: Extract identity-consistent faces from optional training videos
        if valid_videos:
            from .video_extractor import extract_character_faces_from_videos

            vid_faces = extract_character_faces_from_videos(
                self,
                valid_videos,
                align_size=align_size,
                step_sec=video_step_sec,
                max_faces=video_max_faces,
                ref_embedding=photo_ref_emb,
                min_identity=max(0.35, min_identity - 0.05),
            )
            for vf in vid_faces:
                vf["from_video"] = True
                analyzed.append(vf)

        if not analyzed:
            raise RuntimeError("No usable faces detected in the uploaded source photos or training videos.")

        analyzed.sort(key=lambda x: x["quality"], reverse=True)

        # Reference identity embedding from photos if present, else top sharpest extracted faces
        if photo_ref_emb is not None:
            ref_emb = photo_ref_emb
        else:
            top_ref = analyzed[: min(12, len(analyzed))]
            ref_emb = np.mean([x["emb"] for x in top_ref], axis=0)
            ref_emb = ref_emb / (np.linalg.norm(ref_emb) + 1e-8)

        # Prepare clean output folder
        if out_dir.exists():
            shutil.rmtree(out_dir)
        masks_dir = out_dir / "masks"
        meta_dir = out_dir / "_meta"
        out_dir.mkdir(parents=True, exist_ok=True)
        masks_dir.mkdir(parents=True, exist_ok=True)
        meta_dir.mkdir(parents=True, exist_ok=True)

        saved_records: List[dict] = []

        # Save all identity-consistent real photos + video frames first (aligned dfl_whole_face + xseg_3 mask)
        real_kept = 0
        real_photo_kept = 0
        real_video_kept = 0
        for idx, item in enumerate(analyzed, 1):
            sim = float(np.dot(item["emb"], ref_emb))
            if sim < max(0.35, min_identity - 0.1):
                continue
            real_kept += 1
            if item.get("from_video"):
                real_video_kept += 1
            else:
                real_photo_kept += 1
            stem = f"real_{real_kept:03d}"
            img_path = out_dir / f"{stem}.jpg"
            mask_path = masks_dir / f"{stem}.png"
            cv2.imwrite(str(img_path), item["aligned"], [cv2.IMWRITE_JPEG_QUALITY, 95])
            mk = item.get("mask") if item.get("mask") is not None else self.get_xseg_mask(item["aligned"])
            cv2.imwrite(str(mask_path), mk)
            saved_records.append(
                {
                    "file": img_path.name,
                    "kind": "real",
                    "from_video": bool(item.get("from_video")),
                    "source": item["source_name"],
                    "identity_sim": round(sim, 4),
                    "sharpness": round(item["sharpness"], 1),
                }
            )

        # Pick top frontal, high-resolution, sharp base faces for 3D feature volume synthesis
        hires_pool = [x for x in analyzed if min(x["bgr"].shape[:2]) >= 280]
        base_pool = hires_pool[: min(10, len(hires_pool))] if len(hires_pool) >= 2 else analyzed[: min(10, len(analyzed))]
        bases = sorted(
            base_pool,
            key=lambda x: (x["frontal_pen"] * 0.7) - min(x["sharpness"] / 400.0, 1.0) - min(min(x["bgr"].shape[:2]) / 600.0, 0.6),
        )[:max_bases]
        print(f"Audited real faces: {real_kept}/{len(analyzed)} kept ({real_photo_kept} photo + {real_video_kept} video). Extracting 3D canonical volumes from {len(bases)} base face(s)...")
        base_states = []
        for b in bases:
            st = self.extract_3d_state(b["bgr"], b["lm5"], b["lm68"])
            st["source_name"] = b["source_name"]
            base_states.append(st)
            print(f"  [3D Base] {b['source_name']} (base yaw={st['yaw']:+.1f}°, pitch={st['pitch']:+.1f}°)")

        # Stage 2: Render balanced 3D multi-angle schedule across base volumes
        schedule = build_pose_schedule(target_count, yaw_max=yaw_max, pitch_max=pitch_max, with_expressions=with_expressions)
        synth_kept = 0
        synth_rejected = 0

        pbar = tqdm(enumerate(schedule, 1), total=len(schedule), desc="3D angles", unit="angle", ascii=" =")
        for idx, pose in pbar:
            # Round-robin across the top base 3D volumes for natural texture & lighting diversity
            st = base_states[(idx - 1) % len(base_states)]
            rendered = self.render_3d_pose(st, pose)

            det = self.detect_primary_face(rendered, score_thresh=0.30)
            if det is None:
                synth_rejected += 1
                continue
            bbox, _ = det
            lm68 = self.detect_lm68(rendered, bbox)
            lm5 = lm68_to_lm5(lm68)
            emb = self.get_embedding(rendered, lm5)
            sim = float(np.dot(emb, ref_emb))
            if sim < min_identity:
                synth_rejected += 1
                continue

            aligned, _ = warp_by_lm5(rendered, lm5, "dfl_whole_face", (align_size, align_size))
            if lighting_aug:
                aligned = apply_lighting_jitter(aligned, idx)

            synth_kept += 1
            stem = f"synth_{synth_kept:03d}_y{int(round(pose.yaw)):+03d}_p{int(round(pose.pitch)):+03d}_{pose.tag}"
            img_path = out_dir / f"{stem}.jpg"
            mask_path = masks_dir / f"{stem}.png"
            cv2.imwrite(str(img_path), aligned, [cv2.IMWRITE_JPEG_QUALITY, 94])
            cv2.imwrite(str(mask_path), self.get_xseg_mask(aligned))
            saved_records.append(
                {
                    "file": img_path.name,
                    "kind": "synth_3d",
                    "source": st["source_name"],
                    "yaw": round(pose.yaw, 1),
                    "pitch": round(pose.pitch, 1),
                    "roll": round(pose.roll, 1),
                    "expr": pose.tag,
                    "identity_sim": round(sim, 4),
                }
            )
        pbar.close()

        # Build compact contact sheet inside _meta/ showcasing both real and evenly-sampled 3D angles
        real_recs = [r for r in saved_records if r["kind"] == "real"][:6]
        synth_recs = [r for r in saved_records if r["kind"] == "synth_3d"]
        if len(synth_recs) > 18:
            picks = np.linspace(0, len(synth_recs) - 1, 18).round().astype(int)
            synth_sample = [synth_recs[i] for i in picks]
        else:
            synth_sample = synth_recs
        sample_imgs = [out_dir / r["file"] for r in (real_recs + synth_sample)[:24]]
        if sample_imgs:
            cols = 6
            rows = max(1, math.ceil(len(sample_imgs) / cols))
            cell = 160
            sheet = np.zeros((rows * cell, cols * cell, 3), dtype=np.uint8)
            for i, sp in enumerate(sample_imgs):
                im = cv2.imread(str(sp))
                if im is None:
                    continue
                r, c = divmod(i, cols)
                sheet[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell] = cv2.resize(im, (cell, cell), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(meta_dir / "contact_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])

        avg_sim = float(np.mean([r["identity_sim"] for r in saved_records])) if saved_records else 0.0
        elapsed = round(time.time() - t0, 2)
        summary = {
            "name": name,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "elapsed_sec": elapsed,
            "total_saved": len(saved_records),
            "real_kept": real_kept,
            "real_photo_kept": real_photo_kept,
            "real_video_kept": real_video_kept,
            "video_sources": [v.name for v in valid_videos],
            "synth_kept": synth_kept,
            "synth_rejected": synth_rejected,
            "avg_identity_sim": round(avg_sim, 4),
            "align_template": "dfl_whole_face",
            "align_size": align_size,
            "yaw_max": yaw_max,
            "pitch_max": pitch_max,
            "expressions": with_expressions,
            "lighting_aug": lighting_aug,
            "items": saved_records,
        }
        (meta_dir / "pack_meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print(f"\nDONE in {elapsed:.1f}s -> {out_dir}")
        print(f"Saved: {len(saved_records)} aligned 512x512 images ({real_kept} real + {synth_kept} 3D-synthesized, {synth_rejected} drifted angles filtered out)")
        print(f"Mean ArcFace identity similarity: {avg_sim:.3f} | xseg_3 masks saved in {masks_dir}")
        return summary
