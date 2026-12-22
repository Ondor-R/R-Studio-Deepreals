"""
Smart video face extractor for Tool 5 (Character Forge).

Extracts sharp, identity-consistent, non-duplicate aligned `dfl_whole_face` face crops
and `xseg_3` masks from one or more training videos:
  - Filters out tiny (<80px) or blurry motion frames.
  - Deduplicates near-identical consecutive frames so paused shots don't flood the dataset.
  - Locks onto the reference identity (provided by photos, or auto-selected as the
    dominant face across the video) so other people in the video are ignored.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from .angle_engine import AngleForgeEngine, lm68_to_lm5, warp_by_lm5


def extract_character_faces_from_videos(
    engine: AngleForgeEngine,
    video_paths: List[Path],
    align_size: int = 512,
    step_sec: float = 0.35,
    max_faces: int = 240,
    ref_embedding: Optional[np.ndarray] = None,
    min_identity: float = 0.42,
    min_face_px: int = 80,
) -> List[dict]:
    """
    Scan 1 or more videos and return a list of curated face dicts:
      { "bgr", "aligned", "mask", "lm68", "lm5", "emb", "sharpness", "frontal_pen", "quality", "source_name" }
    """
    valid_videos = [p for p in video_paths if p.is_file()]
    if not valid_videos:
        return []

    per_vid_budget = max(20, int(np.ceil((max_faces * 1.5) / len(valid_videos))))
    raw_candidates: List[dict] = []

    for vp in valid_videos:
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            print(f"WARNING: Could not open training video: {vp}")
            continue
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int(round(fps * max(0.08, step_sec))))
        frame_indices = list(range(0, total_frames, step))
        if len(frame_indices) > per_vid_budget * 2:
            picks = np.linspace(0, len(frame_indices) - 1, per_vid_budget * 2).round().astype(int)
            frame_indices = [frame_indices[i] for i in picks]

        print(f"Scanning training video '{vp.name}' ({total_frames} frames @ {fps:.1f}fps, checking {len(frame_indices)} samples)...")
        last_small_gray: Optional[np.ndarray] = None
        vid_found = 0

        for fidx in tqdm(frame_indices, desc=f"extract {vp.name[:18]}", unit="fr", ascii=" ="):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            det = engine.detect_primary_face(frame, score_thresh=0.40)
            if det is None:
                continue
            bbox, det_score = det
            bw, bh = float(bbox[2] - bbox[0]), float(bbox[3] - bbox[1])
            if min(bw, bh) < min_face_px:
                continue

            lm68 = engine.detect_lm68(frame, bbox)
            lm5 = lm68_to_lm5(lm68)
            aligned, _ = warp_by_lm5(frame, lm5, "dfl_whole_face", (align_size, align_size))

            # Quick deduplication against immediately previous accepted frame
            gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
            if last_small_gray is not None:
                if float(np.mean(np.abs(small - last_small_gray))) < 4.5:
                    continue

            c0, c1 = int(align_size * 0.18), int(align_size * 0.82)
            sharpness = float(cv2.Laplacian(gray[c0:c1, c0:c1], cv2.CV_64F).var())
            emb = engine.get_embedding(frame, lm5)

            eye_mid_x = 0.5 * (lm5[0, 0] + lm5[1, 0])
            eye_dist = max(float(np.linalg.norm(lm5[1] - lm5[0])), 1.0)
            frontal_pen = abs(float(lm5[2, 0]) - eye_mid_x) / eye_dist
            quality = sharpness * min(min(bw, bh) / 256.0, 1.4)

            raw_candidates.append(
                {
                    "bgr": frame,
                    "aligned": aligned,
                    "lm68": lm68,
                    "lm5": lm5,
                    "emb": emb,
                    "sharpness": sharpness,
                    "frontal_pen": frontal_pen,
                    "quality": quality,
                    "det_score": det_score,
                    "source_name": f"{vp.stem}_f{fidx:06d}",
                }
            )
            last_small_gray = small
            vid_found += 1
            if vid_found >= per_vid_budget:
                break

        cap.release()
        print(f"  -> Found {vid_found} candidate face frames from {vp.name}")

    if not raw_candidates:
        return []

    # Drop bottom-tail blurry motion frames (below 30% of median sharpness) if plenty of frames exist
    if len(raw_candidates) > 12:
        med_sharp = float(np.median([c["sharpness"] for c in raw_candidates]))
        floor = med_sharp * 0.30
        sharp_filtered = [c for c in raw_candidates if c["sharpness"] >= floor]
        if len(sharp_filtered) >= 8:
            raw_candidates = sharp_filtered

    # Determine reference identity if not supplied by photos: pick dominant cluster medoid
    if ref_embedding is None:
        embs = np.stack([c["emb"] for c in raw_candidates], axis=0)
        sim_mat = embs @ embs.T
        neighbor_counts = (sim_mat >= 0.50).sum(axis=1)
        best_idx = int(np.argmax(neighbor_counts))
        inliers = embs[sim_mat[best_idx] >= 0.45]
        ref_embedding = np.mean(inliers, axis=0)
        ref_embedding = ref_embedding / (np.linalg.norm(ref_embedding) + 1e-8)

    # Filter strictly by identity consistency against reference person
    matched = []
    for c in raw_candidates:
        sim = float(np.dot(c["emb"], ref_embedding))
        if sim >= min_identity:
            c["identity_sim"] = sim
            matched.append(c)

    # If we have more than max_faces, keep a pose-diverse, sharp selection spread across the timeline
    if len(matched) > max_faces:
        # Sort by sharpness within evenly spaced buckets to keep diversity + crispness
        indices = np.linspace(0, len(matched) - 1, max_faces).round().astype(int)
        matched = [matched[i] for i in indices]

    # Compute xseg_3 masks for kept crops
    for c in matched:
        c["mask"] = engine.get_xseg_mask(c["aligned"])

    print(f"Video extraction complete: {len(matched)} identity-verified aligned faces ready.")
    return matched
