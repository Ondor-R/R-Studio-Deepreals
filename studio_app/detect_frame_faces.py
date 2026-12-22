#!/usr/bin/env python3
"""
Helper script (executed via Tool 3's ONNX GPU venv) to extract a frame from a video
and detect all faces sorted large-small — matching FaceFusion's `face_selector_order = large-small`
so Subject #0 == --ref-position 0.

Supports --auto-find: if the requested frame has 0 faces, automatically scans forward
to locate the first frame containing a clear face so users never accidentally run
reference-mode swaps against a blank/intro frame.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List, Tuple

TOOL3_ROOT = Path(__file__).resolve().parent.parent / "video_fx_tool"
MODELS_DIR = TOOL3_ROOT / "models"


def preload_cuda_dlls() -> None:
    nvidia_root = TOOL3_ROOT / ".venv" / "Lib" / "site-packages" / "nvidia"
    if not nvidia_root.is_dir():
        return
    dll_dirs = sorted({str(dll.parent) for dll in nvidia_root.rglob("*.dll")})
    for d in dll_dirs:
        try:
            os.add_dll_directory(d)
        except Exception:
            pass
    if dll_dirs:
        os.environ["PATH"] = os.pathsep.join(dll_dirs) + os.pathsep + os.environ.get("PATH", "")


def detect_in_frame(sess, frame, score_thresh: float) -> List[Tuple[int, int, int, int, float]]:
    import cv2
    import numpy as np

    fh, fw = frame.shape[:2]
    det_size = 640
    scale = min(det_size / fw, det_size / fh)
    tw, th = max(1, int(round(fw * scale))), max(1, int(round(fh * scale)))
    resized = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((det_size, det_size, 3), dtype=np.float32)
    canvas[:th, :tw, :] = resized
    inp = np.expand_dims(canvas.transpose(2, 0, 1), axis=0) / 255.0

    det = sess.run(None, {"input": inp})[0]
    det = np.squeeze(det).T
    boxes_raw, scores_raw, _ = np.split(det, [4, 5], axis=1)
    keep = np.where(scores_raw.ravel() > score_thresh)[0]
    if len(keep) == 0:
        return []

    ratio_w, ratio_h = fw / tw, fh / th
    boxes_k = boxes_raw[keep]
    scores_k = scores_raw[keep].ravel()
    xyxy = np.stack(
        [
            (boxes_k[:, 0] - boxes_k[:, 2] / 2) * ratio_w,
            (boxes_k[:, 1] - boxes_k[:, 3] / 2) * ratio_h,
            (boxes_k[:, 0] + boxes_k[:, 2] / 2) * ratio_w,
            (boxes_k[:, 1] + boxes_k[:, 3] / 2) * ratio_h,
        ],
        axis=1,
    )
    nms_boxes = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in xyxy]
    idxs = cv2.dnn.NMSBoxes(nms_boxes, scores_k.tolist(), score_thresh, 0.4)
    if len(idxs) == 0:
        return []

    idxs = np.array(idxs).ravel()
    sorted_idxs = sorted(
        idxs,
        key=lambda i: (xyxy[i, 2] - xyxy[i, 0]) * (xyxy[i, 3] - xyxy[i, 1]),
        reverse=True,
    )
    results: List[Tuple[int, int, int, int, float]] = []
    for i in sorted_idxs:
        x1, y1, x2, y2 = [int(round(v)) for v in np.clip(xyxy[i], [0, 0, 0, 0], [fw - 1, fh - 1, fw - 1, fh - 1])]
        results.append((x1, y1, x2, y2, round(float(scores_k[i]), 3)))
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--score", type=float, default=0.35)
    parser.add_argument("--auto-find", action="store_true", help="If requested frame has 0 faces, scan forward for first clear face frame")
    args = parser.parse_args()

    preload_cuda_dlls()
    import cv2
    import onnxruntime as ort

    ort.set_default_logger_severity(3)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(json.dumps({"error": f"Could not open video: {args.video}"}))
        return 1

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    sess = ort.InferenceSession(
        str(MODELS_DIR / "yoloface_8n.onnx"),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )

    target_frame = max(0, min(args.frame, max(total_frames - 1, 0)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        print(json.dumps({"error": f"Failed to read frame {target_frame}"}))
        return 1

    detected = detect_in_frame(sess, frame, args.score)
    auto_found = False

    if not detected and args.auto_find and total_frames > 1:
        step = max(5, int(round(fps * 0.5)))  # scan every ~0.5 seconds
        candidates = list(range(step, total_frames, step))
        if len(candidates) > 120:
            stride = max(1, len(candidates) // 120)
            candidates = candidates[::stride]
        for cand_idx in candidates:
            cap.set(cv2.CAP_PROP_POS_FRAMES, cand_idx)
            cok, cframe = cap.read()
            if not cok or cframe is None:
                continue
            cand_det = detect_in_frame(sess, cframe, max(args.score, 0.45))
            if cand_det:
                target_frame = cand_idx
                frame = cframe
                detected = cand_det
                auto_found = True
                break

    cap.release()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fh, fw = frame.shape[:2]

    faces = []
    if detected:
        annotated = frame.copy()
        for pos, (x1, y1, x2, y2, sc) in enumerate(detected):
            bw, bh = max(1, x2 - x1), max(1, y2 - y1)
            pad = int(max(bw, bh) * 0.25)
            cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
            cx2, cy2 = min(fw, x2 + pad), min(fh, y2 + pad)
            crop = frame[cy1:cy2, cx1:cx2]
            thumb_name = f"face_{pos}.jpg"
            if crop.size > 0:
                cv2.imwrite(str(out_dir / thumb_name), cv2.resize(crop, (192, 192), interpolation=cv2.INTER_AREA))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 246, 0), 2)
            cv2.putText(
                annotated,
                f"#{pos}",
                (x1 + 4, max(22, y1 + 22)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 246, 0),
                2,
                cv2.LINE_AA,
            )
            faces.append(
                {
                    "position": pos,
                    "score": sc,
                    "bbox": [x1, y1, x2, y2],
                    "thumb": str(out_dir / thumb_name),
                }
            )
        cv2.imwrite(str(out_dir / "preview.jpg"), annotated)
    else:
        cv2.imwrite(str(out_dir / "preview.jpg"), frame)

    result = {
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "total_frames": total_frames,
        "frame_number": target_frame,
        "auto_found": auto_found,
        "preview": str(out_dir / "preview.jpg"),
        "faces": faces,
    }
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
