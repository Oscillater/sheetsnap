"""Per-frame playback-cursor detection, with optional video-level
calibration to suppress static UI confounders (titles, clef symbols,
key-signature flats, watermarks) that share the cursor's HSV signature.

The cursor is the only colored, MOVING element on the sheet. A single
frame cannot distinguish it from a same-colored static label, so we
calibrate against ~20 s of frames first: any cyan cluster that doesn't
move is UI, not cursor, and gets excluded.

Caller still owns the sheet ROI — the piano keyboard below the sheet is
not the detector's problem.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import Roi
from .frames import sample_window


@dataclass
class Cursor:
    x: int          # center x of the bar (ROI coords)
    y0: int
    y1: int
    w: int
    score: float    # 0..1


@dataclass
class _Cand:
    cx: float
    cy: float
    x0: int
    y0: int
    x1: int
    y1: int
    w: int
    h: int
    area: int


@dataclass
class CursorCalibration:
    exclude_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    cursor_h_med: int = 0
    cursor_w_med: int = 0
    n_frames_used: int = 0
    n_static_clusters: int = 0


# HSV cursor mask — same formula as frames._binarize (kept duplicated to
# keep this module independently auditable).
_H_LO, _H_HI = 90, 140
_S_LO, _S_HI = 10, 100
_V_LO = 170

# Shape gates: at least as tall as wide, big enough to not be a notehead.
_MIN_H_PX = 14
_MIN_AREA = 25
_MIN_ASPECT = 0.8
_EDGE_MARGIN = 2

_OPEN_KERNEL_H = 6


def _cursor_mask(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    m = (
        (h >= _H_LO) & (h <= _H_HI)
        & (s > _S_LO) & (s < _S_HI)
        & (v > _V_LO)
    )
    return (m.astype(np.uint8)) * 255


def _candidates(roi_bgr: np.ndarray) -> list[_Cand]:
    if roi_bgr is None or roi_bgr.size == 0:
        return []
    roi_h, roi_w = roi_bgr.shape[:2]
    mask = _cursor_mask(roi_bgr)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, _OPEN_KERNEL_H))
    bars = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    n, _labels, stats, centroids = cv2.connectedComponentsWithStats(bars, connectivity=8)
    out: list[_Cand] = []
    for i in range(1, n):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if h < _MIN_H_PX or w <= 0 or area < _MIN_AREA:
            continue
        if h / w < _MIN_ASPECT:
            continue
        if x <= _EDGE_MARGIN or x + w >= roi_w - _EDGE_MARGIN:
            continue
        out.append(_Cand(
            cx=float(centroids[i, 0]), cy=float(centroids[i, 1]),
            x0=x, y0=y, x1=x + w, y1=y + h,
            w=w, h=h, area=area,
        ))
    return out


def _overlaps(c: _Cand, box: tuple[int, int, int, int]) -> bool:
    bx0, by0, bx1, by1 = box
    return not (c.x1 <= bx0 or c.x0 >= bx1 or c.y1 <= by0 or c.y0 >= by1)


def detect_cursor(
    roi_bgr: np.ndarray,
    calibration: CursorCalibration | None = None,
) -> Cursor | None:
    cands = _candidates(roi_bgr)
    if calibration is not None and calibration.exclude_boxes:
        cands = [c for c in cands
                 if not any(_overlaps(c, b) for b in calibration.exclude_boxes)]
    if not cands:
        return None
    cands.sort(key=lambda c: -c.area)
    best = cands[0]
    med = float(np.median([c.area for c in cands]))
    score = float(min(1.0, best.area / med)) if med > 0 else 0.0
    return Cursor(
        x=int(round(best.cx)),
        y0=best.y0, y1=best.y1,
        w=best.w, score=score,
    )


# ---------------------------------------------------------------------------
# Video-level calibration
# ---------------------------------------------------------------------------

def calibrate(
    video_path: Path,
    roi: Roi,
    sample_sec: float = 60.0,
    fps: float = 4.0,
    static_x_std_px: float = 8.0,
    static_present_frac: float = 0.5,
) -> CursorCalibration:
    """Sample ~sample_sec of frames, cluster cyan candidates across frames,
    and return bounding boxes of clusters whose centroid never moves
    (= static UI: titles, clef symbols, key signatures, watermarks).

    Discrimination: static UI is present in MOST sampled frames (high
    present_frac) AND has near-zero x movement. A cursor sitting briefly
    at one position in a discrete-scroll video appears in only a small
    fraction of frames and so doesn't qualify."""
    frames = sample_window(video_path, roi, t0=0.0, t1=sample_sec, fps=fps)
    n = len(frames)
    if n == 0:
        return CursorCalibration()

    # Each cluster: list of _Cand from distinct frames.
    clusters: list[list[_Cand]] = []
    cluster_frame_idx: list[set[int]] = []
    cluster_centroid: list[tuple[float, float]] = []  # running mean (cx, cy)

    for fi, tf in enumerate(frames):
        for cand in _candidates(tf.img):
            # Greedy: assign to nearest existing cluster within merge radius.
            best_k = -1
            best_d = 1e18
            radius = max(8.0, cand.w / 2.0)
            for k, (mcx, mcy) in enumerate(cluster_centroid):
                d = ((cand.cx - mcx) ** 2 + (cand.cy - mcy) ** 2) ** 0.5
                if d < best_d:
                    best_d = d
                    best_k = k
            if best_k >= 0 and best_d <= radius:
                clusters[best_k].append(cand)
                cluster_frame_idx[best_k].add(fi)
                # Update running mean of cluster centroid.
                members = clusters[best_k]
                mx = sum(c.cx for c in members) / len(members)
                my = sum(c.cy for c in members) / len(members)
                cluster_centroid[best_k] = (mx, my)
            else:
                clusters.append([cand])
                cluster_frame_idx.append({fi})
                cluster_centroid.append((cand.cx, cand.cy))

    # Decide static vs moving for each cluster.
    # Static UI: present in MOST sampled frames AND near-zero x movement.
    # Moving cursor (even when discrete-stepping): present in only a small
    # fraction of frames at any given x, because it advances to a new x.
    exclude_boxes: list[tuple[int, int, int, int]] = []
    moving_members: list[_Cand] = []
    for members, frames_seen in zip(clusters, cluster_frame_idx):
        present_frac = len(frames_seen) / n
        if present_frac < static_present_frac:
            moving_members.extend(members)
            continue
        xs = np.array([c.cx for c in members], dtype=np.float32)
        x_std = float(xs.std())
        if x_std <= static_x_std_px:
            x0 = max(0, min(c.x0 for c in members) - 2)
            y0 = max(0, min(c.y0 for c in members) - 2)
            x1 = max(c.x1 for c in members) + 2
            y1 = max(c.y1 for c in members) + 2
            exclude_boxes.append((x0, y0, x1, y1))
        else:
            moving_members.extend(members)

    if moving_members:
        cursor_w_med = int(np.median([c.w for c in moving_members]))
        cursor_h_med = int(np.median([c.h for c in moving_members]))
    else:
        cursor_w_med = cursor_h_med = 0

    return CursorCalibration(
        exclude_boxes=exclude_boxes,
        cursor_h_med=cursor_h_med,
        cursor_w_med=cursor_w_med,
        n_frames_used=n,
        n_static_clusters=len(exclude_boxes),
    )
