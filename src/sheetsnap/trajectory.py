"""Cursor-trajectory scene segmentation with per-scene barline accumulation
and measure-aligned snapshot cropping.

The cursor advances rightward within a static screen and jumps backward
when the screen content changes. A backward jump = scene boundary; the
underlying sheet is constant within a scene. Per frame we ALSO probe for
barlines in the cursor's staff y-band (see `barlines.find_local_barlines`),
accumulate them per scene, and crop each snapshot to "leftmost visible
barline → rightmost barline cursor crossed" so consecutive snapshots
contain only complete measures and don't overlap pixel-wise.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .barlines import GrandStaffRow, find_barlines_in_snapshot, find_grand_staff_rows
from .config import Roi
from .cursor import CursorCalibration, Cursor, detect_cursor
from .frames import MANIFEST_NAME, sample_window


BARLINES_SIDECAR = "barlines.json"


@dataclass
class _Sample:
    t: float
    cur: Cursor
    img: np.ndarray


@dataclass
class Scene:
    idx: int
    t_start: float
    t_end: float
    snapshot_t: float
    snapshot: np.ndarray = field(repr=False)
    x_start: int
    x_end: int
    n_samples: int
    grand_staves: list[GrandStaffRow] = field(default_factory=list)
    # cursor_track: (t, cursor.x, gs_idx) per detected frame.
    # gs_idx is the index into grand_staves; None if cursor.y not on any row.
    cursor_track: list[tuple[float, int, int | None]] = field(default_factory=list)
    # Legacy crop window (for backwards-compat with emit_snapshots).
    barlines_x: list[int] = field(default_factory=list)
    crop_x0: int = 0
    crop_x1: int = 0


def _merge_barlines(existing: list[int], new: list[int], nms_radius: int) -> list[int]:
    """Deprecated helper, kept for backwards-compat. New code uses
    `find_barlines_in_snapshot` once per scene."""
    out = list(existing)
    for x in new:
        if any(abs(x - e) <= nms_radius for e in out):
            continue
        out.append(x)
    out.sort()
    return out


def analyze_trajectory(
    video_path: Path,
    roi: Roi,
    calib: CursorCalibration,
    *,
    sample_sec: float = 240.0,
    fps: float = 4.0,
    backjump_px: int = 80,
    scene_settle_frames: int = 1,
    min_scene_samples: int = 3,
    barline_search_radius_px: int = 150,
) -> list[Scene]:
    frames = sample_window(video_path, roi, t0=0.0, t1=sample_sec, fps=fps)
    samples: list[_Sample] = []
    for tf in frames:
        cur = detect_cursor(tf.img, calibration=calib)
        if cur is None:
            continue
        samples.append(_Sample(t=tf.t, cur=cur, img=tf.img))

    if not samples:
        return []

    # Walk samples, opening a new scene after every large backward jump.
    scene_buckets: list[list[_Sample]] = [[samples[0]]]
    skip_remaining = 0
    for i in range(1, len(samples)):
        prev = samples[i - 1]
        cur = samples[i]
        if skip_remaining > 0:
            skip_remaining -= 1
            scene_buckets[-1].append(cur)
            continue
        if cur.cur.x - prev.cur.x <= -backjump_px:
            scene_buckets.append([])
            skip_remaining = scene_settle_frames
            if skip_remaining == 0:
                scene_buckets[-1].append(cur)
            else:
                skip_remaining -= 1
        else:
            scene_buckets[-1].append(cur)

    scenes: list[Scene] = []
    for bucket in scene_buckets:
        if len(bucket) < min_scene_samples:
            continue

        rep = max(bucket, key=lambda s: s.cur.x)

        # Per-row grand staff detection on the snapshot.
        grand_staves = find_grand_staff_rows(rep.img)

        # Legacy aggregate barlines + s_top/s_bot for emit_snapshots compat.
        barlines_x_legacy: list[int] = sorted(
            {x for gs in grand_staves for x in gs.barlines_x}
        )

        first_x = bucket[0].cur.x
        cursor_max_x = max(s.cur.x for s in bucket)
        cursor_w_med = int(np.median([s.cur.w for s in bucket]))
        half_w = max(1, cursor_w_med // 2)

        roi_w = bucket[0].img.shape[1]
        crossed = [bx for bx in barlines_x_legacy if bx <= cursor_max_x + half_w]
        left_candidates = [bx for bx in barlines_x_legacy if bx <= first_x]
        crop_x0 = max(left_candidates) if left_candidates else 0
        crop_x1 = max(crossed) if crossed else roi_w
        crop_x0 = max(0, min(crop_x0, roi_w - 1))
        crop_x1 = max(crop_x0 + 1, min(crop_x1, roi_w))

        # Route each frame's cursor.y to a grand staff index.
        cursor_track: list[tuple[float, int, int | None]] = []
        for s in bucket:
            cy = (s.cur.y0 + s.cur.y1) // 2
            gs_idx: int | None = None
            for i, gs in enumerate(grand_staves):
                if gs.y_top <= cy <= gs.y_bot:
                    gs_idx = i
                    break
            cursor_track.append((s.t, s.cur.x, gs_idx))

        scenes.append(Scene(
            idx=len(scenes) + 1,
            t_start=bucket[0].t,
            t_end=bucket[-1].t,
            snapshot_t=rep.t,
            snapshot=rep.img,
            x_start=bucket[0].cur.x,
            x_end=bucket[-1].cur.x,
            n_samples=len(bucket),
            grand_staves=grand_staves,
            cursor_track=cursor_track,
            barlines_x=barlines_x_legacy,
            crop_x0=crop_x0,
            crop_x1=crop_x1,
        ))
    return scenes


def emit_snapshots(scenes: list[Scene], out_dir: Path) -> list[tuple[Path, float]]:
    """Write measure-aligned page_NNNN.png + manifest.json (timestamps) +
    barlines.json (per-page crop window & barline x's in crop coords).

    `manifest.json` keeps the flat {name: t} format consumed by
    frames.load_manifest. `barlines.json` is the richer sidecar."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("page_*.png"):
        old.unlink()
    for sidecar in (MANIFEST_NAME, BARLINES_SIDECAR):
        f = out_dir / sidecar
        if f.exists():
            f.unlink()

    out: list[tuple[Path, float]] = []
    manifest: dict[str, float] = {}
    sidecar: dict[str, dict] = {}
    for s in scenes:
        name = f"page_{s.idx:04d}.png"
        p = out_dir / name
        crop = s.snapshot[:, s.crop_x0:s.crop_x1]
        cv2.imwrite(str(p), crop)
        manifest[name] = round(s.snapshot_t, 3)
        # barline x in crop-local coords (subtract crop_x0)
        bx_in_crop = [int(x - s.crop_x0) for x in s.barlines_x
                      if s.crop_x0 <= x <= s.crop_x1]
        sidecar[name] = {
            "crop_x0": int(s.crop_x0),
            "crop_x1": int(s.crop_x1),
            "barlines_x_in_crop": bx_in_crop,
        }
        out.append((p, s.snapshot_t))
    (out_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2))
    (out_dir / BARLINES_SIDECAR).write_text(json.dumps(sidecar, indent=2))
    return out
