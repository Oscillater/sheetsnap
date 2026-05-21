"""Build a measure sequence from cursor trajectory + per-row grand staves.

Each scene's snapshot can have multiple grand staff rows (treble+bass
systems stacked vertically). Cursor.y at each frame identifies which row
cursor is currently on (`gs_idx`). Within that row, cursor.x maps to a
barline interval = the measure currently being played.

A measure is emitted whenever cursor LEAVES an interval — either by
advancing to a new barline (same row) or by moving to a different row
within the same scene (cross-row in multi-system snapshots). Cross-scene
emit is gated by phash to skip scroll-overlap duplicates.

Repeats (cursor revisits earlier measures) emit normally — by design,
sequence preserves performance order.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image

from .barlines import GrandStaffRow
from .cursor import _cursor_mask
from .trajectory import Scene


DEFAULT_PHASH_HASH_SIZE = 16
DEFAULT_SCROLL_OVERLAP_HAMMING = 30
DEFAULT_CANONICAL_W = 256
DEFAULT_CANONICAL_H = 96


@dataclass
class Measure:
    idx: int
    image: np.ndarray = field(repr=False)
    t_emit: float
    scene_idx: int
    gs_idx: int                            # which grand staff row in scene
    interval_idx: int                      # which barline interval in that row
    phash: imagehash.ImageHash | None = None


def which_interval(x: int, barlines_x: list[int]) -> int | None:
    """Return K such that barlines_x[K] <= x < barlines_x[K+1].
    None if x is outside the bounded region or barlines_x has < 2 entries."""
    if len(barlines_x) < 2:
        return None
    if x < barlines_x[0] or x >= barlines_x[-1]:
        return None
    for k in range(len(barlines_x) - 1):
        if barlines_x[k] <= x < barlines_x[k + 1]:
            return k
    return None


def _crop_measure(scene: Scene, gs_idx: int, k: int) -> np.ndarray:
    """Crop the K-th interval out of the gs_idx-th grand staff row.
    Pads y by 50% of staff height to include ledger lines / dots / accidentals."""
    gs = scene.grand_staves[gs_idx]
    x0 = gs.barlines_x[k]
    x1 = gs.barlines_x[k + 1]
    h = scene.snapshot.shape[0]
    staff_h = max(1, gs.y_bot - gs.y_top)
    pad = staff_h // 2
    y0 = max(0, gs.y_top - pad)
    y1 = min(h, gs.y_bot + pad)
    crop = scene.snapshot[y0:y1, x0:x1].copy()
    cmask = _cursor_mask(crop)
    crop[cmask > 0] = 255
    return crop


def _phash_canonical(
    img: np.ndarray,
    *,
    canonical_w: int = DEFAULT_CANONICAL_W,
    canonical_h: int = DEFAULT_CANONICAL_H,
    hash_size: int = DEFAULT_PHASH_HASH_SIZE,
) -> imagehash.ImageHash:
    if img.size == 0:
        canvas = np.full((canonical_h, canonical_w, 3), 255, dtype=np.uint8)
    else:
        canvas = cv2.resize(img, (canonical_w, canonical_h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    return imagehash.phash(Image.fromarray(gray), hash_size=hash_size)


def _emit(scene: Scene, scene_i: int, gs_idx: int, k: int, t_emit: float,
          canonical_w: int, canonical_h: int, hash_size: int,
          sequence: list[Measure]) -> imagehash.ImageHash | None:
    gs = scene.grand_staves[gs_idx]
    if not (0 <= k < len(gs.barlines_x) - 1):
        return None
    img = _crop_measure(scene, gs_idx, k)
    ph = _phash_canonical(img, canonical_w=canonical_w,
                          canonical_h=canonical_h, hash_size=hash_size)
    sequence.append(Measure(
        idx=0, image=img, t_emit=t_emit,
        scene_idx=scene_i, gs_idx=gs_idx, interval_idx=k, phash=ph,
    ))
    return ph


def emit_measure_sequence(
    scenes: list[Scene],
    *,
    scroll_overlap_hamming: int = DEFAULT_SCROLL_OVERLAP_HAMMING,
    canonical_w: int = DEFAULT_CANONICAL_W,
    canonical_h: int = DEFAULT_CANONICAL_H,
    hash_size: int = DEFAULT_PHASH_HASH_SIZE,
) -> list[Measure]:
    """Walk scenes in time order, emit a measure each time cursor leaves
    an interval (or moves to a different grand staff row, or scene ends)."""
    sequence: list[Measure] = []
    last_emitted_phash: imagehash.ImageHash | None = None

    for scene_i, scene in enumerate(scenes):
        if not scene.grand_staves or not scene.cursor_track:
            continue

        prev_gs: int | None = None
        prev_interval: int | None = None

        for t, x, gs_idx in scene.cursor_track:
            if gs_idx is None:
                continue
            gs = scene.grand_staves[gs_idx]
            interval = which_interval(x, gs.barlines_x)
            if interval is None:
                continue

            if prev_gs is None:
                # Back-fill leading intervals 0..interval-1.
                # Done unconditionally for scene 0, and for later scenes
                # only when the scene boundary is a JUMP (not a scroll
                # overlap with the previous scene).
                should_back_fill = False
                if scene_i == 0:
                    should_back_fill = True
                elif last_emitted_phash is not None and interval > 0:
                    first_img = _crop_measure(scene, gs_idx, 0)
                    first_ph = _phash_canonical(first_img,
                                                canonical_w=canonical_w,
                                                canonical_h=canonical_h,
                                                hash_size=hash_size)
                    if last_emitted_phash - first_ph > scroll_overlap_hamming:
                        should_back_fill = True
                if should_back_fill:
                    for k_back in range(0, interval):
                        ph_back = _emit(scene, scene_i, gs_idx, k_back,
                                        scene.t_start, canonical_w,
                                        canonical_h, hash_size, sequence)
                        if ph_back is not None:
                            last_emitted_phash = ph_back
                prev_gs, prev_interval = gs_idx, interval
                continue

            if gs_idx != prev_gs:
                ph = _emit(scene, scene_i, prev_gs, prev_interval, t,
                           canonical_w, canonical_h, hash_size, sequence)
                if ph is not None:
                    last_emitted_phash = ph
                prev_gs, prev_interval = gs_idx, interval
            elif interval != prev_interval:
                if abs(interval - prev_interval) > 1:
                    step = 1 if interval > prev_interval else -1
                    k = prev_interval
                    while k != interval:
                        ph = _emit(scene, scene_i, prev_gs, k, t,
                                   canonical_w, canonical_h, hash_size, sequence)
                        if ph is not None:
                            last_emitted_phash = ph
                        k += step
                else:
                    ph = _emit(scene, scene_i, prev_gs, prev_interval, t,
                               canonical_w, canonical_h, hash_size, sequence)
                    if ph is not None:
                        last_emitted_phash = ph
                prev_interval = interval

        # End of scene handling.
        if prev_gs is None or prev_interval is None:
            continue
        gs = scene.grand_staves[prev_gs]
        if not (0 <= prev_interval < len(gs.barlines_x) - 1):
            continue
        last_img = _crop_measure(scene, prev_gs, prev_interval)
        last_ph = _phash_canonical(last_img, canonical_w=canonical_w,
                                    canonical_h=canonical_h, hash_size=hash_size)

        # Scroll-overlap check vs next scene's first cursor-active measure.
        is_scroll_overlap = False
        if scene_i + 1 < len(scenes):
            next_scene = scenes[scene_i + 1]
            if next_scene.grand_staves and next_scene.cursor_track:
                # Find next scene's first (gs_idx, interval) that's not None.
                for nt, nx, n_gs_idx in next_scene.cursor_track:
                    if n_gs_idx is None:
                        continue
                    n_gs = next_scene.grand_staves[n_gs_idx]
                    n_interval = which_interval(nx, n_gs.barlines_x)
                    if n_interval is None:
                        continue
                    if 0 <= n_interval < len(n_gs.barlines_x) - 1:
                        next_img = _crop_measure(next_scene, n_gs_idx, n_interval)
                        next_ph = _phash_canonical(next_img, canonical_w=canonical_w,
                                                    canonical_h=canonical_h, hash_size=hash_size)
                        if last_ph - next_ph <= scroll_overlap_hamming:
                            is_scroll_overlap = True
                    break

        if not is_scroll_overlap:
            sequence.append(Measure(
                idx=0, image=last_img, t_emit=scene.t_end,
                scene_idx=scene_i, gs_idx=prev_gs, interval_idx=prev_interval,
                phash=last_ph,
            ))
            last_emitted_phash = last_ph

    sequence.sort(key=lambda m: m.t_emit)
    for i, m in enumerate(sequence):
        m.idx = i + 1
    return sequence


def save_measures(measures: list[Measure], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("measure_*.png"):
        old.unlink()
    seq_path = out_dir / "sequence.json"
    if seq_path.exists():
        seq_path.unlink()

    records: list[dict] = []
    for m in measures:
        name = f"measure_{m.idx:04d}.png"
        cv2.imwrite(str(out_dir / name), m.image)
        records.append({
            "idx": m.idx,
            "name": name,
            "t_emit": round(m.t_emit, 3),
            "scene_idx": m.scene_idx,
            "gs_idx": m.gs_idx,
            "interval_idx": m.interval_idx,
            "phash": str(m.phash) if m.phash is not None else "",
        })
    seq_path.write_text(json.dumps(records, indent=2))
    return seq_path
