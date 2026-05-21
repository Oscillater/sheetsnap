"""Slit-scan capture for scrolling-score videos.

Why this exists: when the sheet area scrolls horizontally (right→left in
Synthesia-style videos), every frame's ROI shows different pixels even
though the music underneath is the same. The page/system-level dedup used
by `extract_pages` can't see that, so it gives nothing useful.

Slit-scan reconstructs the panorama: each frame's *new* pixels (the ones
that just entered from the right edge as the music scrolled left) get
appended to a rolling buffer; when the buffer reaches one system's width
we emit it as a slice. The output looks like what
`systems.extract_system_images` would produce on a static page, so the
rest of the pipeline (dedup, OMR, compose_pdf) doesn't need to know how
the slices were captured.

Right→left is the only scroll direction implemented for now — it's by far
the most common.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from loguru import logger

from .config import Roi
from .frames import _looks_like_sheet


@dataclass
class ScrollConfig:
    sample_fps: float = 12.0
    target_system_w: int = 1036    # emit a slice when buffer hits this many px
    max_delta_px: float = 60.0     # frames with delta beyond this are dropped (scene cut)
    min_delta_px: float = 0.5      # below this we treat scroll as stalled


def track_scroll(prev: np.ndarray, curr: np.ndarray) -> float:
    """Return horizontal pixel shift from prev → curr in the scroll direction.

    Positive return = content moved LEFT (new pixels entered from the right),
    i.e. the right→left scroll case. cv2.phaseCorrelate gives sub-pixel
    accuracy via FFT cross-correlation — fast and robust to the cursor
    highlight that stays in roughly the same screen position frame-to-frame.
    """
    g_prev = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g_curr = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    (dx, _dy), _resp = cv2.phaseCorrelate(g_prev, g_curr)
    # phaseCorrelate returns the shift that maps prev → curr. If content
    # scrolls right→left, dx is negative; we return its magnitude as
    # "pixels of new content that arrived from the right edge".
    return -float(dx)


class SlitBuffer:
    """Accumulates the rightmost N pixels of each incoming frame.

    Sub-pixel deltas are kept in a fractional accumulator so a long video
    doesn't drop e.g. 0.7 px per frame and silently lose seconds of music
    over time.
    """

    def __init__(self, height: int, system_w: int):
        self.system_w = system_w
        self.h = height
        self.acc = np.zeros((height, 0, 3), dtype=np.uint8)
        self.frac = 0.0

    def reset(self) -> None:
        self.acc = np.zeros((self.h, 0, 3), dtype=np.uint8)
        self.frac = 0.0

    def push(self, frame: np.ndarray, delta_px: float) -> list[np.ndarray]:
        """Append the rightmost delta_px columns. Return any emitted slices."""
        emitted: list[np.ndarray] = []
        self.frac += delta_px
        take = int(self.frac)
        self.frac -= take
        if take <= 0:
            return emitted
        # If take exceeds the frame width something is wrong (cap to width).
        take = min(take, frame.shape[1])
        new_cols = frame[:, -take:, :]
        self.acc = np.concatenate([self.acc, new_cols], axis=1)
        while self.acc.shape[1] >= self.system_w:
            emitted.append(self.acc[:, :self.system_w, :].copy())
            self.acc = self.acc[:, self.system_w:, :]
        return emitted


def scan_video(
    video_path: Path,
    roi: Roi,
    cfg: ScrollConfig,
    out_dir: Path,
) -> list[Path]:
    """Capture → ROI → phase-correlate → slit-buffer → emit. Writes PNGs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("system_*.png"):
        old.unlink()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(src_fps / cfg.sample_fps)))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    logger.info(
        "Scanning {} (src {:.1f} fps, total {}) every {} frames → {:.1f} fps",
        video_path.name, src_fps, total, step, cfg.sample_fps,
    )

    x, y, w, h = roi.as_tuple()
    buf = SlitBuffer(height=h, system_w=cfg.target_system_w)
    paths: list[Path] = []
    prev_roi: np.ndarray | None = None
    idx = 0
    dropped_nosheet = 0
    dropped_stall = 0
    dropped_jump = 0
    resets = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step != 0:
            idx += 1
            continue
        crop = frame[y:y + h, x:x + w]
        if crop.size == 0:
            idx += 1
            continue
        if not _looks_like_sheet(crop):
            dropped_nosheet += 1
            prev_roi = None  # break any in-progress accumulation across non-sheet gap
            buf.reset()
            idx += 1
            continue
        if prev_roi is None:
            prev_roi = crop
            idx += 1
            continue

        delta = track_scroll(prev_roi, crop)

        if delta > cfg.max_delta_px or delta < -cfg.max_delta_px:
            # Scene cut / huge jump → throw away the half-built system, restart.
            buf.reset()
            resets += 1
            prev_roi = crop
            dropped_jump += 1
            idx += 1
            continue

        if delta < cfg.min_delta_px:
            # Scroll stalled (paused, or true delta below noise floor). Keep
            # prev_roi unchanged so we can resume tracking against the same
            # reference once motion picks back up.
            dropped_stall += 1
            idx += 1
            continue

        for slice_img in buf.push(crop, delta):
            p = out_dir / f"system_{len(paths) + 1:04d}.png"
            cv2.imwrite(str(p), slice_img)
            paths.append(p)
        prev_roi = crop
        idx += 1

    cap.release()
    logger.info(
        "Emitted {} slices  (skipped: {} non-sheet, {} stalled, {} jumps, {} resets)",
        len(paths), dropped_nosheet, dropped_stall, dropped_jump, resets,
    )
    return paths
