"""Frame extraction → ROI crop → page-turn dedup.

Strategy:
- Sample the video at `fps` (default 2).
- Crop each sampled frame to the ROI.
- Use perceptual hash (pHash) to group consecutive near-identical frames.
- Emit one representative frame per stable group, ignoring groups shorter than
  `min_stable_sec` (which filters page-turn transition frames).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import imagehash
import numpy as np
from loguru import logger
from PIL import Image

from .config import Roi


MANIFEST_NAME = "manifest.json"


@dataclass
class FrameExtractConfig:
    fps: float = 2.0
    min_stable_sec: float = 1.0
    hash_threshold: int = 10  # Hamming distance under which two frames are "same"


@dataclass
class TimedFrame:
    img: np.ndarray
    t: float


def extract_first_frame(video_path: Path, out_path: Optional[Path] = None) -> Path:
    """Grab a single frame near the start, used by the UI for ROI selection."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {video_path}")
    # Skip a couple of seconds to avoid intro fade-in if any
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(fps * 2))
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Cannot read frame from {video_path}")
    if out_path is None:
        out_path = video_path.with_name("first_frame.png")
    cv2.imwrite(str(out_path), frame)
    return out_path


def _binarize(bgr) -> np.ndarray:
    """Return a cursor-insensitive binary view of the frame.

    Synthesia-style players draw a translucent colored cursor on top of the
    static sheet. We first mask out any non-grayscale pixels (the cursor is
    blue/cyan), then threshold to keep dark ink only. The result hashes
    identically across cursor positions.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    # Mask the bright translucent playback cursor. Different apps use
    # different tint strengths — Synthesia-style players use a lightly
    # tinted cyan/blue with S ≈ 15-40, the writing-animation video used
    # a heavier blue. Restrict by H to the blue/cyan band so we don't
    # accidentally clobber ink: real notation has either S = 0 (pure
    # gray) or V < 170 (dark blue staves still survive).
    hue = hsv[:, :, 0]
    cursor_mask = (
        (hue >= 90) & (hue <= 140)
        & (sat > 10) & (sat < 100)
        & (val > 170)
    ).astype(np.uint8) * 255
    cursor_mask = cv2.dilate(cursor_mask, np.ones((3, 3), np.uint8), iterations=2)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).copy()
    gray[cursor_mask > 0] = 255
    _, binary = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
    return binary


def _phash(bgr) -> imagehash.ImageHash:
    return imagehash.phash(Image.fromarray(_binarize(bgr)))


def _looks_like_sheet(bgr) -> bool:
    """A sheet-music page has a mostly-white background with sparse dark ink.
    Filters out intro / cover / non-sheet frames."""
    binary = _binarize(bgr)
    dark_fraction = float((binary == 0).sum()) / binary.size
    # Real sheet pages: ~3%–25% dark. Intros/covers are usually >40% dark.
    return 0.02 < dark_fraction < 0.35


def extract_pages(
    video_path: Path,
    roi: Roi,
    pages_dir: Path,
    cfg: FrameExtractConfig = FrameExtractConfig(),
    *,
    force: bool = False,
) -> list[Path]:
    """Return the list of saved page images, sorted."""
    pages_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(pages_dir.glob("page_*.png"))
    if existing and not force:
        logger.info("Cache hit: {} pages already in {}", len(existing), pages_dir)
        return existing

    # Wipe stale pages if we're regenerating
    for p in existing:
        p.unlink()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(src_fps / cfg.fps)))
    min_stable_samples = max(1, int(round(cfg.min_stable_sec * cfg.fps)))

    x, y, w, h = roi.as_tuple()

    logger.info(
        "Sampling {} (src {:.1f}fps, total≈{}) every {} frames → {:.1f}fps",
        video_path.name, src_fps, total, step, cfg.fps,
    )

    pages: list[Path] = []
    pages_t: list[float] = []
    last_hash: Optional[imagehash.ImageHash] = None
    stable_count = 0
    stable_frame = None
    stable_frame_t = 0.0
    stable_saved = False
    idx = 0
    sampled = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            sampled += 1
            crop = frame[y : y + h, x : x + w]
            if crop.size == 0:
                idx += 1
                continue
            if not _looks_like_sheet(crop):
                # intro / cover / blank — break any in-progress group
                last_hash = None
                stable_count = 0
                stable_frame = None
                stable_saved = False
                idx += 1
                continue
            h_ = _phash(crop)
            t_now = idx / src_fps

            if last_hash is None or (h_ - last_hash) > cfg.hash_threshold:
                # New page begins
                last_hash = h_
                stable_count = 1
                stable_frame = crop
                stable_frame_t = t_now
                stable_saved = False
            else:
                stable_count += 1
                stable_frame = crop  # keep the freshest representative
                stable_frame_t = t_now

            if (
                not stable_saved
                and stable_count >= min_stable_samples
                and stable_frame is not None
            ):
                out = pages_dir / f"page_{len(pages) + 1:04d}.png"
                cv2.imwrite(str(out), stable_frame)
                pages.append(out)
                pages_t.append(stable_frame_t)
                stable_saved = True
                logger.info("  saved {} (t={:.2f}s)", out.name, stable_frame_t)
        idx += 1

    cap.release()
    manifest = {p.name: t for p, t in zip(pages, pages_t)}
    (pages_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2))
    logger.info("Sampled {} frames → {} pages", sampled, len(pages))
    return pages


def load_manifest(pages_dir: Path) -> dict[str, float]:
    """Return {page_name: timestamp_seconds} or empty dict if missing."""
    f = pages_dir / MANIFEST_NAME
    if not f.exists():
        return {}
    return json.loads(f.read_text())


def sample_window(
    video_path: Path,
    roi: Roi,
    t0: float,
    t1: float,
    fps: float = 8.0,
) -> list[TimedFrame]:
    """Densely sample frames in the time window [t0, t1] for gap recovery.

    Unlike extract_pages this does NOT dedup or filter by stability — caller
    needs every candidate frame so it can pick out a one-off complete system.
    Frames that aren't sheet-like are still dropped.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(src_fps / fps)))
    start_idx = max(0, int(round(t0 * src_fps)))
    end_idx = int(round(t1 * src_fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)

    x, y, w, h = roi.as_tuple()
    out: list[TimedFrame] = []
    idx = start_idx
    while idx <= end_idx:
        ret, frame = cap.read()
        if not ret:
            break
        if (idx - start_idx) % step == 0:
            crop = frame[y : y + h, x : x + w]
            if crop.size and _looks_like_sheet(crop):
                out.append(TimedFrame(img=crop.copy(), t=idx / src_fps))
        idx += 1
    cap.release()
    return out
