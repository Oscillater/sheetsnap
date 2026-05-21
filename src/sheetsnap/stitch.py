"""Overlap-based stitching for discrete-scroll piano-tutorial videos.

Why this exists: in videos like BV1Dq4y177e7 the sheet area stays static
for several seconds, then jumps ~one measure to the left. Two consecutive
captured "systems" overlap by ~94 % — the same music with a small
horizontal shift. Hash-based dedup can't see that overlap and ends up
keeping the same line of music many times.

Idea: instead of trying to dedup with a hash, *align* each new system to
the previous one. A reference patch taken from the middle of the previous
system is searched (template matching) inside the new one. The match
position tells us how far the music scrolled; everything to the right of
the old content is genuinely new and gets appended to a running panorama.
After all systems are stitched, the panorama contains each measure
exactly once, and we re-slice it into fixed-width output systems.

Template matching beat phase correlation here — phase correlation got
confused by the playback cursor (a strong stationary feature) and by the
visually identical letterbox borders.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from loguru import logger
from PIL import Image

from .compose_pdf import _trim_borders


# Tunables
PATCH_WIDTH = 400         # px of middle region used as alignment template
MATCH_THRESHOLD = 0.45    # min normalized cross-correlation to call it a real match
DUPLICATE_SHIFT = 4       # |shift| <= this is treated as a full duplicate
BREAK_GAP_PX = 40         # white spacer inserted when consecutive systems don't align


@dataclass
class StitchResult:
    panorama: np.ndarray
    breaks: list[int]   # x positions in the panorama where alignment failed (= new section)
    shifts: list[int]   # per-input shift (px of new content), len == len(inputs) - 1


def _trim(bgr: np.ndarray) -> np.ndarray:
    """Crop letterbox borders from a system slice."""
    pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    trimmed = _trim_borders(pil)
    return cv2.cvtColor(np.asarray(trimmed.convert("RGB")), cv2.COLOR_RGB2BGR)


def _mask_cursor(bgr: np.ndarray) -> np.ndarray:
    """Paint the bright translucent playback cursor white so it can't tilt
    template matching."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    cursor = (
        (hsv[:, :, 0] >= 90) & (hsv[:, :, 0] <= 140)
        & (hsv[:, :, 1] > 10) & (hsv[:, :, 1] < 100)
        & (hsv[:, :, 2] > 170)
    )
    out = bgr.copy()
    out[cursor] = 255
    return out


def find_horizontal_shift(
    a: np.ndarray,
    b: np.ndarray,
    patch_width: int = PATCH_WIDTH,
) -> tuple[int, float]:
    """Return (shift_px, score). shift_px = how far the music in `b` has
    moved LEFT relative to `a` (negative = left, the common case for these
    videos; 0 = duplicate; positive = unlikely rewind).

    The reference patch comes from the middle of `a` — the middle is the
    most stable region across captures (the right edge often holds the
    playback cursor or page-boundary artefacts; the left edge holds the
    static clef/key-signature column).
    """
    am = _mask_cursor(a) if a.ndim == 3 else a
    bm = _mask_cursor(b) if b.ndim == 3 else b
    ag = cv2.cvtColor(am, cv2.COLOR_BGR2GRAY) if am.ndim == 3 else am
    bg = cv2.cvtColor(bm, cv2.COLOR_BGR2GRAY) if bm.ndim == 3 else bm
    h = min(ag.shape[0], bg.shape[0])
    ag, bg = ag[:h, :], bg[:h, :]
    patch_w = min(patch_width, ag.shape[1] - 2)
    px_start = (ag.shape[1] - patch_w) // 2
    patch = ag[:, px_start:px_start + patch_w]
    if bg.shape[1] < patch.shape[1] or bg.shape[0] < patch.shape[0]:
        return 0, 0.0
    res = cv2.matchTemplate(bg, patch, cv2.TM_CCOEFF_NORMED).flatten()
    bx = int(np.argmax(res))
    return bx - px_start, float(res[bx])


def stitch_systems(systems: list[np.ndarray]) -> StitchResult:
    """Stitch a sequence of system images into one long panorama.

    Each new system is template-matched against the previous one to find
    how far it has scrolled. The behaviour for each input:

    - small shift (≈0)  → the music sat still; this capture is a duplicate
                          of the previous one, append nothing
    - left shift (<0)   → music advanced; append only the rightmost
                          (-shift) px of new content
    - no match (low score) or unexpected shift → we don't know how to align
                          it (could be a true scroll-jump, a page change,
                          or a legitimate repeat far in the future). Treat
                          it as new content and append the whole system —
                          don't insert any white gap, since that would just
                          fragment staff lines in the re-sliced output.

    The "always append on uncertainty" rule is the important one: musical
    repeats (chorus reprise etc.) are legitimate and must be preserved in
    the final score. Inserting white gaps everywhere we couldn't align
    only created Frankenstein systems and broke OMR / image rendering.
    `breaks` is therefore left empty for now; the slicer just walks one
    fixed-width window across the panorama.
    """
    if not systems:
        raise RuntimeError("no systems to stitch")
    systems = [_trim(s) for s in systems]
    panorama = systems[0].copy()
    h = panorama.shape[0]
    shifts: list[int] = []
    prev_input = systems[0]   # always compare against the *original* previous
                              # input, not the panorama tail.

    for i, sys_img in enumerate(systems[1:], start=1):
        if sys_img.shape[0] != h:
            sys_img = cv2.resize(sys_img, (sys_img.shape[1], h), interpolation=cv2.INTER_AREA)
        shift, score = find_horizontal_shift(prev_input, sys_img)

        if score >= MATCH_THRESHOLD and abs(shift) <= DUPLICATE_SHIFT:
            shifts.append(0)
            logger.debug(
                "system {}: duplicate (shift {}, score {:.2f}) — skip",
                i, shift, score,
            )
            prev_input = sys_img
            continue

        if score >= MATCH_THRESHOLD and shift < 0:
            new_part = sys_img[:, shift:, :]
            panorama = np.concatenate([panorama, new_part], axis=1)
            shifts.append(new_part.shape[1])
            logger.debug(
                "system {}: shift={} score={:.2f} → +{} new px",
                i, shift, score, new_part.shape[1],
            )
            prev_input = sys_img
            continue

        # No usable alignment: append the whole system as new content. This
        # is the right call when the music genuinely changed page/section
        # or when a chorus reprise shows up later — we must keep it.
        panorama = np.concatenate([panorama, sys_img], axis=1)
        shifts.append(sys_img.shape[1])
        logger.debug(
            "system {}: no usable alignment (shift={} score={:.2f}) → append whole",
            i, shift, score,
        )
        prev_input = sys_img

    logger.info(
        "Stitched {} systems → panorama {}px wide",
        len(systems), panorama.shape[1],
    )
    return StitchResult(panorama=panorama, breaks=[], shifts=shifts)


def panorama_to_systems(
    panorama: np.ndarray,
    system_w: int = 1036,
    breaks: list[int] | None = None,
) -> list[np.ndarray]:
    """Slice the panorama back into fixed-width system images.

    If `breaks` is given, we don't span a slice across a break — each section
    is sliced independently. This keeps musically-discontinuous chunks from
    being glued into the same output system.
    """
    breaks = list(breaks or [])
    h, w = panorama.shape[:2]
    section_edges = [0] + breaks + [w]
    out: list[np.ndarray] = []
    for s, e in zip(section_edges, section_edges[1:]):
        section = panorama[:, s:e, :]
        if section.shape[1] == 0:
            continue
        for x0 in range(0, section.shape[1], system_w):
            chunk = section[:, x0:x0 + system_w, :]
            if chunk.shape[1] < system_w // 2:
                if len(out) == 0 or x0 == 0:
                    pad_w = system_w - chunk.shape[1]
                    chunk = np.concatenate(
                        [chunk, np.full((h, pad_w, 3), 255, dtype=chunk.dtype)], axis=1,
                    )
                    out.append(chunk)
                continue
            if chunk.shape[1] < system_w:
                pad_w = system_w - chunk.shape[1]
                chunk = np.concatenate(
                    [chunk, np.full((h, pad_w, 3), 255, dtype=chunk.dtype)], axis=1,
                )
            out.append(chunk)
    return out


def save_systems_to_dir(systems: list[np.ndarray], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("system_*.png"):
        old.unlink()
    paths: list[Path] = []
    for i, img in enumerate(systems, 1):
        p = out_dir / f"system_{i:04d}.png"
        cv2.imwrite(str(p), img)
        paths.append(p)
    return paths
