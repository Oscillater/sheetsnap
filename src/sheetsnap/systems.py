"""Detect music systems on a page image and discard incomplete ones.

A "system" here = one grand staff (treble + bass connected by a brace).
The source videos animate sheet music being written, so the bottom system
on a captured page is often still being drawn (missing measures on the
right, or missing the bass staff). Those partial systems corrupt OMR.

Algorithm: the source frames are only ~480 px tall — too low-res to
resolve individual staff lines reliably. Instead we work in *band space*:

  1. Upscale internally so the math is stable.
  2. Compute per-row ink fraction and smooth it with a window the size
     of one system (~ image_height / 4). Music sits in tall bands; the
     gaps between systems are nearly white.
  3. Threshold the smoothed signal to get system y-intervals.
  4. For each system, measure horizontal completeness:
        - x_staff_left/right via long-horizontal morphology
        - x_ink_right: the rightmost column whose ink density is clearly
          above the "just staff lines" baseline.
     A system is dropped if right_fill < RIGHT_FILL_MIN, or its mean ink
     density is far below the median over all systems (an entire missing
     staff drags the mean down a lot).

Public API:
- detect_systems(bgr)         -> list[SystemBand]
- classify_systems(bands)     -> list[bool]
- crop_complete_systems(bgr)  -> (cropped_bgr, kept_indices)
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------

# Internal working height for detection. Page coords returned to callers are
# rescaled back to the original.
WORK_HEIGHT = 1600

# A row counts as "music" if its dark-pixel fraction (after cursor removal)
# is above this. Most music rows are well above 0.1; pure paper is ~0.
ROW_INK_THRESHOLD = 0.04

# Smoothing window for the ink profile, as fraction of working height. Should
# be roughly one staff (5 lines) tall — small enough to preserve the gap
# between stacked systems, large enough to bridge note-to-note variability
# within a staff.
SMOOTH_FRAC = 1.0 / 32.0

# A row is "music" if its (background-subtracted) ink fraction is above
# BAND_DELTA. Real frames have a noise floor of ~0.15-0.20 from JPEG/video
# compression, so we subtract the 10th percentile of the profile first.
BAND_DELTA = 0.04

# Completeness thresholds.
RIGHT_FILL_MIN = 0.85   # ink-supported width / staff-line width
DENSITY_REL_MIN = 0.60  # mean column ink relative to median over systems


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


@dataclass
class SystemBand:
    """A grand-staff system (typically treble + bass paired)."""
    y0: int
    y1: int
    x_staff_left: int
    x_staff_right: int
    x_ink_right: int
    mean_density: float
    n_staves: int                # 2 = complete grand staff; 1 = orphan

    def right_fill(self) -> float:
        width = self.x_staff_right - self.x_staff_left
        if width <= 0:
            return 0.0
        return (self.x_ink_right - self.x_staff_left) / width


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------


def _binarize_ink(bgr: np.ndarray) -> np.ndarray:
    """Return uint8 mask where ink=255, paper=0. Cursor highlight is removed."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    hue = hsv[:, :, 0]
    cursor = (
        (hue >= 90) & (hue <= 140)
        & (sat > 10) & (sat < 100)
        & (val > 170)
    ).astype(np.uint8) * 255
    cursor = cv2.dilate(cursor, np.ones((3, 3), np.uint8), iterations=2)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).copy()
    gray[cursor > 0] = 255
    _, ink = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)
    return ink


def _smoothed_row_profile(ink: np.ndarray) -> np.ndarray:
    """Per-row ink fraction, smoothed, with the noise floor subtracted.

    Returns a profile that's ~0 in white regions and rises in music regions,
    even for low-quality video frames where the "white" background already
    carries 15-20% ink due to compression.
    """
    h, w = ink.shape
    row_frac = ink.sum(axis=1) / 255.0 / w
    win = max(5, int(h * SMOOTH_FRAC))
    kernel = np.ones(win, dtype=np.float32) / win
    sm = np.convolve(row_frac, kernel, mode="same")
    floor = float(np.percentile(sm, 10))
    return np.maximum(sm - floor, 0.0)


def _bands_from_profile(profile: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    mask = profile > threshold
    bands: list[tuple[int, int]] = []
    in_band = False
    y0 = 0
    for y in range(len(mask)):
        if mask[y] and not in_band:
            in_band = True
            y0 = y
        elif not mask[y] and in_band:
            in_band = False
            bands.append((y0, y))
    if in_band:
        bands.append((y0, len(mask)))
    return bands


def _trim_letterbox(ink: np.ndarray) -> tuple[int, int]:
    """Return (y0, y1) excluding solid-black bars at the top and bottom.

    Source videos commonly have black borders that read as 100% ink and
    swamp the row-ink profile we use for band detection.
    """
    h, w = ink.shape
    row_frac = ink.sum(axis=1) / 255.0 / w
    y0 = 0
    while y0 < h and row_frac[y0] > 0.95:
        y0 += 1
    y1 = h
    while y1 > y0 and row_frac[y1 - 1] > 0.95:
        y1 -= 1
    return y0, y1


def _measure_band(ink_c: np.ndarray, y0: int, y1: int) -> tuple[int, int, int, float]:
    """For a y-band, return (x_staff_left, x_staff_right, x_ink_right, mean_density)."""
    h, w = ink_c.shape
    band = ink_c[y0:y1, :]
    col_ink = band.sum(axis=0) / 255.0

    horiz = cv2.morphologyEx(
        band, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 30), 1)),
    )
    staff_cols = horiz.sum(axis=0) > 0
    if not staff_cols.any():
        return -1, -1, -1, 0.0
    x_staff_left = int(np.argmax(staff_cols))
    x_staff_right = int(w - 1 - np.argmax(staff_cols[::-1]))

    inside = col_ink[x_staff_left:x_staff_right + 1]
    if inside.size == 0:
        return -1, -1, -1, 0.0
    baseline = float(np.percentile(inside, 10))
    peak = float(np.percentile(inside, 90))
    threshold = baseline + 0.25 * (peak - baseline)
    above = inside > threshold
    if not above.any():
        x_ink_right = x_staff_left
    else:
        x_ink_right = x_staff_left + int(len(above) - 1 - np.argmax(above[::-1]))
    return x_staff_left, x_staff_right, x_ink_right, float(inside.mean())


def detect_systems(bgr: np.ndarray) -> list[SystemBand]:
    h_in, w_in = bgr.shape[:2]
    scale = max(1.0, WORK_HEIGHT / h_in)
    if scale != 1.0:
        big = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    else:
        big = bgr
    ink = _binarize_ink(big)
    h, w = ink.shape

    crop_y0, crop_y1 = _trim_letterbox(ink)
    ink_c = ink[crop_y0:crop_y1, :]
    if ink_c.shape[0] < 50:
        return []

    profile = _smoothed_row_profile(ink_c)
    staves = _bands_from_profile(profile, BAND_DELTA)
    if not staves:
        return []
    median_h = float(np.median([b - a for a, b in staves]))
    staves = [(a, b) for a, b in staves if (b - a) >= 0.4 * median_h]
    if not staves:
        return []

    # Pair adjacent staves into grand systems. Reading-order pairing:
    # (0,1), (2,3), ... — a complete page has an even number of staves
    # (treble+bass per system). The half-written system in our animation
    # source always lives at the bottom, so if the count is odd the trailing
    # staff is the orphan.
    grand_systems: list[tuple[int, int, int]] = []
    for i in range(0, len(staves) - 1, 2):
        grand_systems.append((staves[i][0], staves[i + 1][1], 2))
    if len(staves) % 2 == 1:
        last = staves[-1]
        grand_systems.append((last[0], last[1], 1))

    rows: list[SystemBand] = []
    inv = 1.0 / scale
    for y0, y1, n in grand_systems:
        xl, xr, xi, dens = _measure_band(ink_c, y0, y1)
        if xl < 0:
            continue
        abs_y0 = y0 + crop_y0
        abs_y1 = y1 + crop_y0
        rows.append(SystemBand(
            y0=int(abs_y0 * inv),
            y1=int(abs_y1 * inv),
            x_staff_left=int(xl * inv),
            x_staff_right=int(xr * inv),
            x_ink_right=int(xi * inv),
            mean_density=dens,
            n_staves=n,
        ))
    return rows


def classify_systems(bands: list[SystemBand]) -> list[bool]:
    """Per-system completeness flag. A complete system has 2 staves, ink
    extending close to the right edge, and density not far below the page
    median (a half-written system reads much lighter than complete ones).
    """
    if not bands:
        return []
    # Use only 2-staff systems for the density reference; orphan staves are
    # by definition half-systems and shouldn't pull the median down.
    full = [b for b in bands if b.n_staves == 2]
    ref_density = float(np.median([b.mean_density for b in full])) if full else 1.0
    flags: list[bool] = []
    for b in bands:
        struct_ok = b.n_staves == 2
        right_ok = b.right_fill() >= RIGHT_FILL_MIN
        dens_ok = b.mean_density >= DENSITY_REL_MIN * ref_density
        flags.append(struct_ok and right_ok and dens_ok)
    return flags


def extract_system_images(
    bgr: np.ndarray,
    safety_px: int = 4,
) -> list[tuple[SystemBand, np.ndarray]]:
    """Return one (band, image) per complete system on the page.

    Each returned image covers the staff band plus everything in the gap up
    to `safety_px` short of the neighboring band — so glissandos, ottavas
    and ledger-line stacks that extend well past the staff stay with their
    own system instead of being clipped at a half-gap line.

    To stop the neighbor's notes from bleeding in along with the extra
    room, we run a connected-components pass on the binarized ink: any
    component whose bbox does not overlap THIS system's staff y-range is
    painted white. Cursor highlight, original background, and any small
    isolated marks (measure numbers, dynamics) survive untouched.
    """
    bands = detect_systems(bgr)
    flags = classify_systems(bands)
    h = bgr.shape[0]
    # Only OK bands can be neighbors for padding purposes — a tiny spurious
    # band that classify rejected shouldn't constrain a real system's slice
    # height (would force inconsistent slice dimensions across pages that
    # detect different stray bands, breaking phash dedup downstream).
    ok_bands = [b for b, ok in zip(bands, flags) if ok]
    out: list[tuple[SystemBand, np.ndarray]] = []
    for k, b in enumerate(ok_bands):
        prev_bot = ok_bands[k - 1].y1 if k > 0 else 0
        next_top = ok_bands[k + 1].y0 if k + 1 < len(ok_bands) else h
        pad_up = max(0, b.y0 - prev_bot - safety_px) if k > 0 else b.y0
        pad_down = max(0, next_top - b.y1 - safety_px) if k + 1 < len(ok_bands) else h - b.y1
        y0 = max(0, b.y0 - pad_up)
        y1 = min(h, b.y1 + pad_down)
        slice_bgr = bgr[y0:y1, :].copy()

        # Erase ink that belongs to a neighboring system. We binarize the
        # SAME way as the dedup hash so the cursor highlight is treated as
        # paper here too (and survives in the output untouched).
        hsv = cv2.cvtColor(slice_bgr, cv2.COLOR_BGR2HSV)
        cursor = (
            (hsv[:, :, 0] >= 90) & (hsv[:, :, 0] <= 140)
            & (hsv[:, :, 1] > 10) & (hsv[:, :, 1] < 100)
            & (hsv[:, :, 2] > 170)
        ).astype(np.uint8) * 255
        cursor = cv2.dilate(cursor, np.ones((3, 3), np.uint8), iterations=2)
        gray = cv2.cvtColor(slice_bgr, cv2.COLOR_BGR2GRAY).copy()
        gray[cursor > 0] = 255
        _, ink = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)

        own_y0 = b.y0 - y0
        own_y1 = b.y1 - y0
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        erase = np.zeros_like(ink)
        for k in range(1, n_lbl):
            _, yy, _, hh, _ = stats[k]
            # Component bbox in slice-local y is [yy, yy+hh). Touches own
            # staff if it overlaps [own_y0, own_y1).
            if yy < own_y1 and (yy + hh) > own_y0:
                continue
            erase[labels == k] = 255
        slice_bgr[erase > 0] = 255
        out.append((b, slice_bgr))
    return out


def crop_complete_systems(bgr: np.ndarray, margin: int = 12) -> tuple[np.ndarray, list[int]]:
    bands = detect_systems(bgr)
    flags = classify_systems(bands)
    kept_idx = [i for i, ok in enumerate(flags) if ok]
    if not kept_idx:
        return bgr.copy(), []

    pieces: list[np.ndarray] = []
    h, w = bgr.shape[:2]
    sep = np.full((margin, w, 3), 255, dtype=np.uint8)
    for k, i in enumerate(kept_idx):
        b = bands[i]
        pieces.append(bgr[b.y0:b.y1, :])
        if k != len(kept_idx) - 1:
            pieces.append(sep)
    return np.vstack(pieces), kept_idx
