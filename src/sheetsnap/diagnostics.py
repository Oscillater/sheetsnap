"""Programmatic inspection tools for large stitched panoramas.

Why: panoramas can be 50k+ px wide and PDFs many MB — too big to read as
images in agent contexts. These tools turn that into compact numerical
reports plus on-demand small crops, so we can spot exactly which region
of a panorama is broken before opening anything visually.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------

INK_THRESH = 150            # grayscale < this is "ink" after binarization
GAP_COL_INK_FRAC = 0.01     # column with < this ink fraction is "blank"
GAP_MIN_WIDTH = 10          # contiguous blank columns ≥ this = reportable gap
STAFF_LINE_ROW_FRAC = 0.30  # row with > this horizontal coverage = staff-line row
STAFF_LINE_KERNEL_FRAC = 1/30  # horizontal morphology kernel width fraction
WINDOW_W = 1000             # per-window report bucket width


@dataclass
class GapRun:
    x0: int
    x1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0


@dataclass
class WindowReport:
    x0: int
    x1: int
    ink_frac: float          # fraction of pixels that are ink
    n_staves: int            # 5-line staff groups detected
    n_gaps: int              # white gaps ≥ GAP_MIN_WIDTH inside this window
    longest_gap: int
    verdict: str             # OK / SPARSE / BROKEN


@dataclass
class PanoramaReport:
    width: int
    height: int
    ink_frac: float
    total_gaps: list[GapRun]
    staff_continuity: float  # 0..1; fraction of x covered by ≥ one staff-line row
    windows: list[WindowReport]


def _binarize_simple(bgr: np.ndarray) -> np.ndarray:
    """Plain grayscale binarization — we want raw ink including any cursor
    residue, so we don't apply the cursor mask here."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    _, ink = cv2.threshold(gray, INK_THRESH, 255, cv2.THRESH_BINARY_INV)
    return ink


def _find_gaps(col_ink_frac: np.ndarray) -> list[GapRun]:
    blank = col_ink_frac < GAP_COL_INK_FRAC
    gaps: list[GapRun] = []
    in_blank, start = False, 0
    for x, b in enumerate(blank):
        if b and not in_blank:
            in_blank, start = True, x
        elif not b and in_blank:
            in_blank = False
            if x - start >= GAP_MIN_WIDTH:
                gaps.append(GapRun(start, x))
    if in_blank and len(blank) - start >= GAP_MIN_WIDTH:
        gaps.append(GapRun(start, len(blank)))
    return gaps


def _count_staves(ink: np.ndarray) -> int:
    """Cluster long-horizontal rows by y proximity; each cluster ≈ one staff."""
    h, w = ink.shape
    horiz_k = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(40, int(w * STAFF_LINE_KERNEL_FRAC)), 1),
    )
    horiz = cv2.morphologyEx(ink, cv2.MORPH_OPEN, horiz_k)
    row_cov = horiz.sum(axis=1) / 255.0 / w
    bright_rows = np.where(row_cov > 0.20)[0]
    if len(bright_rows) == 0:
        return 0
    clusters: list[list[int]] = [[int(bright_rows[0])]]
    for y in bright_rows[1:]:
        if int(y) - clusters[-1][-1] <= 12:
            clusters[-1].append(int(y))
        else:
            clusters.append([int(y)])
    return sum(1 for c in clusters if len(c) >= 2)


def _staff_continuity(ink: np.ndarray) -> float:
    """Fraction of x columns where AT LEAST ONE row has continuous-staff ink.

    1.0 means every column has a staff line running through it. 0.0 means no
    staff lines at all. Sharp drops (e.g. 0.4) indicate large stretches of
    panorama without coherent staves — usually post-stitch fragmentation.
    """
    h, w = ink.shape
    if h == 0 or w == 0:
        return 0.0
    horiz_k = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(40, int(w * STAFF_LINE_KERNEL_FRAC)), 1),
    )
    horiz = cv2.morphologyEx(ink, cv2.MORPH_OPEN, horiz_k)
    col_has_staff = (horiz.sum(axis=0) > 0)
    return float(col_has_staff.sum() / w)


def _window_verdict(w: WindowReport) -> str:
    if w.n_staves >= 2 and w.n_gaps == 0:
        return "OK"
    if w.n_staves >= 2 and w.n_gaps <= 2 and w.longest_gap < 60:
        return "OK"
    if w.n_staves == 0 or w.ink_frac < 0.02:
        return "SPARSE"
    return "BROKEN"


def inspect(bgr: np.ndarray, window_w: int = WINDOW_W) -> PanoramaReport:
    h, w = bgr.shape[:2]
    ink = _binarize_simple(bgr)
    ink_frac = float(ink.sum()) / 255.0 / (h * w)
    col_ink_frac = ink.sum(axis=0) / 255.0 / h
    gaps = _find_gaps(col_ink_frac)
    continuity = _staff_continuity(ink)

    windows: list[WindowReport] = []
    for x0 in range(0, w, window_w):
        x1 = min(x0 + window_w, w)
        wink = ink[:, x0:x1]
        wink_frac = float(wink.sum()) / 255.0 / (h * (x1 - x0))
        wgaps = _find_gaps(col_ink_frac[x0:x1])
        longest = max((g.width for g in wgaps), default=0)
        n_staves = _count_staves(wink)
        wr = WindowReport(
            x0=x0, x1=x1,
            ink_frac=wink_frac,
            n_staves=n_staves,
            n_gaps=len(wgaps),
            longest_gap=longest,
            verdict="",
        )
        wr.verdict = _window_verdict(wr)
        windows.append(wr)

    return PanoramaReport(
        width=w, height=h,
        ink_frac=ink_frac,
        total_gaps=gaps,
        staff_continuity=continuity,
        windows=windows,
    )


def format_report(r: PanoramaReport, max_gap_show: int = 15) -> str:
    lines: list[str] = []
    lines.append(f"panorama: {r.width} × {r.height} px")
    lines.append(f"ink density: {r.ink_frac*100:.2f}%  (healthy 6-12%)")
    lines.append(f"staff continuity: {r.staff_continuity*100:.1f}%  (1.0 = perfect)")
    lines.append(f"white gaps ≥ {GAP_MIN_WIDTH}px: {len(r.total_gaps)} total")
    if r.total_gaps:
        head = r.total_gaps[:max_gap_show]
        gstr = ", ".join(f"[{g.x0},{g.x1})w={g.width}" for g in head)
        more = "" if len(r.total_gaps) <= max_gap_show else f"  ...+{len(r.total_gaps)-max_gap_show}"
        lines.append(f"  first {len(head)}: {gstr}{more}")

    lines.append("")
    lines.append(f"per-window (each {WINDOW_W} px):")
    lines.append(f"  {'range':>16}  {'ink':>5}  {'staves':>6}  {'gaps':>5}  {'longest':>7}  verdict")
    for w in r.windows:
        lines.append(
            f"  [{w.x0:>6},{w.x1:>6})  {w.ink_frac*100:>4.1f}%  "
            f"{w.n_staves:>6}  {w.n_gaps:>5}  {w.longest_gap:>7}  {w.verdict}"
        )
    return "\n".join(lines)


def dump_region(
    bgr: np.ndarray,
    x0: int,
    x1: int,
    out_path: Path,
    max_width: int = 1500,
) -> Path:
    """Save panorama[:, x0:x1] to out_path. Downsamples if wider than max_width
    so the result is always small enough to view comfortably."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x0 = max(0, x0)
    x1 = min(bgr.shape[1], x1)
    crop = bgr[:, x0:x1].copy()
    if crop.shape[1] > max_width:
        scale = max_width / crop.shape[1]
        crop = cv2.resize(
            crop,
            (max_width, max(1, int(crop.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
    cv2.imwrite(str(out_path), crop)
    return out_path
