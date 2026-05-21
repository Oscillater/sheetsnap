"""Barline detection by inter-staff gap inspection.

The insight: a piano grand staff has empty whitespace between the treble
and bass staves. The ONLY ink that bridges this gap is the barline itself
(plus the brace at the very left edge). Notes never enter the gap - chord
stems stay on their own staff, noteheads stay on their own staff,
accidentals stay on their own staff. So instead of fighting with
chord-stem false positives across the whole staff range, we just look in
the inter-staff gap region and find columns that have continuous ink
through it.

For snapshots with multiple stacked systems (multi-system layouts), we
detect barlines inside EACH grand staff's gap separately and merge.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class GrandStaffRow:
    """One row of music = one grand staff (treble + bass) with its own
    barline list. A snapshot can have multiple rows stacked vertically."""
    y_top: int                                              # top of treble (first staff line)
    y_bot: int                                              # bottom of bass (last staff line + 1)
    gap_top: int                                            # inter-staff gap starts here
    gap_bot: int                                            # inter-staff gap ends here (exclusive)
    barlines_x: list[int] = field(default_factory=list)     # barlines detected in this row's gap, sorted


DEFAULT_STAFF_LINE_N_BUCKETS = 10
DEFAULT_STAFF_LINE_MIN_BUCKET_INK_FRAC = 0.3  # bucket needs >=30% of its width as ink
DEFAULT_STAFF_LINE_MIN_BUCKETS_HIT_FRAC = 0.6 # need >=60% of buckets hit
DEFAULT_STAFF_LINE_THIN_DELTA = 3             # row_ink should drop sharply by ±DEFAULT_STAFF_LINE_THIN_OFFSET rows
DEFAULT_STAFF_LINE_THIN_OFFSET = 3            # vertical distance for thinness check
DEFAULT_STAFF_CLUSTER_GAP = 10
DEFAULT_GRAND_STAFF_GAP = 110
DEFAULT_GRAND_STAFF_GAP_MIN = 60
DEFAULT_MIN_SOURCE_ROWS_PER_STAVE = 2
DEFAULT_GAP_FILL_FRAC = 0.85
DEFAULT_NMS_RADIUS_PX = 4
DEFAULT_LEFT_MARGIN_PX = 5             # tiny margin past sheet_left; gap_fill_frac ≥0.85 already excludes brace/clef/keysig
INK_THRESH = 180   # raised from 150: faint staff lines in compressed layouts (BV1Dq4) need a more lenient threshold


def _find_staff_line_rows(ink: np.ndarray) -> list[int]:
    """Return y rows that are staff lines.

    A staff line spans the WIDTH of the music - divide the image into
    N horizontal buckets and a row qualifies if at least `bucket_frac`
    of buckets contain ink. Robust to:
      - letterbox at one edge (only 1 bucket affected)
      - notes breaking the line into pieces (each piece still hits its bucket)
      - clef/brace/keysig (only occupy 1-2 leftmost buckets, fail the threshold)
    """
    H, W = ink.shape
    if W < 50:
        return []
    n = DEFAULT_STAFF_LINE_N_BUCKETS
    bw = W // n
    if bw < 4:
        return []
    # Per-bucket criterion: >=30% of bucket width as ink (kills isolated specks).
    min_bucket_ink = max(3, int(round(bw * DEFAULT_STAFF_LINE_MIN_BUCKET_INK_FRAC)))
    bucket_has_ink = np.zeros((H, n), dtype=bool)
    for b in range(n):
        x0 = b * bw
        x1 = (b + 1) * bw if b < n - 1 else W
        bucket_ink_per_row = (ink[:, x0:x1] > 0).sum(axis=1)
        bucket_has_ink[:, b] = bucket_ink_per_row >= min_bucket_ink
    hits = bucket_has_ink.sum(axis=1)
    need = max(2, int(round(DEFAULT_STAFF_LINE_MIN_BUCKETS_HIT_FRAC * n)))
    return [int(y) for y in range(H) if hits[y] >= need]


def _cluster_consecutive(values: list[int], gap: int) -> list[list[int]]:
    if not values:
        return []
    out: list[list[int]] = [[values[0]]]
    for v in values[1:]:
        if v - out[-1][-1] <= gap:
            out[-1].append(v)
        else:
            out.append([v])
    return out


def _find_grand_staves(staff_rows: list[int]) -> list[tuple[int, int, int, int]]:
    """Group staff-line rows into grand staves.

    Returns a list of (treble_top, treble_bottom, bass_top, bass_bottom)
    tuples in absolute y coords. The inter-staff gap is
    [treble_bottom, bass_top). The full grand-staff y-range is
    [treble_top, bass_bottom).

    Self-adapting: measures the staff-line spacing s from the data
    and scales all clustering thresholds against it. Handles both
    spacious layouts (BV1964 s~15) and compressed ones (BV1Dq4 s~2).
    """
    if len(staff_rows) < 4:
        return []

    # Step 1: anti-alias collapse - adjacent rows <= 2 px apart are the
    # same staff line rendered with anti-aliasing.
    line_clusters = _cluster_consecutive(staff_rows, gap=2)
    lines = [int(round(sum(c) / len(c))) for c in line_clusters]
    if len(lines) < 4:
        return []

    # Step 2: measure staff-line spacing `s` from the small diffs.
    # Within a single staff, 5 lines are evenly spaced by `s`. Larger
    # diffs are between-staff or between-system gaps.
    diffs = [lines[i + 1] - lines[i] for i in range(len(lines) - 1)]
    small = sorted(d for d in diffs if d <= 30)
    if not small:
        return []
    s = int(round(np.median(small)))
    s = max(2, s)
    staff_cluster_gap = max(3, int(round(s * 1.8)))
    grand_staff_gap = max(DEFAULT_GRAND_STAFF_GAP_MIN, int(round(s * 8)))

    # Step 3: group lines into staves (5 lines, evenly s-spaced).
    raw_staves = _cluster_consecutive(lines, gap=staff_cluster_gap)

    # Step 3b: enforce minimum source-row count per stave to filter out
    # 1-row noise (e.g. UI text strip detected as a "staff" near y=0).
    # We re-check using the original staff_rows count contributing to
    # each stave (NOT the collapsed line count, which may be 1 for a
    # whole dense band).
    staves: list[list[int]] = []
    for stave_lines in raw_staves:
        y_lo = stave_lines[0] - staff_cluster_gap
        y_hi = stave_lines[-1] + staff_cluster_gap
        src_count = sum(1 for r in staff_rows if y_lo <= r <= y_hi)
        if src_count >= DEFAULT_MIN_SOURCE_ROWS_PER_STAVE:
            staves.append(stave_lines)

    # Step 4: pair adjacent staves into grand staves where gap is small
    # enough to be treble-bass (not system-system).
    grand_staves: list[tuple[int, int, int, int]] = []
    i = 0
    while i < len(staves) - 1:
        treble = staves[i]
        bass = staves[i + 1]
        gap = bass[0] - treble[-1]
        if gap <= grand_staff_gap:
            grand_staves.append((treble[0], treble[-1] + 1, bass[0], bass[-1] + 1))
            i += 2
        else:
            i += 1
    return grand_staves


def find_grand_staff_rows(
    bgr: np.ndarray,
    *,
    gap_fill_frac: float = DEFAULT_GAP_FILL_FRAC,
    nms_radius_px: int = DEFAULT_NMS_RADIUS_PX,
    left_margin_px: int = DEFAULT_LEFT_MARGIN_PX,
) -> list[GrandStaffRow]:
    """Return one GrandStaffRow per grand staff in the snapshot.

    Each row has its OWN barlines list (detected by inspecting only that
    row's inter-staff gap). This is the per-row replacement for the
    older `find_barlines_in_snapshot` which collapsed all rows into a
    single flat barlines list."""
    if bgr is None or bgr.size == 0:
        return []
    h, w = bgr.shape[:2]

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(gray, INK_THRESH, 255, cv2.THRESH_BINARY_INV)

    staff_rows = _find_staff_line_rows(ink)
    if len(staff_rows) < 4:
        return []

    gs_tuples = _find_grand_staves(staff_rows)
    if not gs_tuples:
        return []

    # Compute a single sheet_left over the union of all rows so the
    # left-margin (brace + clef + key sig) is excluded consistently.
    top_y = gs_tuples[0][0]
    bot_y = gs_tuples[-1][3]
    sheet_left = 0
    for x in range(w):
        col_strip = ink[top_y:bot_y, x]
        if col_strip.size and (col_strip > 0).sum() / col_strip.size < 0.5:
            sheet_left = x
            break

    rows: list[GrandStaffRow] = []
    for t_top, gap_top, gap_bot, b_bot in gs_tuples:
        gap_h = gap_bot - gap_top
        if gap_h < 6:
            continue
        gap_strip = ink[gap_top:gap_bot, :]
        col_fill = gap_strip.sum(axis=0) / 255.0 / gap_h
        candidates = [int(x) for x in range(w)
                      if col_fill[x] >= gap_fill_frac
                      and x >= sheet_left + left_margin_px]
        barlines_x: list[int] = []
        if candidates:
            candidates.sort()
            clusters: list[list[int]] = [[candidates[0]]]
            for x in candidates[1:]:
                if x - clusters[-1][-1] <= nms_radius_px:
                    clusters[-1].append(x)
                else:
                    clusters.append([x])
            barlines_x = [int(round(sum(cl) / len(cl))) for cl in clusters]
        rows.append(GrandStaffRow(
            y_top=t_top, y_bot=b_bot,
            gap_top=gap_top, gap_bot=gap_bot,
            barlines_x=barlines_x,
        ))
    return rows


def find_barlines_in_snapshot(
    bgr: np.ndarray,
    *,
    gap_fill_frac: float = DEFAULT_GAP_FILL_FRAC,
    nms_radius_px: int = DEFAULT_NMS_RADIUS_PX,
    left_margin_px: int = DEFAULT_LEFT_MARGIN_PX,
) -> tuple[list[int], int, int]:
    """Legacy: returns barlines aggregated across ALL grand staves +
    overall (top_y, bot_y). New code should use `find_grand_staff_rows`
    which keeps per-row separation."""
    rows = find_grand_staff_rows(
        bgr,
        gap_fill_frac=gap_fill_frac,
        nms_radius_px=nms_radius_px,
        left_margin_px=left_margin_px,
    )
    if not rows:
        return [], 0, 0
    union: set[int] = set()
    for r in rows:
        union.update(r.barlines_x)
    return sorted(union), rows[0].y_top, rows[-1].y_bot
