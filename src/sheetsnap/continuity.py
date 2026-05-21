"""Cross-page system stream: dedup, gap detection, gap recovery.

The animation-style sheet-music videos write one line at a time, so two
adjacent page snapshots overlap by 1-2 grand-staff systems. Per-page OMR
would see the same line multiple times and cross-page joining gets messy.

This module:
  1. Iterates pages in time order, slices each into individual complete
     systems via `systems.extract_system_images`.
  2. Dedups them with a perceptual hash compared against a short window of
     recently-seen systems — same line in different pages collapses to one
     entry.
  3. Spots gaps: if page N held lines (k, k+1) and page N+1 holds (k+3, k+4),
     a row was missed because the sampler never caught it complete.
  4. Tries to recover each gap by re-sampling the original video at a much
     higher fps inside the time window, then dedups the new candidates
     against what's already known.

Final output: a list of single-system PNGs that OMR backends consume as if
they were independent pages — but now each "page" is exactly one grand
staff, ordered, with no duplicates.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import imagehash
import numpy as np
from loguru import logger
from PIL import Image

from .config import Roi
from .frames import sample_window
from .systems import SystemBand, extract_system_images


# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------

SYS_HASH_SIZE = 16          # phash hash_size → 16*16 = 256-bit fingerprint
SYS_HASH_THRESHOLD = 35     # Hamming distance considered "same line" (256-bit hash)
NEAR_WINDOW = 4             # only compare against the last K unique systems
RECOVERY_FPS = 8.0          # dense sampling rate for gap recovery
PHASH_NORM_W = 512          # canonical width before hashing
PHASH_NORM_H = 128          # canonical height before hashing


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


@dataclass
class CapturedSystem:
    img: np.ndarray              # cropped system slice (BGR)
    phash: imagehash.ImageHash       # hash of the (cursor-cleaned) full slice
    phash_masked: imagehash.ImageHash  # same but with top 40% painted white
    source_t: float              # video timestamp
    source_page: str             # page filename, or "recovered" for in-window finds
    band: SystemBand


@dataclass
class SystemStream:
    systems: list[CapturedSystem] = field(default_factory=list)
    gaps_unrecovered: list[tuple[float, float, int]] = field(default_factory=list)
    # page_name → list of unique-system indices that page contained (including
    # ones that were dedupped against earlier pages). Used for gap detection.
    page_systems: dict[str, list[int]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------


def _has_top_popup(gray: np.ndarray) -> bool:
    """Heuristic: is there a notification banner pasted over the top of this
    system slice? Real sheet music — even mostly-rests — always has the five
    treble staff lines running across the upper half. A popup overlay
    breaks them, leaving no long-horizontal dark run in that region.

    A pure-white padding region (e.g. when the system sits at the top of the
    ROI with no music above) also has no staff lines but isn't a popup. We
    require some ink density before firing — popups carry text/icons, blank
    margins do not.
    """
    h, w = gray.shape
    if h < 20 or w < 40:
        return False
    top = gray[: int(h * 0.40), :]
    _, ink = cv2.threshold(top, 150, 255, cv2.THRESH_BINARY_INV)
    ink_density = float(ink.sum()) / 255.0 / ink.size
    if ink_density < 0.02:
        return False  # essentially blank — just padding, not a popup
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 4), 1))
    horiz = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
    row_cov = horiz.sum(axis=1) / 255.0 / w
    return float(row_cov.max()) < 0.30


def _sys_phash_pair(bgr: np.ndarray) -> tuple[imagehash.ImageHash, imagehash.ImageHash]:
    """Return (full_hash, top_masked_hash) for one system slice.

    Inputs are resized to a canonical aspect (PHASH_NORM_W × PHASH_NORM_H)
    before hashing. Different captures of the same line can come out with
    slightly different heights (band detection padding drifts a few px page
    to page), and `imagehash.phash` doesn't normalize aspect — so without
    this resize a 145-px slice and a 130-px slice of the same music hash
    completely differently.

    Storing both lets dedup catch popup-polluted versus clean versions of
    the same line: the *masked* hashes match (both have a white top), even
    though the full hashes diverge because of the overlay. For two clean
    versions of the same line, both pairs match. For two genuinely different
    lines, neither matches.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    cursor = (
        (hsv[:, :, 0] >= 90) & (hsv[:, :, 0] <= 140)
        & (hsv[:, :, 1] > 10) & (hsv[:, :, 1] < 100)
        & (hsv[:, :, 2] > 170)
    )
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).copy()
    gray[cursor] = 255
    gray = cv2.resize(gray, (PHASH_NORM_W, PHASH_NORM_H), interpolation=cv2.INTER_AREA)
    full = imagehash.phash(Image.fromarray(gray), hash_size=SYS_HASH_SIZE)
    masked = gray.copy()
    masked[: int(masked.shape[0] * 0.40), :] = 255
    masked_h = imagehash.phash(Image.fromarray(masked), hash_size=SYS_HASH_SIZE)
    return full, masked_h


def _is_duplicate(
    candidate_full: imagehash.ImageHash,
    candidate_masked: imagehash.ImageHash,
    known: list[CapturedSystem],
    window: int = 0,
) -> int:
    """Return the index of a matching known system, or -1.

    Two hashes are compared per side; a hit on either pair counts as a match.
    This makes the popup-polluted-vs-clean case work (their full hashes
    diverge but their masked hashes agree) without softening dedup on the
    common clean-vs-clean case.

    `window=0` (default) compares against the entire list. With mid-stream
    insertions in build_system_stream, "last K added" no longer maps cleanly
    to "near in score order", so the windowed optimization isn't safe here —
    the full scan is cheap.
    """
    if window <= 0 or window >= len(known):
        candidates = range(len(known))
    else:
        candidates = range(len(known) - window, len(known))
    for i in candidates:
        if (candidate_full - known[i].phash) <= SYS_HASH_THRESHOLD:
            return i
        if (candidate_masked - known[i].phash_masked) <= SYS_HASH_THRESHOLD:
            return i
    return -1


# ---------------------------------------------------------------------------
# Stream building
# ---------------------------------------------------------------------------


def build_system_stream(pages_with_t: list[tuple[Path, float]]) -> SystemStream:
    """Walk pages in order, collect deduped complete systems.

    Insertion preserves the within-page top→bottom order: when a page mixes
    a new system with an already-known one, the new system is placed in the
    global stream just adjacent to the known one (before/after as the page
    showed them). This keeps musical order intact even when a transient
    overlay (e.g. an iOS popup) corrupts what should have been a dedup hit
    and makes us treat it as a separate entry.
    """
    stream = SystemStream()
    for page_path, t in pages_with_t:
        bgr = cv2.imread(str(page_path))
        if bgr is None:
            logger.warning("Cannot read page {}", page_path)
            continue
        slices = extract_system_images(bgr)
        # Drop slices polluted by overlay popups (iOS notification banners
        # in our sources). Their hashes don't match the clean version of
        # the same line, and including them produces a duplicate entry that
        # OMR turns into garbage between two musically-adjacent real lines.
        # If skipping leaves a row uncovered, gap detection + recovery will
        # dense-sample the original video for a clean instance of it.
        # NOTE: popup detection is disabled by default. The heuristic — "top
        # 40 % of slice has no long horizontal staff line" — false-fires on
        # any video where the staff sits near the top of the ROI (e.g. one-
        # system-per-page Synthesia videos with a title margin above). The
        # function is kept in this module for the iOS-banner case but is
        # opt-in: callers can re-enable per video.
        clean_slices = list(slices)
        slices = clean_slices

        # Pre-classify: for each slice, find the matching CapturedSystem (if
        # any). We store the OBJECT reference (not the index) because the
        # interleaved inserts below shift indices around — looking up the
        # current index at use time is the safe option.
        page_classified: list[tuple[CapturedSystem | None,
                                    imagehash.ImageHash, imagehash.ImageHash,
                                    np.ndarray, SystemBand]] = []
        for band, img in slices:
            h_full, h_masked = _sys_phash_pair(img)
            dup_idx = _is_duplicate(h_full, h_masked, stream.systems)
            matched = stream.systems[dup_idx] if dup_idx >= 0 else None
            page_classified.append((matched, h_full, h_masked, img, band))

        # Walk top→bottom. The first known anchor establishes where new
        # systems go; from there each slice (new or known) advances the
        # insert cursor by 1.
        page_idxs: list[int] = []
        first_known_anchor: CapturedSystem | None = None
        for matched, _, _, _, _ in page_classified:
            if matched is not None:
                first_known_anchor = matched
                break

        if first_known_anchor is None:
            for _, hh, hm, img, band in page_classified:
                stream.systems.append(CapturedSystem(
                    img=img, phash=hh, phash_masked=hm, source_t=t,
                    source_page=page_path.name, band=band,
                ))
                page_idxs.append(len(stream.systems) - 1)
        else:
            anchor_idx = _index_of(stream, first_known_anchor)
            insert_after = anchor_idx - 1
            for matched, hh, hm, img, band in page_classified:
                if matched is not None:
                    cur_idx = _index_of(stream, matched)
                    page_idxs.append(cur_idx)
                    insert_after = cur_idx
                    continue
                insert_pos = insert_after + 1
                stream.systems.insert(insert_pos, CapturedSystem(
                    img=img, phash=hh, phash_masked=hm, source_t=t,
                    source_page=page_path.name, band=band,
                ))
                _shift_indices(stream.page_systems, insert_pos)
                page_idxs = [(i + 1 if i >= insert_pos else i) for i in page_idxs]
                page_idxs.append(insert_pos)
                insert_after = insert_pos

        stream.page_systems[page_path.name] = page_idxs

    logger.info(
        "Built system stream: {} unique systems from {} pages",
        len(stream.systems), len(pages_with_t),
    )
    return stream


def _index_of(stream: SystemStream, obj: 'CapturedSystem') -> int:
    """Identity-based lookup; dataclass __eq__ breaks on the numpy image field."""
    for i, s in enumerate(stream.systems):
        if s is obj:
            return i
    raise ValueError("system not in stream")


def _shift_indices(page_systems: dict[str, list[int]], threshold: int) -> None:
    """Bump every index >= threshold by 1 (we just inserted there)."""
    for name, idxs in page_systems.items():
        page_systems[name] = [i + 1 if i >= threshold else i for i in idxs]


# ---------------------------------------------------------------------------
# Gap detection + recovery
# ---------------------------------------------------------------------------


def _page_to_indices(stream: SystemStream) -> dict[str, list[int]]:
    return dict(stream.page_systems)


def detect_gaps(
    stream: SystemStream,
    pages_with_t: list[tuple[Path, float]],
) -> list[tuple[float, float, int]]:
    """Return list of (t0, t1, n_missing) gaps between adjacent pages."""
    by_page = _page_to_indices(stream)
    gaps: list[tuple[float, float, int]] = []
    for (p_a, t_a), (p_b, t_b) in zip(pages_with_t, pages_with_t[1:]):
        idx_a = by_page.get(p_a.name, [])
        idx_b = by_page.get(p_b.name, [])
        if not idx_a or not idx_b:
            continue
        last_a = max(idx_a)
        first_b = min(idx_b)
        # Normal: overlap (first_b <= last_a) or strict continuation (first_b == last_a + 1)
        missing = first_b - last_a - 1
        if missing > 0:
            gaps.append((t_a, t_b, missing))
            logger.warning(
                "Gap detected between {} (t={:.2f}) and {} (t={:.2f}): missing {} system(s)",
                p_a.name, t_a, p_b.name, t_b, missing,
            )
    return gaps


def recover_gaps(
    stream: SystemStream,
    video_path: Path,
    roi: Roi,
    gaps: list[tuple[float, float, int]],
    recovery_fps: float = RECOVERY_FPS,
) -> None:
    """Try to fill gaps by dense re-sampling. Mutates stream in place."""
    for t0, t1, expected in gaps:
        logger.info("Recovering gap [{:.2f}, {:.2f}], expected {} system(s)",
                    t0, t1, expected)
        frames = sample_window(video_path, roi, t0, t1, fps=recovery_fps)
        new_count = 0
        for tf in frames:
            slices = extract_system_images(tf.img)
            for band, img in slices:
                # popup filter intentionally disabled — see build_system_stream
                h_full, h_masked = _sys_phash_pair(img)
                if _is_duplicate(h_full, h_masked, stream.systems) >= 0:
                    continue
                insert_at = len(stream.systems)
                for i, s in enumerate(stream.systems):
                    if tf.t < s.source_t:
                        insert_at = i
                        break
                stream.systems.insert(insert_at, CapturedSystem(
                    img=img, phash=h_full, phash_masked=h_masked, source_t=tf.t,
                    source_page="recovered", band=band,
                ))
                _shift_indices(stream.page_systems, insert_at)
                new_count += 1
        logger.info("  recovered {} new system(s) for this gap", new_count)
        if new_count < expected:
            stream.gaps_unrecovered.append((t0, t1, expected - new_count))


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------


def save_systems(stream: SystemStream, out_dir: Path) -> list[Path]:
    """Write each unique system to system_NNNN.png; return ordered paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Wipe stale outputs
    for old in out_dir.glob("system_*.png"):
        old.unlink()
    paths: list[Path] = []
    meta = []
    for i, s in enumerate(stream.systems, 1):
        p = out_dir / f"system_{i:04d}.png"
        cv2.imwrite(str(p), s.img)
        paths.append(p)
        meta.append({
            "file": p.name,
            "source_page": s.source_page,
            "source_t": round(s.source_t, 3),
        })
    (out_dir / "manifest.json").write_text(json.dumps({
        "systems": meta,
        "gaps_unrecovered": [
            {"t0": t0, "t1": t1, "missing": n}
            for t0, t1, n in stream.gaps_unrecovered
        ],
    }, indent=2))
    logger.info("Saved {} systems → {}", len(paths), out_dir)
    return paths
