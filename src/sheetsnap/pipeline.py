"""End-to-end orchestration: URL → PDF."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from loguru import logger

from .config import Preset, Roi, load_preset
from .continuity import build_system_stream, detect_gaps, recover_gaps, save_systems
from .download import VideoInfo, download
from .frames import FrameExtractConfig, extract_pages, load_manifest
from .omr import get_backend
from .omr.base import BackendName
from .render import render_pdf


@dataclass
class RunResult:
    video: VideoInfo
    pages: list[Path]
    systems: list[Path]
    musicxml: Path
    pdf: Path


def resolve_roi(video: VideoInfo, explicit: Optional[Roi]) -> Roi:
    if explicit is not None:
        return explicit
    preset = load_preset(video.source_key)
    if preset is None:
        raise RuntimeError(
            f"No ROI preset for source_key={video.source_key!r}. "
            "Either pass --roi x,y,w,h or run `sheetsnap ui` to pick one."
        )
    logger.info("Loaded ROI preset for {}: {}", video.source_key, preset.roi.as_tuple())
    return preset.roi


def run(
    url: str,
    *,
    roi: Optional[Roi] = None,
    omr: BackendName = "audiveris",
    fps: float = 2.0,
    min_stable_sec: float = 1.0,
    cookies_file: Optional[str] = None,
    out_pdf: Optional[Path] = None,
    force_pages: bool = False,
    skip_omr: bool = False,
) -> RunResult:
    video = download(url, cookies_file=cookies_file)
    roi_used = resolve_roi(video, roi)

    pages_dir = video.workdir / "pages"
    pages = extract_pages(
        video.path,
        roi_used,
        pages_dir,
        FrameExtractConfig(fps=fps, min_stable_sec=min_stable_sec),
        force=force_pages,
    )
    if not pages:
        raise RuntimeError("Frame extraction produced 0 pages — check ROI and fps.")

    if skip_omr:
        logger.info("--skip-omr set, stopping after page extraction ({} pages).", len(pages))
        return RunResult(video=video, pages=pages, systems=[], musicxml=Path(), pdf=Path())

    # Build a cross-page system stream: dedup overlapping rows, fill in any
    # gaps caused by sparse sampling. The OMR backend then sees one grand
    # staff per "page", which is both simpler to recognize and easier to
    # merge in order.
    manifest = load_manifest(pages_dir)
    if manifest:
        pages_with_t = [(p, manifest.get(p.name, 0.0)) for p in pages]
    else:
        logger.warning(
            "No timestamp manifest for {}; gap recovery disabled. "
            "Re-run with --force-pages to enable.", pages_dir,
        )
        pages_with_t = [(p, 0.0) for p in pages]

    stream = build_system_stream(pages_with_t)
    if manifest:
        gaps = detect_gaps(stream, pages_with_t)
        if gaps:
            recover_gaps(stream, video.path, roi_used, gaps)

    systems_dir = video.workdir / "systems"
    system_paths = save_systems(stream, systems_dir)
    if not system_paths:
        raise RuntimeError("No complete systems detected — check ROI/preprocessing.")

    backend = get_backend(omr)
    omr_dir = video.workdir / "omr" / omr
    omr_dir.mkdir(parents=True, exist_ok=True)
    musicxml = backend.recognize(system_paths, omr_dir)

    if out_pdf is None:
        out_pdf = video.workdir / f"score_{omr}.pdf"
    try:
        pdf = render_pdf(musicxml, out_pdf)
        logger.info("Done: {}", pdf)
    except Exception as e:
        logger.warning(
            "PDF render failed ({}). MusicXML is at {} — open it in MuseScore manually.",
            e, musicxml,
        )
        pdf = Path()

    return RunResult(video=video, pages=pages, systems=system_paths, musicxml=musicxml, pdf=pdf)


def save_roi_for_video(video: VideoInfo, roi: Roi, note: Optional[str] = None) -> Path:
    from .config import save_preset
    preset = Preset(source_key=video.source_key, roi=roi, note=note)
    return save_preset(preset)
