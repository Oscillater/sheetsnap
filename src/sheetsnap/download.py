"""yt-dlp wrapper. Caches the source video under workdir/<video_id>/source.*."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from loguru import logger
from yt_dlp import YoutubeDL

from .config import derive_source_key, video_workdir


@dataclass
class VideoInfo:
    video_id: str
    title: str
    uploader_id: Optional[str]
    source_key: str
    path: Path
    workdir: Path


def _ydl_opts(out_template: str, cookies_file: Optional[str]) -> dict:
    opts = {
        "format": "bestvideo[ext=mp4][height<=1080]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "merge_output_format": "mp4",
        "outtmpl": out_template,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "retries": 3,
    }
    if cookies_file:
        opts["cookiefile"] = cookies_file
    return opts


def probe(url: str, cookies_file: Optional[str] = None) -> dict:
    """Resolve metadata without downloading. Used by the UI before ROI selection."""
    opts = {"quiet": True, "no_warnings": True, "skip_download": True}
    if cookies_file:
        opts["cookiefile"] = cookies_file
    with YoutubeDL(opts) as ydl:
        return ydl.extract_info(url, download=False)


def download(url: str, cookies_file: Optional[str] = None) -> VideoInfo:
    info = probe(url, cookies_file=cookies_file)
    video_id = info["id"]
    uploader_id = info.get("uploader_id") or info.get("channel_id")
    title = info.get("title", video_id)
    source_key = derive_source_key(url, uploader_id=uploader_id)

    wd = video_workdir(video_id)
    target_stem = wd / "source"

    # Cache hit: any source.* file in the workdir
    existing = sorted(wd.glob("source.*"))
    if existing:
        logger.info("Using cached video: {}", existing[0])
        return VideoInfo(
            video_id=video_id,
            title=title,
            uploader_id=uploader_id,
            source_key=source_key,
            path=existing[0],
            workdir=wd,
        )

    opts = _ydl_opts(str(target_stem) + ".%(ext)s", cookies_file)
    logger.info("Downloading {} → {}", url, wd)
    with YoutubeDL(opts) as ydl:
        ydl.download([url])

    candidates = sorted(wd.glob("source.*"))
    if not candidates:
        raise RuntimeError(f"yt-dlp finished but no source.* file found in {wd}")
    return VideoInfo(
        video_id=video_id,
        title=title,
        uploader_id=uploader_id,
        source_key=source_key,
        path=candidates[0],
        workdir=wd,
    )
