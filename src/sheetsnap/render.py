"""MusicXML → PDF via MuseScore."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from loguru import logger


def _find_musescore() -> str:
    override = os.environ.get("SHEETSNAP_MUSESCORE")
    if override:
        return override
    for name in (
        "mscore", "mscore4", "musescore", "musescore4",
        "MuseScore4", "MuseScore.exe", "MuseScore4.exe",
    ):
        p = shutil.which(name)
        if p:
            return p
    default_win = Path(
        r"C:\Program Files\MuseScore 4\bin\MuseScore4.exe"
    )
    if default_win.exists():
        return str(default_win)
    raise RuntimeError(
        "MuseScore not found. Install MuseScore 4 and either add it to PATH "
        "or set SHEETSNAP_MUSESCORE to the full executable path."
    )


def render_pdf(musicxml: Path, out_pdf: Path) -> Path:
    exe = _find_musescore()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    cmd = [exe, "-o", str(out_pdf), str(musicxml)]
    logger.info("MuseScore render: {}", cmd)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"MuseScore failed (exit {proc.returncode}):\n"
            f"stdout: {proc.stdout[-1000:]}\nstderr: {proc.stderr[-1000:]}"
        )
    if not out_pdf.exists():
        raise RuntimeError(f"MuseScore returned 0 but {out_pdf} was not produced")
    return out_pdf
