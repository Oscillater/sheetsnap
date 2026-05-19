"""Audiveris CLI backend.

Looks for the `audiveris` executable on PATH; override with the
SHEETSNAP_AUDIVERIS env var.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from loguru import logger

from .base import OmrBackend, unpack_mxl
from ._util import upscale_for_omr


def _find_audiveris() -> str:
    override = os.environ.get("SHEETSNAP_AUDIVERIS")
    if override:
        return override
    for name in ("Audiveris", "audiveris", "Audiveris.bat", "audiveris.bat"):
        p = shutil.which(name)
        if p:
            return p
    raise RuntimeError(
        "Audiveris not found. Install Audiveris 5.x and either add it to PATH "
        "or set SHEETSNAP_AUDIVERIS to the full executable path."
    )


class AudiverisBackend(OmrBackend):
    name = "audiveris"

    def __init__(self) -> None:
        self.exe = _find_audiveris()

    def recognize_page(self, page_image: Path, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        big = upscale_for_omr(page_image, factor=3)
        cmd = [
            self.exe,
            "-batch",
            "-transcribe",
            "-export",
            "-output", str(out_dir),
            "--",
            str(big),
        ]
        logger.debug("audiveris cmd: {}", cmd)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Audiveris failed (exit {proc.returncode}):\n"
                f"stdout: {proc.stdout[-1000:]}\nstderr: {proc.stderr[-1000:]}"
            )

        mxl_files = list(out_dir.rglob("*.mxl"))
        xml_files = list(out_dir.rglob("*.musicxml")) + list(out_dir.rglob("*.xml"))
        if mxl_files:
            return unpack_mxl(mxl_files[0], out_dir)
        if xml_files:
            return xml_files[0]
        raise RuntimeError(f"Audiveris produced no MusicXML in {out_dir}")
