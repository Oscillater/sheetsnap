"""Oemer backend (pure Python DL OMR)."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from loguru import logger

from .base import OmrBackend
from ._util import upscale_for_omr


class OemerBackend(OmrBackend):
    name = "oemer"

    def recognize_page(self, page_image: Path, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        big = upscale_for_omr(page_image, factor=3)
        # Prefer module invocation so we don't depend on PATH for the console script
        cmd = [sys.executable, "-m", "oemer", str(big), "-o", str(out_dir)]
        logger.debug("oemer cmd: {}", cmd)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            # Fall back to the console script
            oemer_exe = shutil.which("oemer")
            if oemer_exe is None:
                raise RuntimeError(
                    f"oemer failed (exit {proc.returncode}):\n"
                    f"stdout: {proc.stdout[-1000:]}\nstderr: {proc.stderr[-1000:]}"
                )
            proc = subprocess.run(
                [oemer_exe, str(big), "-o", str(out_dir)],
                capture_output=True, text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"oemer failed (exit {proc.returncode}):\n"
                    f"stdout: {proc.stdout[-1000:]}\nstderr: {proc.stderr[-1000:]}"
                )

        candidates = (
            list(out_dir.rglob("*.musicxml"))
            + list(out_dir.rglob("*.xml"))
            + list(out_dir.rglob("*.mxl"))
        )
        if not candidates:
            raise RuntimeError(f"oemer produced no MusicXML in {out_dir}")
        # oemer typically writes <basename>.musicxml
        return candidates[0]
