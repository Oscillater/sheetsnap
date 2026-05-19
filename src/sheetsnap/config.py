"""Configuration, paths, and ROI preset management."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PRESETS_DIR = PROJECT_ROOT / "presets"
WORKDIR = PROJECT_ROOT / "workdir"


def ensure_dirs() -> None:
    PRESETS_DIR.mkdir(parents=True, exist_ok=True)
    WORKDIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class Roi(BaseModel):
    """Rectangle in source-video pixel coordinates."""

    x: int = Field(ge=0)
    y: int = Field(ge=0)
    w: int = Field(gt=0)
    h: int = Field(gt=0)

    @classmethod
    def from_string(cls, s: str) -> "Roi":
        parts = [p.strip() for p in s.split(",")]
        if len(parts) != 4:
            raise ValueError(f"--roi must be 'x,y,w,h', got {s!r}")
        x, y, w, h = (int(p) for p in parts)
        return cls(x=x, y=y, w=w, h=h)

    def as_tuple(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h


class Preset(BaseModel):
    source_key: str
    roi: Roi
    note: Optional[str] = None


# ---------------------------------------------------------------------------
# source_key derivation
# ---------------------------------------------------------------------------


def derive_source_key(url: str, uploader_id: Optional[str] = None) -> str:
    """Stable key per video source. Prefer uploader-level granularity so the
    same UP/channel reuses one ROI preset across many videos."""
    host = urlparse(url).hostname or "unknown"
    host = host.lower().lstrip("www.")
    if uploader_id:
        return _safe(f"{host}_{uploader_id}")
    # Fall back to the host alone — better than nothing.
    return _safe(host)


_SAFE_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def _safe(name: str) -> str:
    return _SAFE_RE.sub("_", name).strip("_")


# ---------------------------------------------------------------------------
# Preset I/O
# ---------------------------------------------------------------------------


def preset_path(source_key: str) -> Path:
    return PRESETS_DIR / f"{source_key}.json"


def load_preset(source_key: str) -> Optional[Preset]:
    p = preset_path(source_key)
    if not p.exists():
        return None
    return Preset.model_validate_json(p.read_text(encoding="utf-8"))


def save_preset(preset: Preset) -> Path:
    ensure_dirs()
    p = preset_path(preset.source_key)
    p.write_text(preset.model_dump_json(indent=2), encoding="utf-8")
    return p


def delete_preset(source_key: str) -> bool:
    p = preset_path(source_key)
    if p.exists():
        p.unlink()
        return True
    return False


def list_presets() -> list[Preset]:
    if not PRESETS_DIR.exists():
        return []
    out: list[Preset] = []
    for f in sorted(PRESETS_DIR.glob("*.json")):
        try:
            out.append(Preset.model_validate_json(f.read_text(encoding="utf-8")))
        except Exception:
            continue
    return out


# ---------------------------------------------------------------------------
# Workdir per video
# ---------------------------------------------------------------------------


def video_workdir(video_id: str) -> Path:
    d = WORKDIR / _safe(video_id)
    d.mkdir(parents=True, exist_ok=True)
    (d / "pages").mkdir(exist_ok=True)
    return d
