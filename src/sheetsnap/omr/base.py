"""Abstract OMR backend + factory + per-page MusicXML merging."""
from __future__ import annotations

import shutil
import zipfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

from loguru import logger
from music21 import converter, stream  # noqa: F401  (kept for downstream use)

BackendName = Literal["audiveris", "oemer"]


class OmrBackend(ABC):
    name: BackendName

    @abstractmethod
    def recognize_page(self, page_image: Path, out_dir: Path) -> Path:
        """Return the path to a single-page MusicXML/mxl file."""

    def recognize(self, pages: list[Path], out_dir: Path) -> Path:
        """Process every page, then merge into one MusicXML at out_dir/score.musicxml.

        If music21's merge fails (Audiveris and oemer produce very differently
        shaped XML), we fall back to copying each page's MusicXML into
        out_dir/per_page/ so the user can open them individually in MuseScore.
        """
        out_dir.mkdir(parents=True, exist_ok=True)
        per_page: list[Path] = []
        for i, page in enumerate(pages, 1):
            sub = out_dir / f"page_{i:04d}"
            sub.mkdir(exist_ok=True)
            logger.info("[{}] OMR page {}/{}: {}", self.name, i, len(pages), page.name)
            xml = self.recognize_page(page, sub)
            per_page.append(xml)

        try:
            merged = merge_musicxml(per_page, out_dir / "score.musicxml")
            return merged
        except Exception as e:
            logger.warning("Merge failed ({}); falling back to per-page output.", e)
            staging = out_dir / "per_page"
            staging.mkdir(exist_ok=True)
            for i, src in enumerate(per_page, 1):
                shutil.copy(src, staging / f"page_{i:04d}.musicxml")
            # Return the first page so downstream rendering can still produce
            # something (a single-page PDF), and the rest are in per_page/.
            single = out_dir / "score.musicxml"
            shutil.copy(per_page[0], single)
            return single


def get_backend(name: BackendName) -> OmrBackend:
    if name == "audiveris":
        from .audiveris import AudiverisBackend
        return AudiverisBackend()
    if name == "oemer":
        from .oemer_backend import OemerBackend
        return OemerBackend()
    raise ValueError(f"Unknown OMR backend: {name!r}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def unpack_mxl(mxl_path: Path, dest_dir: Path) -> Path:
    """MXL is a zipped MusicXML. Return the path to the extracted .musicxml."""
    with zipfile.ZipFile(mxl_path) as z:
        names = [n for n in z.namelist() if n.lower().endswith((".xml", ".musicxml"))]
        # Skip META-INF/container.xml
        names = [n for n in names if not n.lower().startswith("meta-inf/")]
        if not names:
            raise RuntimeError(f"No MusicXML inside {mxl_path}")
        target = dest_dir / Path(names[0]).name
        with z.open(names[0]) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
    return target


def merge_musicxml(parts: list[Path], out_path: Path) -> Path:
    """Concatenate per-page (per-system) MusicXML files into a single Score.

    music21's stream-level merge chokes on Audiveris output with mismatched
    time signatures or empty measures (float division by zero in makeTies).
    This XML-level merger is more forgiving: take the first file as the
    skeleton (header, part-list, part definitions), strip every part down to
    its empty shell, then walk the rest of the files and append their
    <measure> elements into the matching <part>, renumbering as we go so
    measure numbers stay globally consecutive.
    """
    if not parts:
        raise RuntimeError("No per-page MusicXML to merge")
    if len(parts) == 1:
        shutil.copy(parts[0], out_path)
        return out_path

    import xml.etree.ElementTree as ET

    # Strip default ns prefix so element tags stay readable on write.
    ET.register_namespace("", "")

    base_tree = ET.parse(str(parts[0]))
    root = base_tree.getroot()

    # Audiveris exports each system into a page sized for that single system
    # (something like 1455×431 tenths). Drop that <page-layout> so MuseScore
    # uses its A4 default and lays out multiple systems per page.
    defaults = root.find("defaults")
    if defaults is not None:
        # Shrink notation so more systems fit per page. Audiveris default
        # is ~8.13mm per 40 tenths (staff space ≈ 2mm); 5.5mm packs ~6-7
        # piano systems on A4 without losing legibility.
        scaling = defaults.find("scaling")
        if scaling is not None:
            mm = scaling.find("millimeters")
            if mm is not None:
                mm.text = "5.5"
        pl = defaults.find("page-layout")
        if pl is not None:
            defaults.remove(pl)
        for sl in list(defaults.findall("system-layout")):
            defaults.remove(sl)
        sl = ET.SubElement(defaults, "system-layout")
        sm = ET.SubElement(sl, "system-margins")
        ET.SubElement(sm, "left-margin").text = "0"
        ET.SubElement(sm, "right-margin").text = "0"
        ET.SubElement(sl, "system-distance").text = "55"
        ET.SubElement(sl, "top-system-distance").text = "40"
    # Also nuke per-system <print> blocks that pin layout; lets MuseScore
    # re-flow systems instead of obeying single-system Audiveris hints.
    for part in root.findall("part"):
        for m in part.findall("measure"):
            for pr in list(m.findall("print")):
                m.remove(pr)

    base_parts = root.findall("part")
    if not base_parts:
        raise RuntimeError(f"{parts[0]} has no <part> elements")

    # We'll collect measures by part id, starting with the first file's.
    measures_by_pid: dict[str, list[ET.Element]] = {}
    for p in base_parts:
        pid = p.get("id") or "P1"
        measures_by_pid[pid] = list(p.findall("measure"))
        # Empty this part — we'll repopulate at the end.
        for m in list(p):
            p.remove(m)

    # Walk remaining files and extend each part's measure list.
    for extra in parts[1:]:
        extra_tree = ET.parse(str(extra))
        extra_root = extra_tree.getroot()
        extra_parts = extra_root.findall("part")
        if not extra_parts:
            logger.warning("Skipping {}: no <part>", extra)
            continue
        # Map by index (Audiveris pages usually have one part each, named P1).
        for i, ep in enumerate(extra_parts):
            if i >= len(base_parts):
                break
            base_pid = base_parts[i].get("id") or "P1"
            measures_by_pid[base_pid].extend(ep.findall("measure"))

    # Renumber and reinsert.
    for p in base_parts:
        pid = p.get("id") or "P1"
        for n, m in enumerate(measures_by_pid[pid], start=1):
            m.set("number", str(n))
            p.append(m)

    base_tree.write(str(out_path), encoding="UTF-8", xml_declaration=True)
    return out_path
