"""Compose system PNGs into a multi-page PDF, N systems per A4 page.

Each system image is scaled to fit page width; pages are stacked vertically
with a fixed gap. The output PDF preserves the exact look of the captured
sheet music — no OMR involved, so no transcription errors.

Implementation note: PIL's PDF writer needs libjpeg even for grayscale; we
build each page as a PNG in memory and let img2pdf assemble them into a
single PDF.  img2pdf embeds PNGs losslessly (flate), so file size stays
reasonable and rendering is sharp.
"""
from __future__ import annotations

import io
from pathlib import Path

import img2pdf
import numpy as np
from PIL import Image


# A4 at 300 DPI.
A4_W = 2480
A4_H = 3508
MARGIN = 60        # white margin around all edges
GAP = 30           # vertical gap between systems


def _trim_borders(img: Image.Image, dark_thr: int = 30) -> Image.Image:
    """Crop letterbox borders (rows/cols whose every pixel is darker than
    `dark_thr`). Source videos commonly have black bars around the sheet
    area; stripping them lets the actual music fill more of the PDF page.
    """
    arr = np.asarray(img.convert("L"))
    rows = arr.max(axis=1) > dark_thr   # row has any non-dark pixel
    cols = arr.max(axis=0) > dark_thr
    if not rows.any() or not cols.any():
        return img
    y0 = int(np.argmax(rows))
    y1 = len(rows) - int(np.argmax(rows[::-1]))
    x0 = int(np.argmax(cols))
    x1 = len(cols) - int(np.argmax(cols[::-1]))
    return img.crop((x0, y0, x1, y1))


def systems_to_pdf(system_paths: list[Path], out_pdf: Path, per_page: int = 6) -> Path:
    """Stack `per_page` system images per A4 page, write to out_pdf."""
    if not system_paths:
        raise RuntimeError("no systems to render")

    content_w = A4_W - 2 * MARGIN
    content_h = A4_H - 2 * MARGIN
    slot_h = (content_h - (per_page - 1) * GAP) // per_page

    page_bytes: list[bytes] = []
    for i in range(0, len(system_paths), per_page):
        canvas = Image.new("L", (A4_W, A4_H), 255)
        for j, p in enumerate(system_paths[i:i + per_page]):
            img = Image.open(p).convert("L")
            img = _trim_borders(img)
            scale_w = content_w / img.width
            scale_h = slot_h / img.height
            scale = min(scale_w, scale_h)
            new_w = int(img.width * scale)
            new_h = int(img.height * scale)
            img = img.resize((new_w, new_h), Image.LANCZOS)
            x = MARGIN + (content_w - new_w) // 2
            y = MARGIN + j * (slot_h + GAP) + (slot_h - new_h) // 2
            canvas.paste(img, (x, y))
        buf = io.BytesIO()
        canvas.save(buf, format="PNG")
        page_bytes.append(buf.getvalue())

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    # A4 page size in points (72/in × 8.27/11.69 in)
    a4_pt = (img2pdf.mm_to_pt(210), img2pdf.mm_to_pt(297))
    layout = img2pdf.get_layout_fun(a4_pt)
    with open(out_pdf, "wb") as f:
        f.write(img2pdf.convert(page_bytes, layout_fun=layout))
    return out_pdf


if __name__ == "__main__":
    import sys
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("workdir/BV1964y127CY/systems_888p")
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("workdir/BV1964y127CY/score_visual.pdf")
    per = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    sys_paths = sorted(src.glob("system_*.png"))
    print(f"composing {len(sys_paths)} systems → {out} ({per} per page)")
    p = systems_to_pdf(sys_paths, out, per_page=per)
    print(f"wrote {p} ({p.stat().st_size} bytes)")
