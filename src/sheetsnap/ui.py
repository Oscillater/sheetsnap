"""Gradio UI: three tabs — ROI picker / Run pipeline / Preset manager."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import gradio as gr
import numpy as np
from loguru import logger

from .config import (
    Preset,
    Roi,
    delete_preset,
    list_presets,
    load_preset,
    save_preset,
)
from .download import download
from .frames import extract_first_frame
from .pipeline import run as run_pipeline


# ---------------------------------------------------------------------------
# ROI tab
# ---------------------------------------------------------------------------


def _load_first_frame(url: str, cookies: Optional[str]):
    if not url:
        raise gr.Error("Paste a video URL first.")
    video = download(url, cookies_file=cookies or None)
    frame_path = extract_first_frame(video.path)
    img = cv2.cvtColor(cv2.imread(str(frame_path)), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    existing = load_preset(video.source_key)
    if existing:
        r = existing.roi
        x, y, ww, hh = r.x, r.y, r.w, r.h
    else:
        x, y, ww, hh = 0, 0, w, h // 2  # default: top half
    return (
        img,
        video.source_key,
        f"{video.title}  ({w}×{h}) source_key={video.source_key}",
        gr.update(maximum=w - 1, value=x),
        gr.update(maximum=h - 1, value=y),
        gr.update(maximum=w, value=ww),
        gr.update(maximum=h, value=hh),
    )


def _draw_overlay(img: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
    if img is None:
        return img
    out = img.copy()
    H, W = out.shape[:2]
    x = max(0, min(int(x), W - 1))
    y = max(0, min(int(y), H - 1))
    w = max(1, min(int(w), W - x))
    h = max(1, min(int(h), H - y))
    cv2.rectangle(out, (x, y), (x + w, y + h), (255, 0, 0), 3)
    return out


def _save_roi(source_key: str, x: int, y: int, w: int, h: int, note: str):
    if not source_key:
        raise gr.Error("Load a video first to derive source_key.")
    preset = Preset(
        source_key=source_key,
        roi=Roi(x=int(x), y=int(y), w=int(w), h=int(h)),
        note=note or None,
    )
    p = save_preset(preset)
    return f"Saved → {p}"


# ---------------------------------------------------------------------------
# Run tab
# ---------------------------------------------------------------------------


def _do_run(
    url: str,
    omr: str,
    fps: float,
    min_stable: float,
    cookies: Optional[str],
    use_explicit_roi: bool,
    rx: int, ry: int, rw: int, rh: int,
):
    if not url:
        raise gr.Error("Paste a URL.")
    roi = Roi(x=int(rx), y=int(ry), w=int(rw), h=int(rh)) if use_explicit_roi else None
    try:
        result = run_pipeline(
            url,
            roi=roi,
            omr=omr,  # type: ignore[arg-type]
            fps=fps,
            min_stable_sec=min_stable,
            cookies_file=cookies or None,
        )
    except Exception as e:
        logger.exception("pipeline failed")
        raise gr.Error(str(e))
    log = (
        f"Video: {result.video.title}\n"
        f"Pages: {len(result.pages)}\n"
        f"MusicXML: {result.musicxml}\n"
        f"PDF: {result.pdf}"
    )
    return str(result.pdf), log


# ---------------------------------------------------------------------------
# Preset tab
# ---------------------------------------------------------------------------


def _list_presets_md() -> str:
    presets = list_presets()
    if not presets:
        return "_(no presets yet)_"
    lines = ["| source_key | roi (x,y,w,h) | note |", "|---|---|---|"]
    for p in presets:
        lines.append(f"| `{p.source_key}` | {p.roi.as_tuple()} | {p.note or ''} |")
    return "\n".join(lines)


def _delete_preset(source_key: str) -> str:
    if not source_key:
        return "Enter a source_key."
    ok = delete_preset(source_key)
    return "deleted" if ok else "not found"


# ---------------------------------------------------------------------------
# UI assembly
# ---------------------------------------------------------------------------


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="sheetsnap") as demo:
        gr.Markdown("# sheetsnap\nVideo → sheet-music PDF.")

        with gr.Tab("1. Pick ROI"):
            with gr.Row():
                url = gr.Textbox(label="Video URL", scale=4)
                cookies = gr.Textbox(label="cookies.txt (optional)", scale=2)
                load_btn = gr.Button("Load first frame", variant="primary")
            info = gr.Markdown()
            source_key = gr.Textbox(label="source_key", interactive=False)

            with gr.Row():
                raw = gr.Image(label="First frame", type="numpy", interactive=False, height=400)
                preview = gr.Image(label="ROI overlay", type="numpy", interactive=False, height=400)

            with gr.Row():
                x = gr.Slider(0, 1920, value=0, step=1, label="x")
                y = gr.Slider(0, 1080, value=0, step=1, label="y")
                w = gr.Slider(1, 1920, value=1920, step=1, label="w")
                h = gr.Slider(1, 1080, value=540, step=1, label="h")

            note = gr.Textbox(label="note (optional)")
            with gr.Row():
                save_btn = gr.Button("Save preset", variant="primary")
                save_msg = gr.Markdown()

            load_btn.click(
                _load_first_frame,
                inputs=[url, cookies],
                outputs=[raw, source_key, info, x, y, w, h],
            )

            for ctrl in (raw, x, y, w, h):
                ctrl.change(_draw_overlay, inputs=[raw, x, y, w, h], outputs=preview)

            save_btn.click(
                _save_roi,
                inputs=[source_key, x, y, w, h, note],
                outputs=save_msg,
            )

        with gr.Tab("2. Run pipeline"):
            with gr.Row():
                r_url = gr.Textbox(label="Video URL", scale=4)
                r_cookies = gr.Textbox(label="cookies.txt (optional)", scale=2)
            with gr.Row():
                r_omr = gr.Dropdown(["audiveris", "oemer"], value="audiveris", label="OMR backend")
                r_fps = gr.Number(value=2.0, label="Sampling fps")
                r_stable = gr.Number(value=1.0, label="Min stable seconds")
            with gr.Accordion("Override ROI (skip preset)", open=False):
                use_roi = gr.Checkbox(label="Use explicit ROI below")
                with gr.Row():
                    rx = gr.Number(value=0, label="x")
                    ry = gr.Number(value=0, label="y")
                    rw = gr.Number(value=1920, label="w")
                    rh = gr.Number(value=540, label="h")
            run_btn = gr.Button("Run", variant="primary")
            pdf_out = gr.File(label="Generated PDF")
            log_out = gr.Textbox(label="Log", lines=10)

            run_btn.click(
                _do_run,
                inputs=[r_url, r_omr, r_fps, r_stable, r_cookies, use_roi, rx, ry, rw, rh],
                outputs=[pdf_out, log_out],
            )

        with gr.Tab("3. Presets"):
            md = gr.Markdown(_list_presets_md())
            refresh_btn = gr.Button("Refresh")
            with gr.Row():
                del_key = gr.Textbox(label="source_key to delete")
                del_btn = gr.Button("Delete", variant="stop")
                del_msg = gr.Markdown()
            refresh_btn.click(_list_presets_md, outputs=md)
            del_btn.click(_delete_preset, inputs=del_key, outputs=del_msg).then(
                _list_presets_md, outputs=md
            )

    return demo


if __name__ == "__main__":
    build_ui().launch()
