"""Typer CLI: `sheetsnap run|ui|preset`."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from loguru import logger

from .config import (
    Roi,
    delete_preset,
    list_presets,
    load_preset,
)
from .pipeline import run as run_pipeline

app = typer.Typer(add_completion=False, help="Video → sheet-music PDF pipeline.")
preset_app = typer.Typer(help="Manage ROI presets.")
app.add_typer(preset_app, name="preset")


@app.command("run")
def cmd_run(
    url: str = typer.Argument(..., help="Video URL (Bilibili / YouTube / yt-dlp supported)."),
    roi: Optional[str] = typer.Option(
        None, "--roi", help="Override ROI as x,y,w,h (pixels in source video)."
    ),
    omr: str = typer.Option("audiveris", "--omr", help="OMR backend: audiveris | oemer"),
    fps: float = typer.Option(2.0, "--fps", help="Frame sampling rate."),
    min_stable_sec: float = typer.Option(
        1.0, "--min-stable-sec", help="A page must stay stable this long to be saved."
    ),
    cookies_file: Optional[str] = typer.Option(
        None, "--cookies-file", help="Pass cookies to yt-dlp (needed for some B站 videos)."
    ),
    out: Optional[Path] = typer.Option(
        None, "-o", "--out", help="Output PDF path. Defaults to workdir/score_<omr>.pdf"
    ),
    force_pages: bool = typer.Option(False, "--force-pages", help="Regenerate pages even if cached."),
    skip_omr: bool = typer.Option(False, "--skip-omr", help="Stop after page extraction."),
) -> None:
    """Run the full pipeline on URL."""
    roi_obj = Roi.from_string(roi) if roi else None
    if omr not in ("audiveris", "oemer"):
        raise typer.BadParameter("--omr must be 'audiveris' or 'oemer'")
    result = run_pipeline(
        url,
        roi=roi_obj,
        omr=omr,  # type: ignore[arg-type]
        fps=fps,
        min_stable_sec=min_stable_sec,
        cookies_file=cookies_file,
        out_pdf=out,
        force_pages=force_pages,
        skip_omr=skip_omr,
    )
    typer.echo(f"\nVideo: {result.video.title}")
    typer.echo(f"Pages: {len(result.pages)} → {result.video.workdir / 'pages'}")
    if not skip_omr:
        typer.echo(f"MusicXML: {result.musicxml}")
        typer.echo(f"PDF: {result.pdf}")


@app.command("ui")
def cmd_ui(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(7860, "--port"),
    share: bool = typer.Option(False, "--share"),
) -> None:
    """Launch the local Gradio UI."""
    from .ui import build_ui
    demo = build_ui()
    demo.launch(server_name=host, server_port=port, share=share)


@preset_app.command("list")
def preset_list() -> None:
    presets = list_presets()
    if not presets:
        typer.echo("(no presets)")
        return
    for p in presets:
        note = f"  [{p.note}]" if p.note else ""
        typer.echo(f"{p.source_key}  roi={p.roi.as_tuple()}{note}")


@preset_app.command("show")
def preset_show(source_key: str) -> None:
    p = load_preset(source_key)
    if p is None:
        raise typer.Exit(code=1)
    typer.echo(p.model_dump_json(indent=2))


@preset_app.command("delete")
def preset_delete(source_key: str) -> None:
    ok = delete_preset(source_key)
    typer.echo("deleted" if ok else "not found")
    raise typer.Exit(code=0 if ok else 1)


def main() -> None:  # console-script compatibility
    app()


if __name__ == "__main__":
    app()
