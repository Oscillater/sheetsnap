# sheetsnap

Download a piano sheet-music video (Bilibili / YouTube, e.g. Synthesia-style
recordings with sheet music on top and a piano roll on bottom), crop the
sheet-music region, run OMR (optical music recognition), and produce a printable
**MusicXML + PDF** of the score.

> **Status:** MVP. Targets *static / page-turning* sheet videos. Scrolling-score
> stitching is not implemented yet.

---

## Requirements

Python deps are managed by **uv**. Two non-Python tools must be on your PATH
(or pointed at via env vars):

| Tool | Why | Env override |
|---|---|---|
| **Audiveris 5.x** (Java) | OMR backend `--omr audiveris` | `SHEETSNAP_AUDIVERIS` |
| **MuseScore 4** | MusicXML → PDF | `SHEETSNAP_MUSESCORE` |
| JDK 17+ | Required by Audiveris | — |

If you only want the `oemer` backend, you can skip Audiveris/JDK — but you
still need MuseScore for the final PDF render.

---

## Install

```bash
cd D:\Project\music
uv sync
```

That installs Python deps into `.venv` and exposes the `sheetsnap` console
script.

Quick check:

```bash
uv run sheetsnap --help
audiveris -help        # external
mscore --version       # external
```

---

## CLI

```bash
# Full pipeline (uses saved ROI preset for this source)
uv run sheetsnap run "<URL>" --omr audiveris -o my_score.pdf

# Override ROI manually instead of using a preset
uv run sheetsnap run "<URL>" --roi 0,0,1920,500

# Just produce page images, skip OMR
uv run sheetsnap run "<URL>" --skip-omr

# Try the deep-learning OMR backend
uv run sheetsnap run "<URL>" --omr oemer

# Pass cookies (some B站 videos require login)
uv run sheetsnap run "<URL>" --cookies-file cookies.txt
```

### Preset management

```bash
uv run sheetsnap preset list
uv run sheetsnap preset show bilibili.com_<uploader>
uv run sheetsnap preset delete bilibili.com_<uploader>
```

A preset is auto-keyed by `host + uploader_id`, so all videos from the same
channel/UP share one ROI.

---

## Web UI

```bash
uv run sheetsnap ui
# → http://127.0.0.1:7860
```

Three tabs:

1. **Pick ROI** — paste a URL, load the first frame, drag the x/y/w/h sliders
   to box the sheet-music region, save as a preset.
2. **Run pipeline** — paste a URL, pick the OMR backend, click *Run*, download
   the resulting PDF.
3. **Presets** — list / delete saved presets.

---

## Output layout

Everything lives under `workdir/<video_id>/`:

```
source.mp4              # cached download
pages/page_0001.png ... # deduplicated sheet pages
omr/<backend>/score.musicxml
score_<backend>.pdf
```

Re-running the same URL is cached at every stage.

---

## Tuning frame extraction

| Flag | Default | When to change |
|---|---|---|
| `--fps` | 2.0 | Increase for fast page-turn videos |
| `--min-stable-sec` | 1.0 | Lower if pages flick by quickly |
| `--force-pages` | off | Re-run extraction after changing ROI |

Page dedup uses a perceptual hash (`imagehash.phash`) with a Hamming-distance
threshold of 6. Tweak in `src/sheetsnap/frames.py`
(`FrameExtractConfig.hash_threshold`) if you see over/under-merging.

---

## Known limitations

- **Scrolling scores** are not handled — only static / page-turning layouts.
- **OMR quality** depends heavily on video resolution. 1080p sources work
  noticeably better than 720p.
- **Cross-page measure merging** uses a naïve append. If you see duplicated
  measures, switch backends or post-process the MusicXML in MuseScore.
