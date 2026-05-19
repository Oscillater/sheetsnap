# sheetsnap

Turn a piano-tutorial video (Bilibili / YouTube / anything `yt-dlp` supports)
into printable sheet music.

`sheetsnap` watches the video frame-by-frame, finds the sheet-music region,
cuts out each grand-staff system, dedups the same system across pages, and
hands the result either to an OMR engine (for editable **MusicXML / PDF**)
or directly to an image composer (for a **visually identical PDF** with no
transcription errors).

> **Status:** early. Best on "writing-animation" / page-turn style videos.
> Continuous-scroll layouts are on the roadmap.

---

## Why two output paths?

| Path | What you get | When to use |
|---|---|---|
| `audiveris` / `oemer` → MusicXML → PDF | Editable, transposable, MIDI-able | You'll re-engrave or import into a DAW |
| `compose_pdf` → image-stacked PDF | Pixel-perfect rendering, zero OMR errors | You just want to read & play |

OMR has a hard accuracy ceiling on low-resolution video frames; the image
path bypasses it entirely.

---

## Install

Python deps are managed with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/<you>/sheetsnap
cd sheetsnap
uv sync
```

External tools (only needed for the OMR path):

| Tool | Why | Env override |
|---|---|---|
| [Audiveris 5.x](https://github.com/Audiveris/audiveris) (Java) | OMR backend | `SHEETSNAP_AUDIVERIS` |
| JDK 17+ | required by Audiveris | — |
| [MuseScore 4](https://musescore.org/) | MusicXML → PDF | `SHEETSNAP_MUSESCORE` |
| [Tesseract](https://github.com/tesseract-ocr/tesseract) `tessdata` | Audiveris text OCR | `TESSDATA_PREFIX` |

The image-PDF path (`compose_pdf`) has no external dependencies.

---

## Quickstart

```bash
# 1. Pick a region of interest on the first frame (saves a per-channel preset)
uv run sheetsnap ui              # → http://127.0.0.1:7860

# 2. Run the full pipeline
uv run sheetsnap run "https://www.bilibili.com/video/BVxxxxxxxxxxx"

# Variants
uv run sheetsnap run <URL> --omr audiveris    # default
uv run sheetsnap run <URL> --omr oemer        # deep-learning OMR
uv run sheetsnap run <URL> --skip-omr         # stop after page extraction
uv run sheetsnap run <URL> --cookies-file cookies.txt   # high-quality Bilibili streams

# Image-stacked PDF (no OMR)
uv run python -m sheetsnap.compose_pdf workdir/<video_id>/systems score.pdf 6
#                                              ^^^                          ^
#                                              systems dir                  rows per A4 page
```

Re-running the same URL is cached at every stage.

---

## Output layout

```
workdir/<video_id>/
├── source.mp4                  # cached download
├── pages/                      # deduplicated full-page snapshots
│   ├── page_0001.png
│   └── manifest.json           # page → video timestamp
├── systems/                    # one PNG per grand-staff system, in score order
│   ├── system_0001.png
│   └── manifest.json
├── omr/<backend>/
│   ├── per_page/               # raw per-system MusicXML
│   └── score.musicxml          # merged + renumbered + relaid out
├── score_<backend>.pdf         # OMR path output
└── score_visual.pdf            # image-stacked output
```

---

## How it works

```
URL ──► download (yt-dlp)
     ──► extract_pages (2 fps, perceptual-hash dedup, "looks like sheet?" filter)
     ──► systems.detect_systems (band-projection grand-staff detection)
     ──► continuity.build_system_stream
            ├─ popup detector (staff-line absence test)  → skip overlay-corrupted slices
            ├─ SMART2 slicing (CC-based neighbor erasure) → keep glissando, drop bleed
            └─ phash dedup (full + masked, page-anchored insertion)
     ──► OMR backend per system   ──► XML-level merger
                                 ┊                                  ──► PDF
                                 └──► or compose_pdf (image stack)
```

Highlights:

- **Per-system OMR**, not per-page. Audiveris does best when fed one grand staff
  at a time — multi-system input gets misread as parallel voices.
- **SMART2 slicing** uses connected-component analysis to crop each system so
  that off-staff ledger notes / glissandos stay with their own staff and the
  neighbor's notes get erased — fixes both *clipped extremes* and *bleed-in*.
- **Popup-tolerant dedup** detects iOS-style notification banners by the
  absence of long horizontal staff lines in the top region and drops the
  contaminated slice, letting recovery dense-sample for a clean instance.

---

## Tuning

Frame extraction (`src/sheetsnap/frames.py:FrameExtractConfig`):

| Setting | Default | Tweak when |
|---|---|---|
| `fps` | 2.0 | Animations turn pages faster than 0.5 s |
| `min_stable_sec` | 1.0 | Pages flick by < 1 s |
| `hash_threshold` | 10 | You see duplicates or unwanted splits |

System detection (`src/sheetsnap/systems.py`): tuned for piano grand staff.
Change `STAFF_HEIGHT_FRAC`, `GRAND_GAP_TOL`, `RIGHT_FILL_MIN` for non-piano
layouts.

System dedup (`src/sheetsnap/continuity.py`):

| Setting | Default | Effect |
|---|---|---|
| `SYS_HASH_THRESHOLD` | 18 | Higher → more aggressive dedup |
| `RECOVERY_FPS` | 8.0 | Dense-sample rate when gap detected |

---

## Roadmap / known limits

- **Scrolling sheets**: current pipeline assumes static pages. The plan is
  measure-level phash dedup so a scrolling layout's same measure across frames
  collapses to one entry.
- **Non-piano staves**: hard-coded `n_staves == 2`. Lift to make solo violin /
  vocal scores work.
- **Handwritten / sketchy notation**: OMR engines can't transcribe; the
  image-PDF path still works fine.
- **OMR ceiling**: even at 1080p source, Audiveris / oemer top out around 80 %
  note accuracy. Treat the MusicXML output as a *first pass*, not ground truth.

---

## Contributing

Issues and PRs welcome. The code is intentionally light on abstraction so it's
easy to fork and adapt to another video style — most assumptions are localized
to a handful of constants at the top of each module.

## License

MIT. See `LICENSE`.
