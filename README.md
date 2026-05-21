# sheetsnap

Turn a piano-tutorial video (Bilibili / YouTube / anything `yt-dlp` supports)
into printable sheet music.

`sheetsnap` watches the video, tracks the playback cursor across the sheet,
cuts every measure as cursor crosses each barline, and lays the resulting
measure images out as a printable PDF — in the order they were actually
played.

> **Status:** the cursor-trajectory pipeline works on three reference
> videos (Synthesia-style scroll, page-jump multi-system, single-system
> with Synthesia keyboard). Multi-page screen recordings of notation
> software (MuseScore etc.) are not yet supported.

---

## Two pipelines

| Pipeline | What it does | Best for |
|---|---|---|
| **`measures` (cursor-trajectory)** | Tracks the cursor, detects per-row barlines, emits one image per measure in playback order | Videos with a visible playback cursor (Synthesia, writing-animation, scroll) |
| **`omr` (legacy page-stack)** | Dedups full-page snapshots, runs Audiveris/oemer per system, outputs MusicXML + PDF | Videos that show static pages with no cursor, when you want editable output |

The two paths share the download / ROI / cursor utilities but produce
different output formats. The OMR path also still feeds into
`compose_pdf.systems_to_pdf` for an OMR-free visual PDF.

---

## Install

Python deps are managed with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/<you>/sheetsnap
cd sheetsnap
uv sync
```

External tools — **only needed for the legacy OMR path**:

| Tool | Why | Env override |
|---|---|---|
| [Audiveris 5.x](https://github.com/Audiveris/audiveris) (Java) | OMR backend | `SHEETSNAP_AUDIVERIS` |
| JDK 17+ | required by Audiveris | — |
| [MuseScore 4](https://musescore.org/) | MusicXML → PDF | `SHEETSNAP_MUSESCORE` |
| [Tesseract](https://github.com/tesseract-ocr/tesseract) `tessdata` | Audiveris text OCR | `TESSDATA_PREFIX` |

The cursor-trajectory + image-PDF paths have no external dependencies.

---

## Quickstart — cursor pipeline (recommended)

The cursor pipeline is currently driven by `_spike_measures.py`. Add your
video to the `CASES` list with an ROI (the sheet-music area of the
frame) and run:

```bash
uv run python _spike_measures.py
```

Output per video (`workdir/<video_id>/`):

```
source.mp4                       # downloaded video
measures/
    measure_0001.png             # one image per measure, in playback order
    ...
    sequence.json                # idx, t_emit, scene_idx, gs_idx, interval_idx, phash
score_measures.pdf               # measures packed row-major into A4 pages
```

For visual debug of how the algorithm sees each scene:

```bash
uv run python _dump_scene_debug.py
# → workdir/<video_id>/debug_scenes/scene_NNN_tNN/
#     full_annot.png  (snapshot with yellow grand-staff boxes + red barlines)
#     row_0.png       (each row cropped, with barlines marked)
#     row_0_measures/measure_00.png  (each individual measure)
```

## Quickstart — legacy OMR pipeline

```bash
uv run sheetsnap ui              # ROI picker → http://127.0.0.1:7860
uv run sheetsnap run "<URL>"
uv run sheetsnap run "<URL>" --omr audiveris   # default
uv run sheetsnap run "<URL>" --omr oemer       # deep-learning OMR
uv run sheetsnap run "<URL>" --skip-omr        # stop after page extraction
uv run sheetsnap run "<URL>" --cookies-file cookies.txt
```

Re-running the same URL is cached at every stage.

---

## How the cursor pipeline works

```
URL ──► download (yt-dlp)
     ──► cursor.calibrate
     │       Detect static UI elements (titles, clefs drawn in cursor color)
     │       so they don't get confused with the moving playback cursor.
     │
     ──► trajectory.analyze_trajectory
     │       Sample frames at 6 fps, detect cursor per frame, segment into
     │       scenes by cursor-x backjump. Each scene picks a representative
     │       snapshot (cursor's rightmost reach).
     │
     ──► barlines.find_grand_staff_rows  (per scene snapshot)
     │       For each grand staff in the snapshot:
     │         - find treble + bass via row-bucket coverage
     │         - the inter-staff gap is the inspection region
     │         - a column with ≥85 % ink fraction in the gap = barline
     │       Returns a list of GrandStaffRow, one per row visible.
     │
     ──► measures.emit_measure_sequence
     │       For each cursor sample (t, x, gs_idx):
     │         which barline interval does cursor.x fall in?
     │       On every interval change → emit the measure being left.
     │       On scene boundary → phash-compare last-old-measure vs
     │         first-new-measure: scroll overlap (skip emit) vs page jump (emit).
     │       Back-fill leading intervals on scene 0 (intro) and on jump
     │         boundaries (new musical material).
     │
     ──► measures.save_measures + compose_pdf.measures_to_pdf
             measure_NNNN.png + sequence.json + score_measures.pdf
```

Why this design:

- **Cursor as the music clock.** Pixels lie (same music renders differently
  across frames); time is video-specific (scroll vs page-jump have different
  pacing). The cursor is the one signal that's invariant across both — it
  marks "currently playing" and crosses a barline exactly once per measure.
- **Per-row grand staff detection.** Multi-system snapshots are common
  (BV1964 has 3 stacked systems). Each row gets its own y-range and its own
  barlines list. Cursor.y routes to the correct row.
- **Self-adaptive clustering.** Staff-line spacing `s` is measured from the
  data; cluster thresholds (within-staff, treble-bass, system-system) are
  multiples of `s`. This handles both spacious (BV1964 `s≈15`) and compressed
  (BV1Dq4 `s≈2`) layouts without per-video tuning.
- **phash scroll/jump disambiguation.** At every scene boundary the last
  measure of the old scene is compared against the first measure of the new
  scene. Visually identical → it was just a scroll, don't duplicate.
  Different → it was a jump or page turn, both emit.

---

## How the legacy OMR pipeline works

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

---

## Tuning

Most cursor-pipeline parameters are self-adapting from the video, but a
few constants are at the top of each module:

| Where | Constant | Purpose |
|---|---|---|
| `cursor.py` | `_H_LO/_HI`, `_S_LO/_HI`, `_V_LO` | HSV mask for cursor color (default = Synthesia cyan) |
| `cursor.py` | `_MIN_AREA`, `_MIN_H_PX`, `_MIN_ASPECT` | Cursor shape gates — lowered to 25/14/0.8 to support thin 1-px cursors |
| `barlines.py` | `INK_THRESH` | Faint staff lines need lower (180 default; lower if greyscale faint) |
| `barlines.py` | `DEFAULT_GAP_FILL_FRAC` | Column ink fraction in inter-staff gap to call it a barline |
| `barlines.py` | `DEFAULT_LEFT_MARGIN_PX` | Skip leftmost N px past `sheet_left` (brace area) |
| `measures.py` | `DEFAULT_SCROLL_OVERLAP_HAMMING` | phash distance threshold for scroll-overlap detection |
| `_spike_measures.py` | `fps` | 4 default; raise to 6-8 if scenes are very short |

Legacy OMR pipeline tuning (`src/sheetsnap/continuity.py`, `frames.py`,
`systems.py`) is unchanged.

---

## Tested on

| Video | Layout | Cursor | Measures detected | Notes |
|---|---|---|---|---|
| BV1964y127CY | Full-frame, 3 stacked systems | Highlight 50×44 | 255 | Page-jump multi-system |
| BV1kbqBBqEBy | Top-strip sheet + Synthesia roll | Thin bar 1×35 | 129 | Required `_MIN_AREA = 25` |

---

## TODO

### Engineering

- [ ] **Streaming frame processing.** `trajectory.analyze_trajectory` currently
      holds every sampled frame's image in memory; at 1080p × 6 fps × 4 min
      that's ~12 GB and OOMs. Refactor to a single-pass iterator that only
      keeps each scene's representative frame (cursor.x maximum so far).
- [ ] **Pipeline integration.** Wire the cursor pipeline into `sheetsnap run`
      as `--mode cursor`. Right now it only runs via `_spike_measures.py`.
- [ ] **Multi-page (x, y) cursor routing.** Each `GrandStaffRow` already
      carries its barlines x-range; routing should use both cursor.y AND
      cursor.x so MuseScore-style snapshots (3 pages side-by-side) work.
- [ ] **Partial system fallback.** When a grand staff's bass extends past the
      frame, only its treble cluster is detected and the whole row is dropped.
      Recover by pairing a lone treble with a virtual bass at frame bottom.

### Auto-tuning / UX

- [ ] **`--cursor-bbox` flag.** User clicks once on the cursor in any frame;
      derive HSV range + shape directly. Eliminates 80 % of per-video cursor
      tuning (`_MIN_AREA`, hue gates, etc.) and gives a hint for the sheet ROI.
- [ ] **`--n-measures` flag for hill-climb tuning.** When the user knows the
      total measure count, sweep `fps / gap_fill_frac / grand_staff_gap_mult /
      ink_thresh` to minimize `|detected - expected|`. Turns blind tuning into
      a single-number optimization target.
- [ ] **Auto-ROI detection.** Scan the first ~30 s for the y-band with the
      highest density of long horizontal lines (= the staff area) and
      auto-set ROI. User just pastes the URL.
- [ ] **Cascade cursor calibration.** Strict default → if 0 candidates,
      retry with looser `_MIN_AREA / _MIN_H_PX / _MIN_ASPECT`. Last resort:
      ask user to mark cursor manually.
- [ ] **Self-check warnings.** After emitting measures, run sanity checks
      (sequence too short relative to video duration, all measures identical
      phash, etc.) and warn the user *before* they discover bad output.

### Layout / output PDF

- [ ] **Row-aligned widths.** Currently measures pack greedily into rows of
      whatever-fits. Align widths within a row (or even per-system) so the
      output reads like real sheet music instead of an irregular collage.
- [ ] **Clef + key signature header per row.** The leftmost ~30 px of each
      scene is dropped (brace + clef + keysig area). Output PDF should
      synthesize a header strip at the start of each PDF row so readers
      know what key/clef they're looking at.
- [ ] **Page + measure numbering.** Currently sequence.json has indices but
      the PDF has no labels. Add measure-number labels on first measure of
      each row + page numbers in footer.
- [ ] **Section / repeat annotations.** Cluster all measures by phash;
      sections that repeat verbatim later in the piece could be marked with
      a "= measures N..M" footnote on the second occurrence, instead of
      pretending they're new.
- [ ] **Adaptive measure height.** Fixed `row_h=220 px` works for the test
      videos but is wrong for very-dense or very-sparse pieces. Scale by
      detected grand-staff height.

### Quality / testing

- [ ] **Test fixtures.** Pin the known bugs that have already bitten us:
      scene-0 back-fill, detection-gap recovery, scroll-vs-jump phash,
      `y_top = treble_top` (not bottom). One small fixture image per test.
- [ ] **Smoke tests with expected measure counts.** `test_bv1964_yields_~250`,
      `test_bv1kbq_yields_~122`. Catches parameter regressions immediately.
- [ ] **Visual diff vs SOTA.** Compare `score_measures.pdf` against the
      legacy `score_visual_480p.pdf` page-by-page; flag missing measures
      or duplicated runs.

---

## Contributing

Issues and PRs welcome. The code is intentionally light on abstraction so
it's easy to fork and adapt to another video style — most assumptions are
localized to a handful of constants at the top of each module.

## License

MIT. See `LICENSE`.
