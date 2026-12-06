# 06 – Dashboard, presentation deck and explainer video (T-DEL-3, T-DEL-4, T-DEL-5)

Research agent: dashboard / presentation / video. Date: 2026-10-31.
Every claim is tagged **VERIFIED** (I ran it in this container), **SOURCED** (URL listed under Sources) or **UNCERTAIN**.
Spike code and outputs are in the repo (paths below, prefix `$V` =
`spikes/viz`).
Nothing in the repo was changed except this file.

Changes to the brief after it was written: (1) the demo and video may also be produced on a MacBook Pro (Apple M4 Pro, macOS), so macOS support is
covered for every recommended tool (section 5). (2) Presentations are on **Dec 1, 2026**, so the deck, dashboard and video must be ready by then. Every recommendation below picks the
lowest-risk option.

---

## 1. Recommendations (TL;DR)

| Deliverable | Recommendation | Why (evidence) |
|---|---|---|
| **T-DEL-3 dashboard** | A **single self-contained static HTML file** generated from any trace by a ~20-line Python builder. It uses the Plotly.js copy bundled with the `plotly` package, the trace is inlined, and a small JS glue layer adds the time slider. There is no server, and it opens from `file://`. | VERIFIED: it replays the synthetic run with a slider/play button. It shows map + coverage heatmap + 60 s trails + tags vs ground truth + NFZ, coverage(t), robustness(t) for 4 specs with a synchronized cursor and fault-event markers, plus an event log. There is also a file picker to load any other trace JSON. `window.seekTime(t)` allows deterministic headless screenshots. One command builds it (`python build_dashboard.py trace.json dashboard.html`), the output is 4.9 MB, and no network is needed. The same file drops into the deck as an iframe. |
| Optional second viewer | **Rerun** (`rerun-sdk` 0.41.0, MIT/Apache-2.0) `.rrd` file for richer exploration (3D, zoom, entity tree). | VERIFIED: a 0.4 MB `.rrd` with a `sim_time` timeline renders in the bundled web viewer, headless via SwiftShader WebGL2, from a static HTTP server. It is not a single file (43 MB wasm), it needs an HTTP server, `.rrd` files are not stable across versions (SOURCED), and it phones home for telemetry unless disabled. Use it as a team debugging tool, not the graded artifact. |
| **T-DEL-4 deck** | **reveal.js 6.0.2** (MIT), vendored into the repo as a plain folder: `index.html` + `vendor/reveal/` + `media/` (MP4 + dashboard HTML). | VERIFIED: 3-slide sample with an autoplaying local H.264 MP4 and an interactive dashboard iframe. All network requests were blocked during the test, there were **0 blocked requests and 0 page errors**, and the video reached readyState 4 and played. Per-slide PNGs and a PDF were exported headlessly with Playwright. The same folder can go on GitHub Pages if the presentation is online. |
| **T-DEL-5 video** | **matplotlib → ffmpeg** for the mission render, plus **Playwright frame-by-frame capture** of the dashboard, **Kokoro-82M TTS via `kokoro-onnx`** (voice `af_heart`), an **SRT generated from the actual TTS clip durations**, and **ffmpeg** to concatenate, burn in captions (libass) and add a soft `mov_text` track. | VERIFIED: 10 s demo, 1920x1080, 30 fps H.264 + AAC 48 kHz + mov_text subtitle track. ffprobe output and 4 extracted frames below. |
| TTS voice | **Kokoro v1.0 int8 ONNX + `voices-v1.0.bin`**, downloaded from **GitHub releases** (thewh1teagle/kokoro-onnx `model-files-v1.0`). Weights are **Apache-2.0**, the `kokoro-onnx` library is MIT. | VERIFIED download + synthesis (5.3 s of audio in 3.5 s including model load, on CPU). SOURCED licenses. No huggingface.co needed. |

Lowest-risk plan for Dec 1. (a) The **final video render and the dashboard/deck screenshots happen in this Linux container**, where every step is verified. The Mac is used to present (Chrome) and optionally to preview. (b) Avoid Manim and other tools not tested here. Animated diagrams can be reveal.js slides or matplotlib, captured the same way. (c) Lock the trace JSON schema early, because the dashboard, the Rerun converter and the video renderer all read the same file.

---

## 2. Dashboard (T-DEL-3)

### 2.1 Comparison

| Option | Version / license | Replays logged run with time slider | 2D map + trails + heatmap + tags + synced robustness | One command from clean clone | Headless screenshot | Static file for deck | Notes |
|---|---|---|---|---|---|---|---|
| **Static HTML (Plotly.js + glue)** | plotly.py 7.1.0, MIT (VERIFIED `pip show`) | Yes (VERIFIED) | Yes, all panels share one time cursor (VERIFIED) | Yes: `python build_dashboard.py trace.json out.html` (VERIFIED) | Yes, `window.seekTime(t)` + Playwright (VERIFIED, 0 page errors) | **Yes, single 4.9 MB file, works from file://** (VERIFIED, including inside reveal.js iframe) | ~150 lines of JS glue that we own. Any plain browser works. |
| Plotly pure `frames` animation (no custom JS) | same | Yes (built-in slider) | Possible, but every frame duplicates all traces, so the file grows with run length | Yes | Yes | Yes | NOT TESTED. Rejected in favour of the glue approach because a heatmap + 4 trails × 361 frames bloats the file and makes scrubbing slow (UNCERTAIN, not measured). |
| **Rerun** | rerun-sdk 0.41.0, MIT OR Apache-2.0 (VERIFIED) | Yes, native timeline (VERIFIED) | Yes: Points2D, LineStrips2D, Image, Scalars, TextLog, with a blueprint layout (VERIFIED). RGBA alpha of the coverage image rendered as opaque in the web viewer screenshot (VERIFIED, cosmetic). | `python log_rrd.py trace.json mission.rrd && rerun --serve-web mission.rrd` (VERIFIED) | Yes, Chromium with SwiftShader WebGL2 ("Software rasterizer" badge) (VERIFIED). No verified URL parameter to seek to a time (UNCERTAIN). | Partly: copying `index.html`, `re_viewer.js` and `re_viewer_bg.wasm` (43 MB) next to the `.rrd` and opening `index.html?url=mission.rrd` over a static HTTP server works (VERIFIED). It does not work from `file://` (UNCERTAIN, not tested). | Default telemetry: the viewer contacted `tel.rerun.io` and `app.rerun.io` (blocked here, harmless). Disable with `rerun analytics disable` (VERIFIED). `.rrd` files are not stable across versions, so pin the version (SOURCED). |
| Foxglove | Foxglove 2.0 discontinued the open-source Studio edition (SOURCED). The last OSS npm `@foxglove/studio` is 2.4.0, MIT (VERIFIED `npm view`). The OSS fork **Lichtblick** is MPL-2.0 (`@lichtblick/suite` 1.30.0, VERIFIED `npm view`). | Yes (MCAP/ROS) | Robotics-oriented panels. Coverage heatmap and STL plots would need custom panels. | Heavy (desktop app or self-hosted web build) | Possible | No | NOT TESTED. Licensing churn plus a ROS/MCAP focus makes it a poor fit for a non-ROS sim. |
| Streamlit | n/a | Yes (slider widget) | Yes, via Plotly charts | `streamlit run app.py` | Yes, with a server running | **No**: needs a live Python server, so it cannot be embedded offline in the deck | NOT TESTED. Each slider move reruns the script, which makes playback choppy (UNCERTAIN). |
| Plotly Dash | n/a | Yes | Yes (same Plotly figures) | `python app.py` | Yes, with a server running | No (server) | NOT TESTED. Reasonable fallback if server-side computation is ever needed, and it can reuse the same figure code. |
| Panel / HoloViz | n/a | Yes | Yes | `panel serve` | Yes | Static export with `embed=True` precomputes widget states (UNCERTAIN size) | NOT TESTED. |

**Decision:** the static HTML is the graded T-DEL-3 artifact. It meets every criterion, needs no server, is the same file in the deck, and works on any OS with a browser. Rerun is optional for team debugging.

### 2.2 Trace schema used by the spike (proposal for the sim team)
`trace.json` = `meta{seed,map_w,map_h,cell,dt,t_end}`, `nfz[]`, `victims[]` (ground truth), `times[]`,
`drones{id:{role,x[],y[],z[],alive[]}}`, `coverage_frac[]`, `coverage_first_visit[][]` (first-seen time per cell, null = never),
`reachable[][]`, `tags[{t,drone,x,y,conf,victim_id|null}]`, `robustness{spec:[]}`, `events[{t,type,drone,msg}]`.
The spike generator is `$V/gen_trace.py`. It is deterministic (VERIFIED: same seed gives identical sha256). It is **synthetic and not the real sim**, and its robustness values are illustrative, not from a real STL monitor.
Observation: the robustness signals have very different scales (coverage margin ~0.01 vs distances ~50 m). The real dashboard should normalise them or use one small plot per spec.

### 2.3 Commands (VERIFIED)
```bash
python3 -m venv venvs/viz && venvs/viz/bin/pip install numpy matplotlib plotly pandas rerun-sdk kokoro-onnx soundfile piper-tts
venvs/viz/bin/python $V/gen_trace.py 0 $V/trace.json
#  -> wrote trace.json: 361 ticks, 13 tags, final coverage 0.944, min sep rob 10.02, nfz rob 7.79
cd $V/dashboard_static && python build_dashboard.py ../trace.json dashboard.html   # 4.90 MB, plotly.py 7.1.0
node $V/shot.js file://$V/dashboard_static/dashboard.html $V/dashboard_static/shot 60,150,360   # page errors: []
# Rerun
python $V/rerun_spike/log_rrd.py $V/trace.json mission.rrd      # 1.9 s, 405 KB
rerun analytics disable
rerun --serve-web --web-viewer-port 9090 --port 9876 mission.rrd
node $V/rerun_spike/shot_rerun.js "http://127.0.0.1:9090/?url=rerun%2Bhttp%3A%2F%2Flocalhost%3A9876%2Fproxy" out.png 20000
# static-hosted Rerun viewer (no rerun process): copy index.html, re_viewer.js, re_viewer_bg.wasm + mission.rrd, then
python3 -m http.server 8765  ->  http://127.0.0.1:8765/index.html?url=http://127.0.0.1:8765/mission.rrd
```
Playwright (Node) used `require('playwright')` with `chromium.launch()` and no install. For Rerun, the flags `--use-angle=swiftshader --enable-unsafe-swiftshader` gave a WebGL2 adapter on CPU (VERIFIED from console logs).

---

## 3. Presentation deck (T-DEL-4)

### 3.1 Comparison

| Tool | Version / license | Offline | Embeds MP4 | Embeds interactive HTML | Headless PDF/PNG export | Risk |
|---|---|---|---|---|---|---|
| **reveal.js** | 6.0.2, MIT (VERIFIED npm + LICENSE). Requires Node ≥ 22.12 for the npm package (VERIFIED in package.json); the vendored `dist/` folder needs no Node at all. | **Yes, VERIFIED** with all non-file requests blocked: 0 requests attempted | Yes, `<video data-autoplay>` VERIFIED playing (readyState 4) | Yes, `<iframe>` VERIFIED | Yes: `?print-pdf` + Playwright `page.pdf()` VERIFIED, 3 pages. `pdfMaxPagesPerSlide: 1` is needed, otherwise tall slides spill onto extra pages (VERIFIED: 5 pages before the fix). | Lowest: static files, no build step |
| Slidev | @slidev/cli 53.0.0, MIT (VERIFIED) | Build output is a static SPA (SOURCED, secondary) | Yes | Yes (Vue) | Export uses Playwright Chromium (SOURCED, secondary) | Vite/Vue build chain plus a large dependency tree. NOT TESTED. |
| Marp | @marp-team/marp-cli 4.5.1, MIT (VERIFIED) | Yes | Needs `--html` to allow raw HTML (UNCERTAIN detail) | Via raw HTML iframe (UNCERTAIN) | Needs a Chrome/Edge/Firefox install (SOURCED, sources conflict) | Markdown-only is pleasant, but media embedding is a second-class feature. NOT TESTED. |
| Quarto revealjs | quarto-cli MIT (VERIFIED COPYING.md). Separate ~100 MB+ binary from GitHub releases (UNCERTAIN size). | Yes | Yes | Yes | Via decktape/Chrome | An open issue reports `embed-resources` breaking revealjs formatting in 1.9.36/1.10.1 (SOURCED). NOT TESTED. |

### 3.2 Commands (VERIFIED)
```bash
cd $V/deck_reveal && npm init -y && npm install reveal.js@6.0.2
cp -r node_modules/reveal.js/dist deck/vendor/reveal        # vendor into repo: no npm needed at present time
node export_deck.js $PWD/deck $PWD/export                   # PNG per slide + deck.pdf, blocks all network
# -> video state: {"readyState":4,"currentTime":2.35,"paused":false,"w":1920,"h":1080}
# -> saved pdf; slides: 3 ; blocked network requests: [] ; page errors: []
pdfinfo export/deck.pdf   # Pages: 3, Page size: 989.04 x 587.04 pts
```
Deck folder size: 11 MB (reveal dist + MP4 + dashboard). For T-DEL-4 "screenshots of every slide", the same script loops over `Reveal.getTotalSlides()`.
In the PDF, the video slide shows the poster or first frame and the iframe shows its rendered state (VERIFIED visually).

---

## 4. Video pipeline (T-DEL-5)

### 4.1 Components

| Stage | Tool (version, license) | Result |
|---|---|---|
| Sim render | matplotlib 3.11.2 `FFMpegWriter` → libx264 (PSF-style matplotlib license; ffmpeg GPL build) | VERIFIED: 1920x1080, 30 fps, 150 frames in 23.6–24.8 s (~6 fps on 1 core). A 4-min video is ~7,200 frames, roughly 20 min on one core, and can be split into segments across 4 cores. |
| Dashboard capture (preferred) | Playwright: `window.seekTime(t)`, PNG screenshot, pipe to `ffmpeg -f image2pipe` | VERIFIED: deterministic, exact 30 fps, crisp. 150 frames in 38.8 s (~3.9 fps). |
| Dashboard capture (alt.) | Playwright `recordVideo` | VERIFIED: works, but real-time, VP8 WebM at 25 fps (not 30), timing depends on CPU load. Not recommended for the final video. |
| Narration TTS | **kokoro-onnx 0.6.1 (MIT) + Kokoro-82M v1.0 int8 weights (Apache-2.0)**, voice `af_heart` | VERIFIED: 24 kHz mono, CPU only, faster than real time. Model files come from GitHub releases. |
| TTS alternative | piper-tts 1.8.0 (**GPL-3.0-or-later**, VERIFIED pip metadata; repo moved to OHF-Voice/piper1-gpl, SOURCED) + `voice-en-us-lessac-medium` from GitHub release `rhasspy/piper` v0.0.2 | VERIFIED synthesis works (16 kHz, robotic compared with Kokoro). The **Lessac dataset licence is UNCERTAIN**: its licence page www.cstr.ed.ac.uk is blocked here. Newer Piper voices are on huggingface.co (blocked, VERIFIED 403). Not recommended. |
| Not tested | espeak-ng system package (not installed; `kokoro-onnx` bundles espeak-ng via `espeakng-loader`), Coqui/XTTS forks (weights on HF, which is blocked here; Coqui XTTS weights use a non-commercial CPML licence: UNCERTAIN, not checked), Manim CE (MIT, VERIFIED LICENSE; needs cairo/pango; skipped for deadline risk), MoviePy (MIT, VERIFIED LICENCE; not needed because ffmpeg does the assembly) | |
| Captions | SRT generated from the measured TTS clip durations, then burned in with ffmpeg `subtitles` (libass) **and** added as a soft `mov_text` track | VERIFIED. Because the captions come from the narration text, they always match it. |
| Assembly | ffmpeg 6.1.1 (Ubuntu, with libass and libx264) | VERIFIED |

### 4.2 Hands-on result: `$V/video/pipeline_demo_1080p.mp4` (10 s)
```
$ ffprobe -v error -show_entries format=duration:stream=codec_name,width,height,r_frame_rate,sample_rate -of compact pipeline_demo_1080p.mp4
stream|codec_name=h264|width=1920|height=1080|r_frame_rate=30/1
stream|codec_name=aac|sample_rate=48000
stream|codec_name=mov_text            (language=eng)
format|duration=10.000000
volumedetect: mean_volume -22.9 dB, max_volume -0.1 dB
```
Content: 5 s matplotlib render of the mission around the injected scout2 failure (t = 70–130 s), then 5 s dashboard capture (t = 130–250 s), with two Kokoro narration lines (4.25 s and 4.71 s).

Commands (VERIFIED):
```bash
python render_mpl.py ../trace.json seg_sim.mp4 70 130 5
node capture_dashboard.js $V/dashboard_static/dashboard.html seg_dash.mp4 130 250 5
python assemble.py <kokoro_dir> pipeline_demo_1080p.mp4    # TTS -> narration.wav + captions.srt -> ffmpeg (cmd below)
ffmpeg -f concat -safe 0 -i concat.txt -i narration.wav -i captions.srt \
  -filter_complex "[0:v]subtitles=captions.srt:force_style='FontName=DejaVu Sans,FontSize=12,BorderStyle=3,OutlineColour=&H90000000,MarginV=14'[v]" \
  -map "[v]" -map 1:a -map 2:s -c:v libx264 -crf 20 -pix_fmt yuv420p -r 30 -c:a aac -b:a 160k -ar 48000 \
  -c:s mov_text -metadata:s:s:0 language=eng -movflags +faststart -shortest out.mp4
for t in 1 4 6.5 9; do ffmpeg -ss $t -i out.mp4 -frames:v 1 frames/frame_t$t.png; done
```
Lesson learned (VERIFIED): with SRT input, libass scales `FontSize` against a 288-line canvas, so FontSize 22 filled a third of the frame. FontSize 12 looked right at 1080p.
For the real video, keep a bottom caption band free in every layout, because captions currently overlap the plots.

### 4.3 TTS model download (no huggingface.co)
```bash
curl -LO https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx  # 92,361,271 B, sha256 6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb
curl -LO https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin        # 28,214,398 B, sha256 bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d
```
(VERIFIED.) The kokoro-onnx README now points to a `model-files-v1.1` tag for the same file names (SOURCED). v1.0 works. Pin a tag and sha256 in the repo's download script. The full-precision `kokoro-v1.0.onnx` is also on the v1.0 release (URL resolved, VERIFIED; not downloaded).
Kokoro lists 54 voices in `voices-v1.0.bin` (VERIFIED `get_voices()`).
Licence: "kokoro-onnx: MIT, kokoro model: Apache 2.0" (kokoro-onnx README), and "Apache-licensed weights" (hexgrad/kokoro README) (SOURCED). The training-data provenance of individual voices could not be checked because the HF model card is blocked (UNCERTAIN). Disclose the synthetic narration in the AI-use log and in the video credits.

---

## 5. macOS (Apple M4 Pro) support

| Component | macOS arm64 status | Evidence |
|---|---|---|
| Static dashboard HTML | Any modern browser. Tested only in Chromium; Safari/WebKit **not tested** (UNCERTAIN). Present in Chrome to be safe. | VERIFIED in Chromium |
| reveal.js deck | Static files in a browser. H.264/AAC MP4 is the standard Safari/Chrome format. | VERIFIED in Chromium; Safari UNCERTAIN |
| Playwright (screenshots/capture) | On Mac, run `npm i playwright && npx playwright install chromium` (downloads a browser from the Playwright CDN, fine on a normal network). | UNCERTAIN (not run on Mac) |
| rerun-sdk 0.41.0 | `cp311-abi3-macosx_11_0_arm64` wheel on PyPI | VERIFIED (PyPI JSON) |
| kokoro-onnx 0.6.1 | Pure Python, but **`requires_python <3.14,>=3.10`**. On Mac use Python 3.11–3.13, not a Homebrew 3.14. | VERIFIED (PyPI JSON) |
| onnxruntime 1.31.1 | cp311/312/313 `macosx_14_0_arm64` wheels (needs macOS 14+) | VERIFIED (PyPI JSON) |
| espeakng-loader 0.2.4 | `macosx_11_0_arm64` wheel | VERIFIED (PyPI JSON) |
| piper-tts 1.8.0 | `macosx_11_0_arm64` wheel | VERIFIED (PyPI JSON) |
| matplotlib, soundfile | arm64 wheels | VERIFIED (PyPI JSON) |
| **ffmpeg** | **Risk:** the current Homebrew core `ffmpeg` formula (9.0.2) does **not** depend on libass/freetype or pass `--enable-libass`, so the `subtitles` filter (burned-in captions) is unavailable there. Options: (a) the third-party tap `brew install homebrew-ffmpeg/ffmpeg/ffmpeg` depends on libass and passes `--enable-libass` (VERIFIED by reading its formula; you must uninstall core ffmpeg first, SOURCED); (b) the `imageio-ffmpeg` 0.7.0 wheel ships a static ffmpeg. On Linux that binary (7.0.2-static) has `subtitles`, libx264, aac and mov_text (VERIFIED), but whether the **macOS** binary has libass is **UNCERTAIN**; (c) **lowest risk: run the final assembly in this Linux container** (fully VERIFIED). | Formula files read via raw.githubusercontent.com |

---

## 6. Risks and mitigations

| Risk | Mitigation |
|---|---|
| The trace schema from the sim differs from the spike schema | Agree on the schema in 2.2 now. The builder, renderer and Rerun converter all read only `trace.json`. |
| Dashboard performance on long or large runs (Plotly restyle on each tick, heatmap grid size) | Spike: 361 ticks, 40×40 grid, smooth. For large maps, downsample the coverage grid and trail points. UNCERTAIN beyond this size. |
| Robustness signals at very different scales | One subplot per spec, or normalised robustness. |
| Rerun version drift breaks `.rrd` | Pin `rerun-sdk==0.41.0`. Rerun is optional anyway. |
| Captions overlap plot content | Reserve a caption band in the video layout. Keep soft subs too. |
| Mac ffmpeg lacks libass | Do the final render in Linux, or use the homebrew-ffmpeg tap (section 5). |
| 4-min render time | ~20 min matplotlib + ~30 min dashboard capture single-threaded (extrapolated from the measured fps). Render segments in parallel. Well within the Dec 1 schedule. |
| TTS voice licence / provenance | Kokoro Apache-2.0 (SOURCED). Avoid Piper Lessac (licence UNCERTAIN). Disclose synthetic voice. |
| Deck served online | The same static folder works on GitHub Pages. Keep MP4 < 100 MB (GitHub file limit; a 4-min 1080p video at ~1 Mbps is ~30 MB, estimate). |

## 7. Domains

Nothing essential needs a new domain. Everything above used GitHub releases, raw.githubusercontent.com, PyPI and npm.
Optional only: `huggingface.co` (other Kokoro/Piper voices, model cards) and `www.cstr.ed.ac.uk` (to verify the Lessac voice licence).
Blocked during tests and harmless: `tel.rerun.io`, `app.rerun.io` (Rerun telemetry/examples) and `fonts.googleapis.com` (Rerun viewer font preconnect).

## 8. Produced artifacts (absolute paths)
- Dashboard: `$V/dashboard_static/dashboard.html`; screenshots `$V/dashboard_static/shot_t60.png`, `shot_t150.png`, `shot_t360.png`
- Rerun: `$V/rerun_spike/mission.rrd`; screenshots `$V/rerun_spike/rerun_web_live.png`, `$V/rerun_spike/rerun_web_static.png`
- Video: `$V/video/pipeline_demo_1080p.mp4`, `$V/video/captions.srt`, `$V/video/narration.wav`; frames `$V/video/frames/frame_t1.png`, `frame_t4.png`, `frame_t6.5.png`, `frame_t9.png`
- Deck: `$V/deck_reveal/deck/index.html`; export `$V/deck_reveal/export/slide_1.png`, `slide_2.png`, `slide_3.png`, `$V/deck_reveal/export/deck.pdf`. (`$V/deck_reveal/out/` is a superseded first export with the 5-page PDF bug. Deletion was blocked by a safety check, so ignore that folder.)
- TTS samples: `$V/tts/kokoro_test.wav`, `$V/tts/piper_test.wav`
- Scripts: `gen_trace.py`, `shot.js`, `dashboard_static/{build_dashboard.py,template.html}`, `rerun_spike/{log_rrd.py,shot_rerun.js}`, `video/{render_mpl.py,capture_dashboard.js,record_dashboard.js,assemble.py}`, `deck_reveal/export_deck.js`

Environment (VERIFIED): Node v22.23.4, npm 10.9.9, Python 3.13.18, ffmpeg 6.1.1-3ubuntu5 (libass, libx264), Playwright Chromium 1243, plotly 7.1.0, matplotlib 3.11.2, numpy 2.5.4, rerun-sdk 0.41.0, kokoro-onnx 0.6.1, onnxruntime 1.31.1, piper-tts 1.8.0, reveal.js 6.0.2.

## 9. Sources
- Foxglove 2.0 open-source changes: https://discourse.openrobotics.org/t/foxglove-2-0-integrated-ui-new-pricing-and-open-source-changes/36583
- Lichtblick licence (MPL-2.0): https://raw.githubusercontent.com/lichtblick-suite/lichtblick/develop/LICENSE
- Rerun licences: https://raw.githubusercontent.com/rerun-io/rerun/main/LICENSE-MIT , https://raw.githubusercontent.com/rerun-io/rerun/main/LICENSE-APACHE
- Rerun JS web viewer (rrd URL, version matching, cross-version stability): https://ref.rerun.io/docs/js/stable/web-viewer/index.html , https://npmjs.com/package/@rerun-io/web-viewer , https://github.com/rerun-io/rerun/pull/3946
- kokoro-onnx README / licence / model-file URLs: https://raw.githubusercontent.com/thewh1teagle/kokoro-onnx/main/README.md , https://raw.githubusercontent.com/thewh1teagle/kokoro-onnx/main/LICENSE
- Kokoro "Apache-licensed weights": https://raw.githubusercontent.com/hexgrad/kokoro/main/README.md , https://raw.githubusercontent.com/hexgrad/kokoro/main/LICENSE
- Piper moved to GPL repo: https://github.com/rhasspy/piper , https://raw.githubusercontent.com/OHF-Voice/piper1-gpl/main/COPYING
- Lessac voice model card (licence link, not reachable): https://www.cstr.ed.ac.uk/projects/blizzard/2013/lessac_blizzard2013/license.html
- espeak-ng GPL-3.0: https://raw.githubusercontent.com/espeak-ng/espeak-ng/master/COPYING
- reveal.js licence: https://raw.githubusercontent.com/hakimel/reveal.js/master/LICENSE ; PDF export docs: https://revealjs.com/pdf-export/
- Slidev licence: https://raw.githubusercontent.com/slidevjs/slidev/main/LICENSE ; Slidev export discussion: https://github.com/slidevjs/slidev/discussions/2528 ; comparison: https://www.pkgpulse.com/guides/slidev-vs-marp-vs-revealjs-code-first-presentations-2026
- Marp CLI licence: https://raw.githubusercontent.com/marp-team/marp-cli/main/LICENSE ; Marp vs reveal.js: https://dev.classmethod.jp/en/articles/marp-vs-revealjs-markdown-presentation-tools-comparison/
- Quarto licence: https://raw.githubusercontent.com/quarto-dev/quarto-cli/main/COPYING.md ; embed-resources issue: https://github.com/quarto-dev/quarto-cli/issues/14293
- Manim CE licence: https://raw.githubusercontent.com/ManimCommunity/manim/main/LICENSE ; MoviePy licence: https://raw.githubusercontent.com/Zulko/moviepy/master/LICENCE.txt
- Homebrew core ffmpeg formula: https://raw.githubusercontent.com/Homebrew/homebrew-core/main/Formula/f/ffmpeg.rb ; homebrew-ffmpeg tap: https://raw.githubusercontent.com/homebrew-ffmpeg/homebrew-ffmpeg/main/README.md , https://raw.githubusercontent.com/homebrew-ffmpeg/homebrew-ffmpeg/main/Formula/ffmpeg.rb
- imageio-ffmpeg: https://raw.githubusercontent.com/imageio/imageio-ffmpeg/master/README.md ; PyPI JSON API for wheel tags: https://pypi.org/pypi/<package>/json
