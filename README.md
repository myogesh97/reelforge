# ReelForge (spike)

Command-line engine that turns a mixed folder of photos, videos and a song into several
different vertical (1080x1920) reels, beat-aligned, with editable timeline JSON.
No UI beyond a small local viewer. Status: **abandoned prototype, shared as-is**. See `docs/STATUS.md`.

## What it does
1. Analyse once and cache: video sharpness / exposure / motion / shot cuts, photo features, people (YOLOX), scene tags (COCO objects + colour cues), music (beats, downbeat, per-beat intensity, sections, pulse clarity).
2. Plan: candidate segments, moment clustering, places from capture time, bar-grid cut planning, per-reel music windows.
3. Reels: `A_highlights` (fast, peak of song) and themed reels (auto-picked themes such as night out, eats, water).
4. Render with FFmpeg (photos get 9 varied motion styles).

## Requirements
macOS or Linux, Python 3.10+, `ffmpeg` and `ffprobe` on PATH, `pip install -r requirements.txt`.
People detection needs the YOLOX-S ONNX model from opencv_zoo placed in `models/` (not committed).

## Run
```
cd spike
python run_analysis.py  <folder> <out_dir>            # video/photo/music analysis (slow on 4K; resumable via warm.py)
python people.py        <out_dir>/analysis.json <out_dir>/analysis_p.json <cache_dir>
python scene.py         <folder> <scene_cache_dir>
REELFORGE_MUSIC=<song substring> python run_plan.py <out_dir> <out_dir>
python render.py        <out_dir>                     # writes <out_dir>/renders/*.mp4
```
Note: the scene cache must be merged into `analysis.json` as `scene` per video/photo (see git history / `docs/STATUS.md`).

## Viewer
Double-click `viewer/Open Viewer.command` (macOS) or run `python3 viewer/serve.py`.
It lists every `output/*/renders` folder and plays the reels with their stats. It is a local web page, not a native app.

## Music and media
Test media is not in this repo. Do not commit music you have no licence for.

## License
MIT.
