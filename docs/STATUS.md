# Status and honest notes (2026-11-26)

## Works
- Beat-aligned cut planning, bar grid, per-reel music windows, pulse gate against spoken/ambient sections.
- Photo motion styles, EXIF orientation, exact frame counts.
- Person detection steering the crop; scene tagging; themed reels that end when the theme runs out.
- Reel A (fast, peak of song) was the only one the author rated as good.

## Known weak
- Bar start (downbeat) unconfirmed for both test songs; click tracks were generated but never judged. Planned: `spike/downbeat_override.json` mapping song name to shift.
- Same-place grouping uses capture time and colour histograms; repeated events (restaurant, concert) still repeat. Needs visual embeddings.
- Themed reels are thematic piles, not stories: no time ordering, no narrative.
- Junk photos (screens, AI art, selfies) are not filtered.
- "Rare clean sound" (natural audio) and captions not built. Reels are song only.
- Theme rules are hand-written (objects + colour); blue stage light can read as water.
- ffmpeg in the dev VM ignored EXIF, so photos are oriented via OpenCV.

## Ideas if resumed
Local embeddings (CLIP/Core ML) for grouping and themes, whisper.cpp for speech detection, Rust core, LGPL FFmpeg build for shipping.

## Env vars
`REELFORGE_MUSIC` force a track by name substring; `REELFORGE_DOWNBEAT_SHIFT`; `REELFORGE_PIN_A` keep an existing A timeline.
