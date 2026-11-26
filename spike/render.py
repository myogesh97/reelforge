"""Stage 3: render a timeline JSON to a 1080x1920 MP4 with FFmpeg. Run on the Mac (VideoToolbox decode)."""
from __future__ import annotations
import json, subprocess, sys, tempfile, time
from pathlib import Path
from common import hwaccel_args, load_json, log, run

W, H, FPS = 1080, 1920, 30
SR = 48000

def sh(cmd):
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError("ffmpeg failed: " + " ".join(map(str, cmd))[:300] + "\n" + p.stderr[-800:])

def nframes(c):
    """Frames for this clip from cumulative timeline positions, so rounding never drifts away from the beat grid."""
    if "tl_start" in c:
        return max(round((c["tl_start"] + c["dur"]) * FPS) - round(c["tl_start"] * FPS), 1)
    return max(int(round(c["dur"] * FPS)), 1)

def oriented_copy(path, out):
    """cv2 applies EXIF orientation like the analysis step does; ffmpeg builds differ, so normalise once here."""
    import cv2
    img = cv2.imread(str(path))
    if img is None:
        raise RuntimeError(f"cannot read photo {path}")
    h, w = img.shape[:2]
    k = min(1.0, 3600 / max(h, w))
    if k < 1.0:
        img = cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
    tmp = out.with_suffix(".src.jpg")
    cv2.imwrite(str(tmp), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return tmp

def video_seg(c, out, hw=True):
    cx = min(max(c.get("cx", 0.5), 0.0), 1.0)
    crop = f"crop={W}:{H}:'max(0,min(iw-{W},iw*{cx:.3f}-{W/2}))':'(ih-{H})/2'"
    if c["kind"] == "video":
        vf = f"scale={W}:{H}:force_original_aspect_ratio=increase,{crop},fps={FPS},setsar=1,format=yuv420p"
        cmd = ["ffmpeg", "-y", "-v", "error", *(hwaccel_args() if hw else []), "-ss", f"{c['src_in']:.3f}", "-t", f"{c['dur']+0.15:.3f}",
               "-i", c["src_path"], "-an", "-vf", vf, "-frames:v", str(nframes(c))]
    else:
        n = nframes(c)
        BW, BH = int(W * 2), int(H * 2)
        bf = max(c.get("beat_s", 0.55) * FPS, 4.0)               # frames per beat
        amp = c.get("amp", 0.11)
        pulse = f"0.04*exp(-7*mod(on,{bf:.3f})/{bf:.3f})"       # beat punch: used by only one style
        P = f"on/{n}"
        style = c.get("motion_style", "push_in")
        xc, yc = "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"
        xr, yd = "(iw-iw/zoom)", "(ih-ih/zoom)"
        if style == "pull_out":
            z, x, y = f"1+{amp}-{amp}*{P}", xc, yc
        elif style == "pan_lr":
            z, x, y = f"1+{amp+0.06}", f"{xr}*{P}", yc
        elif style == "pan_rl":
            z, x, y = f"1+{amp+0.06}", f"{xr}*(1-{P})", yc
        elif style == "tilt_up":
            z, x, y = f"1+{amp+0.06}", xc, f"{yd}*(1-{P})"
        elif style == "tilt_down":
            z, x, y = f"1+{amp+0.06}", xc, f"{yd}*{P}"
        elif style == "drift_diag":
            z, x, y = f"1+{amp}*{P}", f"{xr}*{P}", f"{yd}*{P}"
        elif style == "beat_pop":                               # held still, punches on each beat
            z, x, y = f"1.05+{pulse}", xc, yc
        elif style == "settle":                                 # lands from zoomed-in on the cut, then holds almost still
            z, x, y = f"1+0.015*{P}+0.22*pow(max(0,1-on/{bf*0.9:.3f}),2)", xc, yc
        else:                                                   # push_in
            z, x, y = f"1+{amp}*{P}", xc, yc
        vf = (f"scale={BW}:{BH}:force_original_aspect_ratio=increase,"
              f"crop={BW}:{BH}:'max(0,min(iw-{BW},iw*{cx:.3f}-{BW/2}))':'(ih-{BH})/2',"
              f"zoompan=z='{z}':x='{x}':y='{y}':d={n}:s={W}x{H}:fps={FPS},setsar=1,format=yuv420p")
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(oriented_copy(c["src_path"], out)), "-an", "-vf", vf, "-frames:v", str(n)]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-r", str(FPS), str(out)]
    try:
        sh(cmd)
    except RuntimeError:
        if hw and c["kind"] == "video":
            video_seg(c, out, hw=False)  # fall back to software decode
        else:
            raise

def audio_seg(c, out):
    if c["kind"] == "video" and c.get("src_audio"):
        sh(["ffmpeg", "-y", "-v", "error", "-ss", f"{c['src_in']:.3f}", "-t", f"{c['dur']:.3f}", "-i", c["src_path"], "-vn",
            "-af", f"aresample={SR},aformat=channel_layouts=stereo,afade=t=in:d=0.12,afade=t=out:st={max(c['dur']-0.12,0):.3f}:d=0.12",
            "-c:a", "pcm_s16le", str(out)])
    else:
        sh(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-t", f"{c['dur']:.3f}", "-i", f"anullsrc=r={SR}:cl=stereo", "-c:a", "pcm_s16le", str(out)])

def concat(parts, out, tmp, audio=False):
    lst = tmp / ("a.txt" if audio else "v.txt")
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    sh(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out])

def render(tl_path: Path, out_dir: Path):
    tl = load_json(tl_path)
    name = tl["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        vparts, aparts = [], []
        for i, c in enumerate(tl["clips"]):
            v, a = tmp / f"v{i:03d}.mp4", tmp / f"a{i:03d}.wav"
            video_seg(c, v); audio_seg(c, a)
            vparts.append(v); aparts.append(a)
            log(f"{name}: clip {i+1}/{len(tl['clips'])} ({c['kind']}, {c['file']})")
        concat(vparts, tmp / "video.mp4", tmp)
        concat(aparts, tmp / "src.wav", tmp, audio=True)
        dur = tl["duration"]
        m = tl.get("music")
        final = out_dir / f"{name}.tmp.mp4"
        if m:
            duck = m["duck_gain"]
            vol = "1"
            for c in tl["clips"]:
                if c.get("src_audio") and duck < 1:  # duck music under clips whose own sound is kept
                    vol = f"if(between(t,{c['tl_start']:.3f},{c['tl_start']+c['dur']:.3f}),{duck},{vol})"
            fc = (f"[1:a]atrim=start={m.get('start',0):.3f}:end={m.get('start',0)+dur:.3f},asetpts=PTS-STARTPTS,aresample={SR},aformat=channel_layouts=stereo,"
                  f"volume='{vol}':eval=frame,afade=t=out:st={max(dur-m['fade_out'],0):.3f}:d={m['fade_out']}[m];"
                  f"[0:a][m]amix=inputs=2:normalize=0:duration=first,alimiter=limit=0.9[a]")
            sh(["ffmpeg", "-y", "-v", "error", "-i", tmp / "src.wav", "-i", m["path"], "-i", tmp / "video.mp4", "-filter_complex", fc,
                "-map", "2:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-t", f"{dur:.3f}", "-movflags", "+faststart", final])
        else:
            sh(["ffmpeg", "-y", "-v", "error", "-i", tmp / "video.mp4", "-i", tmp / "src.wav", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-t", f"{dur:.3f}", "-movflags", "+faststart", final])
    pr = json.loads(run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,duration", "-of", "json", final]).stdout)
    v = next(s for s in pr["streams"] if s["codec_type"] == "video")
    assert (v["width"], v["height"]) == (W, H) and any(s["codec_type"] == "audio" for s in pr["streams"]), "output verification failed"
    final.replace(out_dir / f"{name}.mp4")
    log(f"{name}: DONE in {time.time()-t0:.0f}s, {pr['streams'][0].get('duration')}s video")

if __name__ == "__main__":
    out = Path(sys.argv[1])
    only = sys.argv[2:] 
    for p in sorted(out.glob("timeline_*.json")):
        if only and not any(o in p.name for o in only):
            continue
        render(p, out / "renders")
