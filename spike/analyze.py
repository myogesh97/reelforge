"""Stage 1: analyse every file once and cache the result.

Honest limits of this spike:
- Sharpness / exposure / motion are crude signals, not a quality model.
- "sound" means prominent mid-band audio (speech, singing, cheering). It does NOT tell speech from singing.
- Beats come from librosa; downbeats/phrases are a heuristic (every 4th beat / every 4 bars).
- No faces/subjects, no semantic understanding. Visual similarity = colour histograms only.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from common import (AUDIO_EXT, capture_time, classify, ffprobe, file_sig, hwaccel_args, load_json,
                    log, save_json)

SAMPLE_FPS = 4
DT = 1.0 / SAMPLE_FPS
PROXY_W = 320
CUT_THRESHOLD = 0.9  # L1 distance between consecutive colour histograms that we call a shot cut


def _even(x):
    return int(round(x / 2.0)) * 2


def _display_dims(v):
    w, h = int(v["width"]), int(v["height"])
    rot = None
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = sd["rotation"]
    if rot is None:
        try:
            rot = float((v.get("tags") or {}).get("rotate", 0))
        except ValueError:
            rot = 0
    if abs(int(rot)) % 180 == 90:
        w, h = h, w
    return w, h


def decode_frames(path, w, h, fps, hw=True):
    cmd = ["ffmpeg", "-v", "error", *(hwaccel_args() if hw else []), "-i", str(path), "-an", "-sn",
           "-vf", f"fps={fps},scale={w}:{h}:flags=area", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0 and hw and hwaccel_args():
        return decode_frames(path, w, h, fps, hw=False)
    buf = np.frombuffer(p.stdout, np.uint8)
    n = len(buf) // (w * h * 3)
    return buf[: n * w * h * 3].reshape(n, h, w, 3)


def frame_features(frames):
    n, H, W, _ = frames.shape
    idx = np.arange(W, dtype=np.float32)
    f = {k: [] for k in ("sharp", "lum", "dark", "bright", "motion", "cx")}
    hists = []
    prev = None
    for fr in frames:
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        gf = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.5)
        f["sharp"].append(float(cv2.Laplacian(g, cv2.CV_64F).var()))
        f["lum"].append(float(g.mean()))
        f["dark"].append(float((g < 25).mean()))
        f["bright"].append(float((g > 245).mean()))
        # gradient-energy centroid (where the detail is)
        gx = cv2.Sobel(gf, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(gf, cv2.CV_32F, 0, 1)
        col = np.sqrt(gx * gx + gy * gy).mean(axis=0) ** 2
        cxg = float((col * idx).sum() / col.sum() / W) if col.sum() > 1e-6 else 0.5
        if prev is None:
            motion, cxm = 0.0, None
        else:
            d = np.abs(gf - prev)
            motion = float(d.mean() / 255.0)
            c = d.mean(axis=0)
            cxm = float((c * idx).sum() / c.sum() / W) if (motion > 0.006 and c.sum() > 1e-6) else None
        focus = cxm if cxm is not None else cxg
        f["motion"].append(motion)
        f["cx"].append(0.65 * focus + 0.35 * 0.5)  # crude subject centre, pulled toward the middle
        hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256]).flatten()
        hists.append(h / max(h.sum(), 1e-9))
        prev = gf
    if len(f["motion"]) > 1:
        f["motion"][0] = f["motion"][1]
        f["cx"][0] = f["cx"][1]
    hists = np.array(hists)
    cuts = [0]
    for i in range(1, len(hists)):
        if np.abs(hists[i] - hists[i - 1]).sum() > CUT_THRESHOLD:
            cuts.append(i)
    return f, hists, cuts


def audio_activity(path, n_samples):
    """Per-0.25s 'prominent mid-band sound' score in [0,1], plus loudness in dB."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]
    p = subprocess.run(cmd, capture_output=True)
    y = np.frombuffer(p.stdout, np.float32)
    blk = int(16000 * DT)
    sound, rms = [], []
    win = np.hanning(blk)
    freqs = np.fft.rfftfreq(blk, 1 / 16000)
    mid = (freqs >= 300) & (freqs <= 3400)
    low = freqs < 150
    for i in range(n_samples):
        b = y[i * blk:(i + 1) * blk]
        if len(b) < blk:
            b = np.pad(b, (0, blk - len(b)))
        db = 10 * np.log10(float((b ** 2).mean()) + 1e-10)
        e = np.abs(np.fft.rfft(b * win)) ** 2
        tot = e.sum() + 1e-12
        ratio, lowr = e[mid].sum() / tot, e[low].sum() / tot
        s = np.clip((db + 45) / 25, 0, 1) * np.clip((ratio - 0.35) / 0.35, 0, 1) * (1 - np.clip((lowr - 0.4) / 0.4, 0, 1))
        sound.append(float(s))
        rms.append(float(db))
    return sound, rms


def analyze_video(path: Path):
    info = ffprobe(path)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    has_audio = any(s["codec_type"] == "audio" for s in info["streams"])
    W, H = _display_dims(v)
    eh = _even(PROXY_W * H / W)
    frames = decode_frames(path, PROXY_W, eh, SAMPLE_FPS)
    feats, hists, cuts = frame_features(frames)
    n = len(frames)
    if has_audio:
        sound, rms = audio_activity(path, n)
    else:
        sound, rms = [0.0] * n, [-90.0] * n
    ts, ts_src = capture_time(path, info)
    num, den = v.get("r_frame_rate", "0/1").split("/")
    return {
        "kind": "video", "path": str(path), "name": path.name, "duration": float(info["format"]["duration"]),
        "w": W, "h": H, "codec": v.get("codec_name"), "fps": float(num) / max(float(den), 1),
        "color_transfer": v.get("color_transfer"), "pix_fmt": v.get("pix_fmt"),
        "capture_ts": ts, "capture_src": ts_src, "has_audio": has_audio, "dt": DT, "n": n,
        "samples": {**feats, "sound": sound, "rms_db": rms}, "cuts": cuts,
        "hist1s": [np.round(h, 3).tolist() for h in hists[::SAMPLE_FPS]],
    }


def analyze_photo(path: Path):
    im = cv2.imread(str(path))  # OpenCV applies EXIF orientation
    if im is None:
        return None
    H0, W0 = im.shape[:2]
    s = 960.0 / max(H0, W0)
    small = cv2.resize(im, (int(W0 * s), int(H0 * s)), interpolation=cv2.INTER_AREA)
    feats, hists, _ = frame_features(small[None])
    ts, ts_src = capture_time(path)
    return {"kind": "photo", "path": str(path), "name": path.name, "w": W0, "h": H0,
            "capture_ts": ts, "capture_src": ts_src,
            "sharp": feats["sharp"][0], "lum": feats["lum"][0], "dark": feats["dark"][0],
            "bright": feats["bright"][0], "cx": feats["cx"][0], "hist": np.round(hists[0], 3).tolist()}


def analyze_music(path: Path):
    import librosa
    y, sr = librosa.load(str(path), sr=22050, mono=True)
    dur = len(y) / sr
    hop = 512
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset, sr=sr, hop_length=hop, units="time")
    tempo = float(np.atleast_1d(tempo)[0])
    beats = np.asarray(beats, dtype=float)
    ot = librosa.times_like(onset, sr=sr, hop_length=hop)
    ostr = np.interp(beats, ot, onset) if len(beats) else np.array([])
    # downbeat heuristic: the 4-beat phase with the strongest onsets
    off = int(np.argmax([ostr[o::4].mean() if len(ostr[o::4]) else 0 for o in range(4)])) if len(beats) >= 8 else 0
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    rt = librosa.times_like(rms, sr=sr, hop_length=hop)
    e_beat = np.interp(beats, rt, rms) if len(beats) else np.array([])
    e_beat = (e_beat - e_beat.min()) / max(e_beat.max() - e_beat.min(), 1e-9) if len(e_beat) else e_beat
    return {"kind": "audio", "path": str(path), "name": path.name, "duration": dur, "tempo": tempo,
            "mean_onset": float(onset.mean()), "mean_rms": float(rms.mean()),
            "beats": np.round(beats, 3).tolist(), "downbeat_offset": off,
            "energy_per_beat": np.round(e_beat, 3).tolist()}


def analyze_folder(folder: Path, cache_dir: Path, limit_videos=None, limit_photos=None):
    files = sorted(p for p in folder.rglob("*") if p.is_file() and not p.name.startswith("."))
    buckets = {"video": [], "photo": [], "audio": [], "unsupported_photo": []}
    for p in files:
        k = classify(p)
        if k:
            buckets[k].append(p)
    if limit_videos:
        buckets["video"] = buckets["video"][:limit_videos]
    if limit_photos:
        buckets["photo"] = buckets["photo"][:limit_photos]
    out = {"videos": [], "photos": [], "music": [], "warnings": []}
    for p in buckets["unsupported_photo"]:
        out["warnings"].append(f"{p.name}: HEIC/HEIF not supported in the spike, skipped")
    jobs = [("videos", "video", analyze_video), ("photos", "photo", analyze_photo), ("music", "audio", analyze_music)]
    for key, kind, fn in jobs:
        for i, p in enumerate(buckets[kind], 1):
            cache = cache_dir / f"{kind}_{p.name}_{file_sig(p)}.json"
            if cache.exists():
                rec = load_json(cache)
            else:
                log(f"analyse {kind} {i}/{len(buckets[kind])}: {p.name}")
                try:
                    rec = fn(p)
                except Exception as ex:  # corrupted/unsupported files must not crash the run
                    out["warnings"].append(f"{p.name}: analysis failed ({type(ex).__name__}: {ex})")
                    continue
                if rec is None:
                    out["warnings"].append(f"{p.name}: could not be decoded, skipped")
                    continue
                save_json(rec, cache)
            out[key].append(rec)
    return out
