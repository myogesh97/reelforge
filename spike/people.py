"""Person detection for the spike: YOLOX-S (COCO, ONNX) through cv2.dnn.
Videos: keyframes only (about 1 per second, very cheap to decode). Photos: the whole image.
Per frame we keep: number of people, the largest person's area as a fraction of the frame, and the horizontal centre
of the people (used to aim the 9:16 crop at them instead of at a guess).
"""
from __future__ import annotations
import json, re, subprocess, sys, tempfile, time
from pathlib import Path

import cv2
import numpy as np

from common import file_sig, load_json, log, save_json

MODEL = Path.home() / "models" / "object_detection_yolox_2022nov.onnx"
SIZE = 640
SCORE_MIN = 0.45
_net = None


def net():
    global _net
    if _net is None:
        _net = cv2.dnn.readNetFromONNX(str(MODEL))
    return _net


def _grids():
    gs, ss = [], []
    for s in (8, 16, 32):
        n = SIZE // s
        xv, yv = np.meshgrid(np.arange(n), np.arange(n))
        gs.append(np.stack((xv, yv), 2).reshape(-1, 2))
        ss.append(np.full((n * n, 1), s))
    return np.concatenate(gs).astype(np.float32), np.concatenate(ss).astype(np.float32)


GRID, STRIDE = _grids()


def detect_persons(img):
    """-> list of (x1, y1, x2, y2, score) in image pixels, class 'person' only."""
    h, w = img.shape[:2]
    r = min(SIZE / h, SIZE / w)
    nh, nw = int(h * r), int(w * r)
    canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
    canvas[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    blob = canvas.transpose(2, 0, 1)[None].astype(np.float32)
    n = net()
    n.setInput(blob)
    out = n.forward()[0]                       # (8400, 85): cx, cy, w, h, obj, 80 classes
    xy = (out[:, :2] + GRID) * STRIDE
    wh = np.exp(out[:, 2:4]) * STRIDE
    score = out[:, 4] * out[:, 5]              # objectness x class 0 (person)
    keep = score >= SCORE_MIN
    if not keep.any():
        return []
    xy, wh, score = xy[keep], wh[keep], score[keep]
    boxes = np.concatenate([xy - wh / 2, wh], 1)  # x, y, w, h
    idx = cv2.dnn.NMSBoxes(boxes.tolist(), score.tolist(), SCORE_MIN, 0.5)
    res = []
    for i in np.array(idx).reshape(-1):
        x, y, bw, bh = boxes[i]
        res.append((max(x / r, 0), max(y / r, 0), min((x + bw) / r, w), min((y + bh) / r, h), float(score[i])))
    return res


def summarize(dets, w, h):
    if not dets:
        return [0, 0.0, 0.5]
    areas = [(d[2] - d[0]) * (d[3] - d[1]) / (w * h) for d in dets]
    wsum = sum(areas)
    cx = sum(((d[0] + d[2]) / 2 / w) * a for d, a in zip(dets, areas)) / max(wsum, 1e-9)
    return [len(dets), round(float(max(areas)), 4), round(float(cx), 3)]


def video_people(path: Path):
    """-> [[t, n_people, max_area_frac, cx], ...] for keyframes."""
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-skip_frame", "nokey", "-i", str(path), "-vf", "scale=640:-2,showinfo",
                            "-vsync", "vfr", "-q:v", "3", f"{td}/%05d.jpg"], capture_output=True, text=True)
        ts = [float(x) for x in re.findall(r"pts_time:\s*([\d.]+)", r.stderr)]
        files = sorted(Path(td).glob("*.jpg"))
        out = []
        for t, f in zip(ts, files):
            img = cv2.imread(str(f))
            if img is None:
                continue
            out.append([round(t, 2), *summarize(detect_persons(img), img.shape[1], img.shape[0])])
        return out


def photo_people(path: Path):
    img = cv2.imread(str(path))                # EXIF-aware, like the analysis step
    if img is None:
        return [0, 0.0, 0.5]
    h, w = img.shape[:2]
    k = 960 / max(h, w)
    if k < 1:
        img = cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
    return summarize(detect_persons(img), img.shape[1], img.shape[0])


def run(analysis_json: Path, out_json: Path, cache_dir: Path, budget_s=150):
    an = load_json(analysis_json)
    cache_dir.mkdir(parents=True, exist_ok=True)
    t0, todo = time.time(), 0
    for kind, items, fn in (("video", an["videos"], video_people), ("photo", an["photos"], photo_people)):
        for it in items:
            p = Path(it["path"])
            c = cache_dir / f"{kind}_{p.name}_{file_sig(p)}.json"
            if c.exists():
                it["people"] = load_json(c)
                continue
            if time.time() - t0 > budget_s:
                todo += 1
                continue
            it["people"] = fn(p)
            save_json(it["people"], c)
    save_json(an, out_json)
    log(f"people: {todo} files still to do" if todo else "people: all done")
    return todo


if __name__ == "__main__":
    left = run(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) > 4 else 150)
    sys.exit(0 if left == 0 else 3)
