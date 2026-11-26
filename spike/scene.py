"""Scene tagging for theme discovery: all 80 COCO object classes (YOLOX-S) plus cheap colour/light cues per frame.
Videos: keyframes only (about 1 per second). Photos: the whole image.
Per frame we store: objects {name: [count, max_area_fraction]} for detections >= 0.40, and
cues [mean_luma, mean_saturation, green_frac, blue_frac, magenta_frac, bright_spot_frac].
"""
from __future__ import annotations
import re, subprocess, sys, tempfile, time
from pathlib import Path

import cv2
import numpy as np

from common import classify, file_sig, log, save_json
import people as P

NAMES = ("person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant stop_sign parking_meter bench bird cat dog "
         "horse sheep cow elephant bear zebra giraffe backpack umbrella handbag tie suitcase frisbee skis snowboard sports_ball kite "
         "baseball_bat baseball_glove skateboard surfboard tennis_racket bottle wine_glass cup fork knife spoon bowl banana apple "
         "sandwich orange broccoli carrot hot_dog pizza donut cake chair couch potted_plant bed dining_table toilet tv laptop mouse "
         "remote keyboard cell_phone microwave oven toaster sink refrigerator book clock vase scissors teddy_bear hair_drier toothbrush").split()
MIN_SCORE = 0.40


def detect_all(img):
    h, w = img.shape[:2]
    r = min(P.SIZE / h, P.SIZE / w)
    nh, nw = int(h * r), int(w * r)
    canvas = np.full((P.SIZE, P.SIZE, 3), 114, np.uint8)
    canvas[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    n = P.net()
    n.setInput(canvas.transpose(2, 0, 1)[None].astype(np.float32))
    out = n.forward()[0]
    xy = (out[:, :2] + P.GRID) * P.STRIDE
    wh = np.exp(out[:, 2:4]) * P.STRIDE
    cls_scores = out[:, 4:5] * out[:, 5:]
    cls = cls_scores.argmax(1)
    score = cls_scores.max(1)
    keep = score >= MIN_SCORE
    if not keep.any():
        return {}
    xy, wh, score, cls = xy[keep], wh[keep], score[keep], cls[keep]
    boxes = np.concatenate([xy - wh / 2, wh], 1)
    idx = cv2.dnn.NMSBoxes(boxes.tolist(), score.tolist(), MIN_SCORE, 0.5)
    objs = {}
    for i in np.array(idx).reshape(-1):
        bw, bh = boxes[i][2] / r, boxes[i][3] / r
        a = float(min(bw * bh / (w * h), 1.0))
        c = NAMES[int(cls[i])]
        e = objs.setdefault(c, [0, 0.0])
        e[0] += 1
        e[1] = round(max(e[1], a), 4)
    return objs


def cues(img):
    small = cv2.resize(img, (160, int(160 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    Hh, S, V = hsv[..., 0].astype(float), hsv[..., 1].astype(float), hsv[..., 2].astype(float)
    colour = (S > 60) & (V > 60)
    green = float(((Hh >= 35) & (Hh <= 85) & colour).mean())
    blue = float(((Hh >= 95) & (Hh <= 130) & colour).mean())
    magenta = float(((Hh >= 135) & (Hh <= 170) & (S > 70) & (V > 70)).mean())
    spot = float((V > 240).mean())
    return [round(float(V.mean()), 1), round(float(S.mean()), 1), round(green, 3), round(blue, 3), round(magenta, 3), round(spot, 4)]


def frame_scene(img):
    return {"o": detect_all(img), "c": cues(img)}


def video_scene(path: Path):
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-skip_frame", "nokey", "-i", str(path), "-vf", "scale=640:-2,showinfo",
                            "-vsync", "vfr", "-q:v", "3", f"{td}/%05d.jpg"], capture_output=True, text=True)
        ts = [float(x) for x in re.findall(r"pts_time:\s*([\d.]+)", r.stderr)]
        out = []
        for t, f in zip(ts, sorted(Path(td).glob("*.jpg"))):
            img = cv2.imread(str(f))
            if img is not None:
                out.append([round(t, 2), frame_scene(img)])
        return out


def photo_scene(path: Path):
    img = cv2.imread(str(path))
    if img is None:
        return {"o": {}, "c": [0, 0, 0, 0, 0, 0]}
    k = 960 / max(img.shape[:2])
    if k < 1:
        img = cv2.resize(img, (int(img.shape[1] * k), int(img.shape[0] * k)), interpolation=cv2.INTER_AREA)
    return frame_scene(img)


def run(folder: Path, cache: Path, budget_s=130):
    cache.mkdir(parents=True, exist_ok=True)
    files = sorted(folder.iterdir())
    order = [p for p in files if classify(p) == "photo"] + sorted([p for p in files if classify(p) == "video"], key=lambda p: p.stat().st_size)
    t0, done, left = time.time(), 0, 0
    for p in order:
        k = classify(p)
        c = cache / f"{k}_{p.name}_{file_sig(p)}.json"
        if c.exists():
            continue
        if time.time() - t0 > budget_s:
            left += 1
            continue
        save_json(video_scene(p) if k == "video" else photo_scene(p), c)
        done += 1
    log(f"scene: {done} done this call, {left} left")
    return left


if __name__ == "__main__":
    sys.exit(0 if run(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 130) == 0 else 3)
