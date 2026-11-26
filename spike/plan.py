"""Stage 2 (v3): moments + PLACES, people-aware scoring, section-relative pacing, per-reel music windows.

v3 changes over v2:
  * each reel uses a DIFFERENT window of the song (A: the peak, B: a build, C: the most contrast), not always the intro;
  * cut length depends on how intense that bar is relative to the rest of the song (percentile), so every track gets
    fast and slow parts;
  * downbeat comes from music.py (kick + chord evidence), and can be overridden by a listening check;
  * people are scored (prominence-weighted) and the 9:16 crop is aimed at them;
  * places (capture-time stops) are capped per reel, so one site can't fill a reel.
Weights are hand-set guesses. No LLM involved. Deterministic given a seed.
"""
from __future__ import annotations

import json
import os
import random
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

from common import log

W, H, FPS = 1080, 1920, 30
WIN_LENS = [1.5, 3.0, 5.0, 7.0]
GAP = 0.4
MOMENT_SIM = 0.78       # histogram similarity above which two shots count as the same moment
MOMENT_GAP_S = 1500     # ...if captured within 25 minutes of each other
PLACE_GAP_S = 600       # a gap of more than 10 minutes in capture times starts a new place ("stop")

CONCEPTS = {
    "A_highlights": dict(target=30.0, pace="fast", w=dict(q=0.30, motion=0.40, sound=0.03, person=0.25, time=0.0, rand=0.05),
                         src_audio=False, photo_gap=2, place_cap=2, window="peak", music="highest_energy"),
    "B_story": dict(target=40.0, pace="themed", w=dict(q=0.40, motion=0.20, sound=0.0, person=0.10, time=0.0, rand=0.06),
                    src_audio=False, photo_gap=3, place_cap=4, window="build", music="lowest_energy", theme=None),
    "C_moments": dict(target=40.0, pace="themed", w=dict(q=0.40, motion=0.20, sound=0.0, person=0.10, time=0.0, rand=0.06),
                      src_audio=False, photo_gap=3, place_cap=4, window="contrast", music="middle", theme=None),
    "D_theme3": dict(target=38.0, pace="themed", w=dict(q=0.40, motion=0.20, sound=0.0, person=0.10, time=0.0, rand=0.06),
                     src_audio=False, photo_gap=3, place_cap=4, window="build", music="highest_energy", theme=None),
}


def rank_norm(values):
    s = np.sort(np.asarray(values, float))
    return lambda x: float(np.searchsorted(s, x) / max(len(s) - 1, 1))


def hist_sim(a, b):
    return 1 - 0.5 * float(np.abs(np.asarray(a) - np.asarray(b)).sum())


# ---------------------------------------------------------------- people and places
def person_strength(area, n):
    """0..1: a person filling ~9% of the frame (a normal medium shot) is already 'full'; distant specks count a little."""
    return 0.0 if not n else float(min(1.0, np.sqrt(max(area, 0.0)) / 0.30))


def person_in(v, a, b):
    """Mean person strength and area-weighted centre over the keyframes inside [a-0.6, b+0.6] of a video."""
    pk = v.get("people") or []
    if not pk:
        return 0.0, None
    sel = [p for p in pk if a - 0.6 <= p[0] <= b + 0.6] or [min(pk, key=lambda p: abs(p[0] - (a + b) / 2))]
    s = [person_strength(p[2], p[1]) for p in sel]
    wsum = sum(s)
    cx = sum(p[3] * x for p, x in zip(sel, s)) / wsum if wsum > 0 else None
    return float(np.mean(s)), cx


FOOD = {"dining_table", "cup", "bowl", "wine_glass", "pizza", "fork", "knife", "spoon", "sandwich", "cake", "donut"}
THEME_LABEL = {"food": "Eats & cafes", "water": "On the water", "night": "Night out", "faces": "Us", "views": "Views"}


def frame_theme(o, c):
    """One theme per frame from detected objects and cheap colour/light cues. Rules are first-match."""
    lum, sat, green, blue, mag, spot = c
    n, area = o.get("person", [0, 0.0])
    if any(k in o for k in FOOD) or ("bottle" in o and "chair" in o):
        return "food"
    if "boat" in o or (blue > 0.30 and n <= 2):
        return "water"
    if lum < 75 and (n >= 2 or mag > 0.04):
        return "night"
    if area >= 0.12 and n <= 3:
        return "faces"
    if (n == 0 or area < 0.03) and lum >= 75:
        return "views"
    return "mixed"


def window_theme(v, a, b):
    sc = v.get("scene") or []
    sel = [f for f in sc if a - 0.6 <= f[0] <= b + 0.6] or ([min(sc, key=lambda f: abs(f[0] - (a + b) / 2))] if sc else [])
    if not sel:
        return "mixed"
    cnt = Counter(frame_theme(f[1]["o"], f[1]["c"]) for f in sel)
    t, k = cnt.most_common(1)[0]
    return t if k / len(sel) >= 0.5 else "mixed"


def choose_themes(items, k=2):
    """Pick the k themes with the most distinct moments (cap 20), at least 8 moments each."""
    by = {}
    for it in items:
        if it["theme"] != "mixed":
            by.setdefault(it["theme"], set()).add(it["m"])
    weight = {"night": 1.3, "faces": 0.8, "food": 1.1, "water": 1.0, "views": 0.7}   # events and people make better stories than scenery
    ranked = sorted(((min(len(m), 20) * weight.get(t, 1.0), t) for t, m in by.items() if len(m) >= 8), reverse=True)
    return [t for _, t in ranked[:k]], {t: len(m) for t, m in by.items()}


def assign_places(an):
    items = [(v["capture_ts"], v["name"]) for v in an["videos"]] + [(p["capture_ts"], p["name"]) for p in an["photos"]]
    items.sort()
    place, cur = {}, 0
    for i, (ts, nm) in enumerate(items):
        if i and ts - items[i - 1][0] > PLACE_GAP_S:
            cur += 1
        place[nm] = cur
    return place


# ---------------------------------------------------------------- candidates
def build_candidates(an, place):
    vids = an["videos"]
    allv = {k: [] for k in ("sharp", "motion")}
    for v in vids:
        allv["sharp"] += v["samples"]["sharp"]
        allv["motion"] += v["samples"]["motion"]
    r_sharp, r_motion = rank_norm(allv["sharp"]), rank_norm(allv["motion"])
    cands = []
    stamps = [v["capture_ts"] for v in vids] + [p["capture_ts"] for p in an["photos"]]
    t0, t1 = min(stamps), max(stamps)
    span = max(t1 - t0, 1.0)
    for vi, v in enumerate(vids):
        s, dt, n = v["samples"], v["dt"], v["n"]
        cuts = sorted(set(v["cuts"])) + [n]
        for a, b in zip(cuts[:-1], cuts[1:]):
            lo, hi = a, b
            if a == 0:
                lo = int(0.5 / dt)
            if b == n:
                hi = n - int(0.3 / dt)
            for L in WIN_LENS:
                k = int(round(L / dt))
                for i in range(lo, hi - k + 1, int(1.0 / dt)):
                    sl = slice(i, i + k)
                    sharp = np.mean([r_sharp(x) for x in s["sharp"][sl]])
                    mot = np.mean([r_motion(x) for x in s["motion"][sl]])
                    dark, bright, lum = np.mean(s["dark"][sl]), np.mean(s["bright"][sl]), np.mean(s["lum"][sl])
                    expo = float(np.clip(1 - 2.5 * dark - 2.5 * bright - (0.4 if lum < 45 else 0), 0, 1))
                    stab = float(1 - np.clip(np.std(s["motion"][sl]) / 0.08, 0, 1))
                    q = 0.5 * sharp + 0.3 * expo + 0.2 * stab
                    if q < 0.25 or expo < 0.2:
                        continue
                    pers, pcx = person_in(v, i * dt, (i + k) * dt)
                    theme = window_theme(v, i * dt, (i + k) * dt)
                    cx = pcx if (pcx is not None and pers > 0.25) else float(np.mean(s["cx"][sl]))
                    cands.append(dict(vi=vi, file=v["name"], start=i * dt, end=(i + k) * dt, dur=k * dt, q=float(q),
                                      motion=float(mot), sound=float(np.mean(s["sound"][sl])), cx=float(cx), person=pers, theme=theme,
                                      place=place[v["name"]], tnorm=float((v["capture_ts"] - t0) / span), ts=v["capture_ts"] + i * dt,
                                      hist=v["hist1s"][min(int(i * dt), len(v["hist1s"]) - 1)]))
    return cands, t0, span


def photo_items(an, t0, span, place):
    ps = an["photos"]
    if not ps:
        return []
    rs = rank_norm([p["sharp"] for p in ps])
    out = []
    for p in ps:
        expo = float(np.clip(1 - 2.5 * p["dark"] - 2.5 * p["bright"] - (0.4 if p["lum"] < 45 else 0), 0, 1))
        q = 0.6 * rs(p["sharp"]) + 0.4 * expo
        if q < 0.35:
            continue
        n, area, pcx = p.get("people", [0, 0.0, 0.5])
        pers = person_strength(area, n)
        cx = pcx if pers > 0.25 else p["cx"]
        sc = p.get("scene")
        out.append(dict(file=p["name"], path=p["path"], q=q, cx=float(cx), person=pers, place=place[p["name"]],
                        theme=frame_theme(sc["o"], sc["c"]) if sc else "mixed",
                        tnorm=(p["capture_ts"] - t0) / span, ts=p["capture_ts"], hist=p["hist"]))
    return out


def cluster_moments(items):
    """Greedy time-ordered clustering on colour histograms. Photos and video shots share the same moment ids."""
    order = sorted(range(len(items)), key=lambda i: items[i]["ts"])
    cents, cts, cn, ids = [], [], [], [None] * len(items)
    for i in order:
        h, t = np.asarray(items[i]["hist"], float), items[i]["ts"]
        best, bs = None, 0.0
        if cents:
            M = np.array(cents)
            sims = 1 - 0.5 * np.abs(M - h).sum(1)
            ok = (t - np.array(cts)) <= MOMENT_GAP_S
            sims = np.where(ok, sims, -1)
            k = int(sims.argmax())
            best, bs = k, float(sims[k])
        if best is not None and bs >= MOMENT_SIM:
            n = cn[best]
            cents[best] = (cents[best] * n + h) / (n + 1)
            cts[best], cn[best], ids[i] = t, n + 1, best
        else:
            cents.append(h); cts.append(t); cn.append(1); ids[i] = len(cents) - 1
    return ids, len(cents)


# ---------------------------------------------------------------- music
def assign_music(an):
    force = os.environ.get("REELFORGE_MUSIC")
    if force:  # test hook: one track for every reel so only the edit differs
        m = next((x for x in an["music"] if force.lower() in x["name"].lower()), None)
        if m is None:
            raise SystemExit(f"no music track matching {force!r}; have: {[x['name'] for x in an['music']]}")
        return {k: m for k in CONCEPTS}
    ms = sorted(an["music"], key=lambda m: m["tempo"] * m["mean_rms"])  # crude energy proxy: tempo x loudness
    if not ms:
        return {k: None for k in CONCEPTS}
    pick = {"lowest_energy": ms[0], "highest_energy": ms[-1], "middle": ms[len(ms) // 2]}
    return {name: pick[c["music"]] for name, c in CONCEPTS.items()}


def bar_start_phase(m):
    """Which of the 4 beat phases starts a bar: the detected one, plus an optional human correction from a listening check."""
    off = m["downbeat_offset"]
    f = Path(__file__).with_name("downbeat_override.json")
    if f.exists():
        ov = json.loads(f.read_text()).get(m["name"])
        if ov is not None:
            off = (off + int(ov)) % 4
    if os.environ.get("REELFORGE_DOWNBEAT_SHIFT"):
        off = (off + int(os.environ["REELFORGE_DOWNBEAT_SHIFT"])) % 4
    return off


def intensity_of(m):
    """Per-beat intensity as a percentile WITHIN this song (0 = quietest, 1 = most intense)."""
    if m.get("intensity"):
        return np.array(m["intensity"])
    e = np.array(m["energy_per_beat"])
    sm = np.convolve(np.pad(e, 4, mode="edge"), np.ones(9) / 9, mode="valid")[: len(e)]
    return np.argsort(np.argsort(sm)) / max(len(sm) - 1, 1)


def choose_window(m, c, taken):
    """Pick which stretch of the song this reel uses, on a bar boundary. Returns (start_beat_idx, bars)."""
    beats, off, I = np.array(m["beats"]), bar_start_phase(m), intensity_of(m)
    period = float(np.median(np.diff(beats)))
    nbars = max(int(round(c["target"] / (4 * period))), 4)
    sec_starts = [s["start_beat"] for s in m.get("sections", [])]
    best, bs = None, -1e9
    for s in range(off, len(beats) - 4 * nbars - 4, 4):
        w = I[s: s + 4 * nbars]
        if m.get("pulse"):          # only windows that are really rhythmic music (no spoken intro / dialogue / ambient)
            pw = np.array(m["pulse"][s: s + 4 * nbars])
            if pw.mean() < 0.5 or np.percentile(pw, 10) < 0.3:
                continue
        bars = w.reshape(nbars, 4).mean(1)
        thirds = np.array_split(bars, 3)
        mean = float(bars.mean())
        if c["window"] == "peak":
            sc = mean + 0.15 * float(bars[:2].mean())
        elif c["window"] == "build":
            sc = float(thirds[2].mean() - thirds[0].mean()) + 0.25 * mean
        else:  # contrast: lots of change between quiet and loud bars
            sc = float(bars.std()) + 0.2 * mean
        if any(abs(s - b) <= 2 for b in sec_starts):
            sc += 0.15   # starting on a real section change feels intentional
        for (ts, tn) in taken:
            ov = max(0, min(s + 4 * nbars, ts + tn) - max(s, ts)) / (4 * nbars)
            if ov > 0.3:
                sc -= 1.0 * ov
        if sc > bs:
            best, bs = s, sc
    return best, nbars


def beats_for(pace, e):
    """How many beats a cut lasts, from the bar's intensity percentile within the song: 2 (half bar), 4 (bar) or 8 (two bars)."""
    if pace == "fast":
        return 2 if e >= 0.55 else 4
    if pace == "themed":         # themed reels: quick but readable, a bar or half a bar
        return 2 if e >= 0.75 else 4
    if pace == "story":          # B and C never cut faster than a bar: a viewer needs time to read a shot
        return 4 if e >= 0.55 else 8
    return 4 if e >= 0.5 else 8


def make_grid(music, c, start_idx):
    """Cuts on bar structure, starting on a bar line at start_idx, never mid-bar, ending on a bar line.
    Photo blocks: a whole bar of stills, a new one every `pb` beats (never shorter than ~0.9 s)."""
    if not music or len(music["beats"]) < 16:
        step = {"fast": 1.8, "story": 4.0, "moments": 3.5, "themed": 2.5}[c["pace"]]
        n = int(c["target"] / step)
        return dict(slots=[(i * step, (i + 1) * step, False) for i in range(n)], t0=0.0, beat_counts=[], window=None)
    beats, I = np.array(music["beats"]), intensity_of(music)
    t0 = float(beats[start_idx])
    period = float(np.median(np.diff(beats)))
    pb = next(n for n in (1, 2, 4) if n * period >= 0.9)
    idx, slots, counts, last_photo_bar, fast_run = start_idx, [], [], -1, 0
    while True:
        bar, phase = (idx - start_idx) // 4, (idx - start_idx) % 4
        e = float(I[idx: idx + 4].mean()) if idx + 4 <= len(I) else 0.5
        if phase == 0 and slots and bar - last_photo_bar > c["photo_gap"] and idx + 4 < len(beats):
            for j in range(0, 4, pb):
                slots.append((float(beats[idx + j] - t0), float(beats[idx + j + pb] - t0), True))
                counts.append(pb)
            idx += 4
            last_photo_bar = bar
            fast_run = 0
            continue
        n = 2 if phase == 2 else beats_for(c["pace"], e)
        if n == 2 and phase == 0 and fast_run >= 4:   # breathe: a full bar after four short cuts in a row
            n = 4
        fast_run = fast_run + 1 if n == 2 else 0
        if idx + n >= len(beats):
            break
        slots.append((float(beats[idx] - t0), float(beats[idx + n] - t0), False))
        counts.append(n)
        idx += n
        if slots[-1][1] >= c["target"] and (idx - start_idx) % 4 == 0:
            break
    return dict(slots=slots, t0=t0, beat_counts=counts, window=(round(t0, 1), round(float(beats[idx]), 1)))


def naive_grid(music, target=30.0, cut=1.8):
    """The baseline: a cut on whichever beat is >= ~1.5s after the last one. No bars, no sections."""
    beats = music["beats"]
    cuts = [0.0]
    for t in beats:
        if t >= 0.5 and t - cuts[-1] >= cut * 0.85:
            cuts.append(float(t))
        if t >= target:
            break
    return cuts


def overlaps(used, vi, a, b):
    return any(u[0] == vi and a < u[2] + GAP and b > u[1] - GAP for u in used)


# ---------------------------------------------------------------- planning
def plan_all(an, seed=7, baseline=True):
    rng = random.Random(seed)
    place = assign_places(an)
    cands, t0, span = build_candidates(an, place)
    photos = photo_items(an, t0, span, place)
    ids, ncl = cluster_moments(cands + photos)
    for it, i in zip(cands + photos, ids):
        it["m"] = i
    music = assign_music(an)
    pin = os.environ.get("REELFORGE_PIN_A")          # keep an already-approved A reel exactly as it is
    pinned = json.loads(Path(pin).read_text()) if pin else None
    active = {k: c for k, c in CONCEPTS.items() if not (pinned and k == "A_highlights")}
    themes, theme_counts = choose_themes(cands + photos, k=sum(1 for c in active.values() if "theme" in c))
    for (k, c), t in zip([(k, c) for k, c in active.items() if "theme" in c], themes):
        c["theme"] = t
    log(f"themes available (distinct moments): {theme_counts}; assigned: " + ", ".join(f"{k}={c['theme']}" for k, c in active.items() if c.get("theme")))
    grids, taken = {}, {}
    if pinned and music["A_highlights"]:
        bm = np.array(music["A_highlights"]["beats"])
        s0 = int(np.argmin(abs(bm - pinned["music"]["start"])))
        taken.setdefault(music["A_highlights"]["name"], []).append((s0, int(round(pinned["duration"] / float(np.median(np.diff(bm)))))))
    for k, c in active.items():
        m = music[k]
        if m and len(m["beats"]) >= 16:
            s, nb = choose_window(m, c, taken.setdefault(m["name"], []))
            taken[m["name"]].append((s, 4 * nb))
        else:
            s = 0
        grids[k] = make_grid(m, c, s)
    state = {k: dict(slots=grids[k]["slots"], i=0, clips=[], files={}, moments=set(), places=Counter()) for k in active}
    used, used_photos, moment_owner, place_owner, warnings, openers = [], {}, {}, {}, list(an["warnings"]), set()
    if pinned:
        vidx = {v["name"]: i for i, v in enumerate(an["videos"])}
        for cl in pinned["clips"]:
            if cl["kind"] == "video":
                used.append((vidx[cl["file"]], cl["src_in"], cl["src_in"] + cl["dur"]))
            else:
                used_photos[cl["file"]] = "A_highlights"
            moment_owner.setdefault(cl["m"], set()).add("A_highlights")
            place_owner.setdefault(cl["place"], set()).add("A_highlights")
    n_people = sum(1 for c in cands if c["person"] > 0.3)
    log(f"{len(cands)} candidate segments ({n_people} with people), {len(photos)} usable photos, {ncl} moments, {len(set(place.values()))} places")

    def pick_video(name, c, st, L, relax):
        best, bs = None, -1e9
        frac = st["i"] / max(len(st["slots"]) - 1, 1)
        for cd in cands:
            if cd["dur"] < L - 0.05 or cd["dur"] > L + 3.1:
                continue
            if overlaps(used, cd["vi"], cd["start"], cd["start"] + L):
                continue
            if c.get("theme") and cd["theme"] != c["theme"]:
                continue
            if not relax and (cd["m"] in st["moments"] or st["places"][cd["place"]] >= c["place_cap"]):
                continue
            w = c["w"]
            sc = (w["q"] * cd["q"] + w["motion"] * cd["motion"] + w["sound"] * cd["sound"] + w["person"] * cd["person"]
                  + w["rand"] * rng.random())
            if w["time"]:
                sc += w["time"] * (1 - min(abs(cd["tnorm"] - frac) * 2.5, 1))
            if st["i"] == 0:
                if cd["file"] in openers:
                    continue
                sc += 0.3 * (cd["motion"] if name.startswith("A") else cd["sound"] if name.startswith("C") else cd["q"])
            if moment_owner.get(cd["m"], set()) - {name}:
                sc -= 0.5  # a different reel already uses this moment
            if place_owner.get(cd["place"], set()) - {name}:
                sc -= 0.25  # ...or this place
            sc -= 0.12 * st["files"].get(cd["file"], 0)
            recent = [x["hist"] for x in st["clips"][-3:]]
            if recent:
                sc -= 0.35 * max(hist_sim(cd["hist"], h) for h in recent) ** 3
            if sc > bs:
                best, bs = cd, sc
        return best

    while any(s["i"] < len(s["slots"]) for s in state.values()):
        for name, c in active.items():
            st = state[name]
            if st["i"] >= len(st["slots"]):
                continue
            a, b, is_photo = st["slots"][st["i"]]
            L = b - a
            if photos and st["i"] > 0 and is_photo:
                bestp, bps = None, -1e9
                frac = st["i"] / max(len(st["slots"]) - 1, 1)
                for p in photos:
                    if p["file"] in used_photos or p["m"] in st["moments"] or st["places"][p["place"]] >= c["place_cap"] or (c.get("theme") and p["theme"] != c["theme"]):
                        continue
                    sc = 0.5 * p["q"] + c["w"]["person"] * p["person"] + (0.3 * (1 - abs(p["tnorm"] - frac)) if c["w"]["time"] else 0) + 0.2 * rng.random()
                    if moment_owner.get(p["m"], set()) - {name}:
                        sc -= 0.5
                    if place_owner.get(p["place"], set()) - {name}:
                        sc -= 0.25
                    if sc > bps:
                        bestp, bps = p, sc
                if bestp:
                    used_photos[bestp["file"]] = name
                    st["moments"].add(bestp["m"]); moment_owner.setdefault(bestp["m"], set()).add(name)
                    st["places"][bestp["place"]] += 1; place_owner.setdefault(bestp["place"], set()).add(name)
                    st["clips"].append(dict(kind="photo", file=bestp["file"], path=bestp["path"], dur=L, cx=bestp["cx"],
                                            hist=bestp["hist"], q=bestp["q"], m=bestp["m"], person=bestp["person"], place=bestp["place"],
                                            tl_start=a, tl_dur=L))
                    st["i"] += 1
                    continue
            best = pick_video(name, c, st, L, relax=False)
            if best is None and c.get("theme"):      # a themed reel ends when its theme runs out: shorter beats padded with repeats
                warnings.append(f"{name}: theme '{c['theme']}' ran out at slot {st['i']}; reel ends here ({a:.0f}s) instead of repeating")
                st["i"] = len(st["slots"])
                continue
            if best is None:
                best = pick_video(name, c, st, L, relax=True)
                if best is not None:
                    warnings.append(f"{name}: ran out of distinct moments/places at slot {st['i']}; repeated one")
            if best is None:
                warnings.append(f"{name}: no candidate fits slot {st['i']} ({L:.1f}s)")
                st["i"] += 1
                continue
            used.append((best["vi"], best["start"], best["start"] + L))
            if st["i"] == 0:
                openers.add(best["file"])
            st["moments"].add(best["m"]); moment_owner.setdefault(best["m"], set()).add(name)
            st["places"][best["place"]] += 1; place_owner.setdefault(best["place"], set()).add(name)
            st["files"][best["file"]] = st["files"].get(best["file"], 0) + 1
            st["clips"].append(dict(kind="video", file=best["file"], vi=best["vi"], src_in=best["start"], dur=L, cx=best["cx"],
                                    hist=best["hist"], q=best["q"], motion=best["motion"], sound=best["sound"], m=best["m"],
                                    person=best["person"], place=best["place"],
                                    src_audio=bool(c["src_audio"] and best["sound"] > 0.35), tl_start=a, tl_dur=L))
            st["i"] += 1
    timelines = {n: make_timeline(n, c, state[n]["clips"], music[n], grids[n], an) for n, c in active.items()}
    if pinned:
        timelines = {"A_highlights": pinned, **timelines}
    if baseline:
        timelines["Z_baseline_random"] = baseline_timeline(an, cands, music, rng)
    return timelines, report(timelines, warnings, ncl)


def make_timeline(name, c, clips, music, grid, an):
    vids, out = an["videos"], []
    beat_s = float(np.median(np.diff(music["beats"]))) if music and len(music["beats"]) > 2 else 0.55
    styles = ["push_in", "pan_lr", "settle", "tilt_up", "pull_out", "drift_diag", "beat_pop", "pan_rl", "tilt_down"]
    srng, order, npx, last = random.Random(zlib.crc32(name.encode())), [], 0, None
    for cl in clips:
        d = {k: v for k, v in cl.items() if k not in ("hist", "vi")}
        if cl["kind"] == "photo":
            if not order:                                    # shuffled cycle: no style repeats until all were used
                order = styles[:]; srng.shuffle(order)
                if last and order[0] == last:
                    order.append(order.pop(0))
            last = order.pop(0)
            d["motion_style"], d["beat_s"], d["amp"] = last, beat_s, round(srng.uniform(0.07, 0.15), 3)
            npx += 1
        d["src_path"] = vids[cl["vi"]]["path"] if cl["kind"] == "video" else cl["path"]
        d.pop("path", None)
        out.append(d)
    total = clips[-1]["tl_start"] + clips[-1]["tl_dur"] if clips else 0
    return {"schema": "reelforge.timeline/0", "name": name, "width": W, "height": H, "fps": FPS, "duration": total,
            "music": ({"path": music["path"], "name": music["name"], "start": grid["t0"], "tempo": music["tempo"], "gain": 1.0,
                       "duck_gain": 0.25 if c["src_audio"] else 1.0, "fade_out": 1.5, "window": grid.get("window")} if music else None),
            "grid_beats": grid["beat_counts"], "clips": out, "concept": dict(c)}


def baseline_timeline(an, cands, music, rng):
    m = music["A_highlights"]
    cuts = naive_grid(m)
    clips, vids = [], an["videos"]
    for a, b in zip(cuts[:-1], cuts[1:]):
        L = b - a
        cd = rng.choice([c for c in cands if c["dur"] >= L - 0.05])
        clips.append(dict(kind="video", file=cd["file"], src_path=vids[cd["vi"]]["path"], src_in=cd["start"], dur=L, cx=0.5,
                          src_audio=False, tl_start=a, tl_dur=L, m=cd["m"], person=cd["person"], place=cd["place"]))
    return {"schema": "reelforge.timeline/0", "name": "Z_baseline_random", "width": W, "height": H, "fps": FPS,
            "duration": cuts[-1], "music": {"path": m["path"], "name": m["name"], "start": 0.0, "tempo": m["tempo"], "gain": 1.0,
                                            "duck_gain": 1.0, "fade_out": 1.5}, "grid_beats": [], "clips": clips,
            "concept": {"baseline": True}}


def ivs(tl):
    return [(c["file"], c["src_in"], c["src_in"] + c["dur"]) for c in tl["clips"] if c["kind"] == "video"]


def overlap_sec(t1, t2):
    return sum(max(0.0, min(b, d) - max(a, c)) for f, a, b in ivs(t1) for g, c, d in ivs(t2) if f == g)


def report(tls, warnings, ncl):
    names = [n for n in tls if not n.startswith("Z_")]
    r = {"distinct_moments_in_folder": ncl, "reels": {}, "pairwise": {}, "warnings": warnings}
    for n, t in tls.items():
        clips = t["clips"]
        dur_by_m, by_place = Counter(), Counter()
        for c in clips:
            dur_by_m[c["m"]] += c["dur"]
            by_place[c["place"]] += 1
        tot = sum(dur_by_m.values()) or 1
        pt = sum(c["dur"] for c in clips if c.get("person", 0) > 0.3)
        r["reels"][n] = dict(duration=round(t["duration"], 1), clips=len(clips), photos=sum(c["kind"] == "photo" for c in clips),
                             distinct_moments=len(dur_by_m), biggest_moment_share=f"{max(dur_by_m.values())/tot:.0%}",
                             distinct_places=len(by_place), max_clips_in_one_place=max(by_place.values()),
                             time_with_people=f"{pt/tot:.0%}",
                             distinct_files=len({c["file"] for c in clips}), opener=clips[0]["file"] if clips else None,
                             source_audio_clips=sum(1 for c in clips if c.get("src_audio")),
                             music=(t["music"] or {}).get("name"), music_window_s=(t["music"] or {}).get("window"),
                             mean_clip_len=round(float(np.mean([c["dur"] for c in clips])), 2),
                             cut_lengths_in_beats=dict(Counter(t["grid_beats"])) if t["grid_beats"] else "naive (~3 beats, not bar-aligned)")
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ma, mb = {c["m"] for c in tls[a]["clips"]}, {c["m"] for c in tls[b]["clips"]}
            pa, pb_ = {c["place"] for c in tls[a]["clips"]}, {c["place"] for c in tls[b]["clips"]}
            r["pairwise"][f"{a} vs {b}"] = dict(overlapping_source_seconds=round(overlap_sec(tls[a], tls[b]), 2),
                                                shared_moments=len(ma & mb), shared_places=len(pa & pb_))
    return r
