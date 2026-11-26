"""Music analysis v2: beats, DOWNBEAT from kick + chord-change evidence (with a confidence number), relative intensity,
sections, and a click-track generator so a human can check the bar start by ear.

Downbeat method: for every beat we measure (a) low-band (<150 Hz, the kick) onset strength, (b) full-band onset strength,
(c) how much the harmony changes at that beat (chroma distance to the previous beat). Each is z-scored; for each of the
four possible bar phases we average the z-scores of the beats on that phase; the best phase wins. We also vote per
32-beat block: if the blocks disagree, the answer is flagged as unreliable instead of being trusted blindly.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np

HOP = 512
SR = 22050


def _z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / (x.std() + 1e-9)


def _around(env, frames, half=3):
    """Peak of an envelope within +-half frames of each beat (a kick sits a few ms around the tracked beat)."""
    n = len(env)
    return np.array([env[max(f - half, 0): min(f + half + 1, n)].max() for f in frames])


def analyze_music_v2(path: Path):
    import librosa
    y, sr = librosa.load(str(path), sr=SR, mono=True)
    dur = len(y) / sr
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)          # same as v1, so the beat grid is unchanged
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset, sr=sr, hop_length=HOP, units="time")
    tempo = float(np.atleast_1d(tempo)[0])
    beats = np.asarray(beats, float)
    bf = librosa.time_to_frames(beats, sr=sr, hop_length=HOP)

    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=HOP))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    low_db = librosa.amplitude_to_db(S[freqs < 150], ref=S.max())
    kick_env = librosa.onset.onset_strength(S=low_db, sr=sr, hop_length=HOP)
    rms = librosa.feature.rms(S=S, hop_length=HOP)[0]
    cent = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    chroma = librosa.feature.chroma_stft(S=S ** 2, sr=sr)

    n = len(beats)
    kick = _around(kick_env, bf)
    full = _around(onset, bf)
    edges = np.append(bf, min(bf[-1] + int(np.median(np.diff(bf))), chroma.shape[1]))
    cb = np.array([chroma[:, edges[i]:max(edges[i + 1], edges[i] + 1)].mean(1) for i in range(n)])
    cb = cb / (np.linalg.norm(cb, axis=1, keepdims=True) + 1e-9)
    chord = np.r_[0.0, 1 - (cb[1:] * cb[:-1]).sum(1)]                           # harmony change at each beat

    feats = {"kick": _z(kick), "onset": _z(full), "chord": _z(chord)}
    weights = {"kick": 0.5, "onset": 0.2, "chord": 0.3}
    phase_scores = {k: [float(v[o::4].mean()) for o in range(4)] for k, v in feats.items()}
    total = np.array([sum(weights[k] * phase_scores[k][o] for k in feats) for o in range(4)])
    order = np.argsort(-total)
    off = int(order[0])
    margin = float(total[order[0]] - total[order[1]])
    # block votes: does the same phase win across the whole song?
    comb = sum(weights[k] * feats[k] for k in feats)
    votes = []
    for s in range(0, n - 32, 32):
        blk = comb[s:s + 32]
        votes.append(int((np.argmax([blk[(o - s) % 4::4].mean() for o in range(4)]))))
    agree = float(np.mean([v == off for v in votes])) if votes else 0.0
    per_feature = {k: int(np.argmax(v)) for k, v in phase_scores.items()}

    # pulse clarity per beat: how regular the beat is over the surrounding ~16 beats. Spoken intros, dialogue and ambient
    # stretches have almost none (the beat tracker invents beats there), real rhythmic music scores 0.5-0.8.
    lag = max(int(round(np.median(np.diff(bf)))), 2)
    pulse = np.zeros(n)
    for i in range(n):
        a, b = bf[max(i - 8, 0)], bf[min(i + 8, n - 1)]
        o = onset[a:b + 1]
        if len(o) < 5 * lag:
            continue
        o = o - o.mean()
        ac = np.correlate(o, o, "full")[len(o) - 1:]
        ac = ac / (ac[0] + 1e-9)
        pulse[i] = max(ac[lag - 2:lag + 3].max(), ac[2 * lag - 3:2 * lag + 4].max() if len(ac) > 2 * lag + 4 else 0.0)

    # relative intensity: loudness + onset activity + kick, smoothed over 8 beats, as a percentile within THIS song
    rms_b = np.interp(beats, librosa.times_like(rms, sr=sr, hop_length=HOP), rms)
    raw = _z(rms_b) + _z(full) + 0.5 * _z(kick)
    sm = np.convolve(np.pad(raw, 4, mode="edge"), np.ones(9) / 9, mode="valid")[:n]
    intensity = np.argsort(np.argsort(sm)) / max(n - 1, 1)
    e_beat = (rms_b - rms_b.min()) / max(np.ptp(rms_b), 1e-9)

    # sections: agglomerative clustering of beat-synchronous features into ~1 section per 20 s
    cent_b = np.interp(beats, librosa.times_like(cent, sr=sr, hop_length=HOP), cent)
    M = np.vstack([_z(rms_b), _z(cent_b), _z(full), _z(kick), cb.T * 3])
    k = int(np.clip(round(dur / 20), 4, 14))
    bounds = [int(b) for b in librosa.segment.agglomerative(M, k)]
    bounds = sorted(set(bounds + [0]))
    sections = []
    for a, b in zip(bounds, bounds[1:] + [n]):
        sections.append({"start_beat": a, "end_beat": b, "start_s": round(float(beats[a]), 2), "end_s": round(float(beats[min(b, n - 1)]), 2),
                         "intensity": round(float(intensity[a:b].mean()), 3)})
    return {"kind": "audio", "path": str(path), "name": Path(path).name, "duration": dur, "tempo": tempo,
            "mean_onset": float(onset.mean()), "mean_rms": float(rms.mean()),
            "beats": np.round(beats, 3).tolist(), "downbeat_offset": off,
            "downbeat": {"phase_scores": {k: [round(x, 2) for x in v] for k, v in phase_scores.items()},
                         "combined": [round(float(x), 2) for x in total], "winner": off, "margin": round(margin, 2),
                         "block_agreement": round(agree, 2), "blocks": len(votes), "per_feature_winner": per_feature},
            "pulse": np.round(pulse, 3).tolist(), "energy_per_beat": np.round(e_beat, 3).tolist(), "intensity": np.round(intensity, 3).tolist(), "sections": sections}


def click_track(path: Path, beats, off: int, out_wav: Path, start_beat: int = 0, seconds: float = 40.0, shift: int = 0):
    """Song + a high accent click on the detected bar start (phase `off`+shift) and a soft click on the other beats."""
    import librosa, soundfile as sf
    sr = 44100
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    t0 = float(beats[start_beat])
    y = y[int(t0 * sr): int((t0 + seconds) * sr)] * 0.7
    out = np.zeros_like(y)
    for i, b in enumerate(beats):
        t = b - t0
        if t < 0 or t >= seconds - 0.1:
            continue
        accent = (i - off - shift) % 4 == 0
        f, d, a = (1800.0, 0.07, 0.9) if accent else (900.0, 0.03, 0.35)
        m = int(d * sr)
        tt = np.arange(m) / sr
        click = a * np.sin(2 * np.pi * f * tt) * np.exp(-tt / (d / 3))
        s = int(t * sr)
        out[s:s + m] += click[: len(out) - s]
    mix = np.clip(y + out, -1, 1)
    sf.write(str(out_wav), mix, sr)
    return t0
