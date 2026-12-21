"""Localisation temporelle : transformer la courbe score(t) en moments [début, fin].

Trois méthodes, comparées dans evaluate_moments.py :
  - frame  : fenêtre fixe centrée sur la meilleure image (référence naïve) ;
  - shot   : le plan (shot) qui contient les meilleures images, noté par son maximum ;
  - smooth : moyenne glissante de la courbe, puis on étend autour de chaque pic tant que le
             score reste au-dessus d'un seuil relatif ; suppression des non-maxima temporelle.
"""
import numpy as np


def smooth(scores: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return scores.copy()
    pad = w // 2
    x = np.pad(scores, pad, mode="edge")
    return np.convolve(x, np.ones(w) / w, mode="valid")[: len(scores)]


def _iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def moments_frame(times, scores, k=5, half=5.0, duration=None):
    out = []
    for i in np.argsort(-scores):
        t = times[i]
        m = (max(0.0, t - half), min(duration or t + half, t + half), float(scores[i]))
        if all(_iou(m, o) < 0.3 for o in out):
            out.append(m)
        if len(out) == k:
            break
    return out


def moments_shot(times, scores, shots, k=5, duration=None):
    dt = np.median(np.diff(times)) if len(times) > 1 else 1.0
    best = {}
    for t, s, sh in zip(times, scores, shots):
        lo, hi, sc = best.get(sh, (t, t, -1e9))
        best[sh] = (min(lo, t), max(hi, t), max(sc, s))
    ms = [(lo, min(hi + dt, duration or hi + dt), float(sc)) for lo, hi, sc in best.values()]
    return sorted(ms, key=lambda m: -m[2])[:k]


def moments_smooth(times, scores, k=5, w=3, alpha=0.5, duration=None):
    """alpha : on garde les instants dont le score lissé dépasse pic - alpha * (pic - médiane)."""
    dt = np.median(np.diff(times)) if len(times) > 1 else 1.0
    s = smooth(np.asarray(scores, dtype=float), w)
    med = np.median(s)
    alive = np.ones(len(s), bool)
    out = []
    while len(out) < k and alive.any():
        p = int(np.argmax(np.where(alive, s, -np.inf)))
        thr = s[p] - alpha * (s[p] - med)
        lo = hi = p
        while lo > 0 and alive[lo - 1] and s[lo - 1] >= thr:
            lo -= 1
        while hi < len(s) - 1 and alive[hi + 1] and s[hi + 1] >= thr:
            hi += 1
        out.append((float(times[lo]), float(min(times[hi] + dt, duration or times[hi] + dt)), float(s[p])))
        alive[lo:hi + 1] = False
    return out
