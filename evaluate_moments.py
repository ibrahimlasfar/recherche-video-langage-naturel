"""Évaluation de la localisation de moments dans des vidéos longues (format QVHighlights).

Pour chaque requête, on cherche le moment dans SA vidéo (environ 150 s) et on compare
l'intervalle prédit aux intervalles annotés.

Métriques :
  - R@1 IoU≥0,5 / IoU≥0,7 : le 1er moment recouvre un moment annoté avec un IoU temporel suffisant ;
  - R@5 IoU≥0,5 : idem parmi les 5 premiers ;
  - mIoU : IoU moyen du 1er moment ;
  - Hit@1 : l'instant du pic tombe dans un moment annoté (critère « on saute au bon endroit »).

Exemple :
    python evaluate_moments.py --videos data/qvh/videos --ann data/qvh/val.jsonl --out results/moments.json
"""
import argparse
import json
import os
import time

import numpy as np

from videosearch.encoder import ClipEncoder, DEFAULT_MODEL, DEFAULT_PRETRAINED
from videosearch.keyframes import extract_keyframes
from videosearch.localize import _iou, moments_frame, moments_shot, moments_smooth


def best_iou(m, gts):
    return max(_iou(m, g) for g in gts)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos", required=True)
    p.add_argument("--ann", required=True, help="fichier .jsonl (query, vid, duration, relevant_windows)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--pretrained", default=DEFAULT_PRETRAINED)
    p.add_argument("--sample-fps", type=float, default=1.0)
    p.add_argument("--cache", default=None)
    p.add_argument("--out", default="results/moments.json")
    a = p.parse_args()

    rows = [json.loads(l) for l in open(a.ann, encoding="utf-8")]
    rows = [r for r in rows if os.path.exists(os.path.join(a.videos, r["vid"] + ".mp4"))]
    enc = ClipEncoder(a.model, a.pretrained)
    cache = dict(np.load(a.cache, allow_pickle=True)) if a.cache and os.path.exists(a.cache) else {}

    # 1. Images à fréquence fixe (courbe score(t)) + numéro de plan, pour chaque vidéo
    feats, t_index = {}, 0.0
    for i, v in enumerate(sorted({r["vid"] for r in rows})):
        if v + "/e" in cache:
            feats[v] = (cache[v + "/e"], cache[v + "/t"], cache[v + "/s"])
            continue
        t0 = time.time()
        kfs, _ = extract_keyframes(os.path.join(a.videos, v + ".mp4"), sample_fps=a.sample_fps, uniform=True)
        e = enc.encode_images([k.image for k in kfs])
        t_index += time.time() - t0
        feats[v] = (e, np.array([k.timestamp for k in kfs]), np.array([k.shot for k in kfs]))
        cache.update({v + "/e": e, v + "/t": feats[v][1], v + "/s": feats[v][2]})
        if (i + 1) % 25 == 0:
            print(f"  {i + 1} vidéos encodées")
            if a.cache:
                np.savez(a.cache, **cache)
    if a.cache:
        np.savez(a.cache, **cache)

    # 2. Méthodes de localisation
    methods = {
        "frame (±5 s autour de la meilleure image)": lambda t, s, sh, d: moments_frame(t, s, 5, 5.0, d),
        "shot (plan entier)": lambda t, s, sh, d: moments_shot(t, s, sh, 5, d),
    }
    for w in (1, 3, 5):
        for alpha in (0.3, 0.5, 0.7):
            methods[f"smooth (w={w} s, alpha={alpha})"] = (
                lambda t, s, sh, d, w=w, al=alpha: moments_smooth(t, s, 5, w, al, d))

    q_emb = np.concatenate([enc.encode_text(r["query"]) for r in rows])
    res = {}
    for name, fn in methods.items():
        r1_5 = r1_7 = r5_5 = hit = 0
        ious, lens = [], []
        for r, q in zip(rows, q_emb):
            e, t, sh = feats[r["vid"]]
            ms = fn(t, e @ q, sh, r["duration"])
            gts = r["relevant_windows"]
            iou1 = best_iou(ms[0], gts)
            ious.append(iou1)
            lens.append(ms[0][1] - ms[0][0])
            r1_5 += iou1 >= 0.5
            r1_7 += iou1 >= 0.7
            r5_5 += any(best_iou(m, gts) >= 0.5 for m in ms)
            peak = t[int(np.argmax(e @ q))]
            if name.startswith("smooth"):   # pic de la courbe lissée, dans le 1er moment
                peak = (ms[0][0] + ms[0][1]) / 2
            hit += any(g[0] <= peak <= g[1] for g in gts)
        n = len(rows)
        res[name] = {"R@1 IoU0.5": 100 * r1_5 / n, "R@1 IoU0.7": 100 * r1_7 / n,
                     "R@5 IoU0.5": 100 * r5_5 / n, "mIoU": 100 * float(np.mean(ious)),
                     "Hit@1": 100 * hit / n, "durée moyenne prédite (s)": float(np.mean(lens))}

    gt_len = np.mean([sum(g[1] - g[0] for g in r["relevant_windows"]) for r in rows])
    out = {"model": f"{a.model} / {a.pretrained}", "n_queries": len(rows),
           "n_videos": len(feats), "sample_fps": a.sample_fps,
           "durée annotée moyenne (s)": float(gt_len),
           "index_s_per_video": t_index / max(1, len(feats)), "methods": res}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2, ensure_ascii=False)

    print(f"\n{len(rows)} requêtes, {len(feats)} vidéos, durée annotée moyenne {gt_len:.0f} s")
    print(f"{'méthode':45} R1@.5  R1@.7  R5@.5   mIoU  Hit@1  durée")
    for name, m in res.items():
        print(f"{name:45} {m['R@1 IoU0.5']:5.1f}  {m['R@1 IoU0.7']:5.1f}  {m['R@5 IoU0.5']:5.1f}  "
              f"{m['mIoU']:5.1f}  {m['Hit@1']:5.1f}  {m['durée moyenne prédite (s)']:5.1f}")


if __name__ == "__main__":
    main()
