"""Recherche hybride sur MSR-VTT 1k-A : CLIP (images) + légendes BLIP (texte).

Une légende BLIP est générée pour l'image du milieu de chaque vidéo. Le score final mélange
le score visuel CLIP (moyenne des images clés, voir evaluate_msrvtt.py) et la similarité
entre la requête et la légende.

Exemple :
    python evaluate_hybrid.py --videos data/test1k --ann data/msrvtt_test_1k.json \\
        --clip-cache cache_b32.npz --out results/hybrid_msrvtt.json
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

from evaluate_msrvtt import recall_metrics
from videosearch.captions import caption_images, encode_sentences, fuse
from videosearch.encoder import ClipEncoder, DEFAULT_MODEL, DEFAULT_PRETRAINED


def middle_frame(path):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n // 2))
    ok, f = cap.read()
    cap.release()
    return cv2.cvtColor(f, cv2.COLOR_BGR2RGB)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos", required=True)
    p.add_argument("--ann", required=True)
    p.add_argument("--clip-cache", required=True, help="cache .npz produit par evaluate_msrvtt.py")
    p.add_argument("--captions", default="results/captions_msrvtt.json", help="cache des légendes")
    p.add_argument("--out", default="results/hybrid_msrvtt.json")
    a = p.parse_args()

    ann = json.load(open(a.ann, encoding="utf-8"))
    vids, queries = [x["video_id"] for x in ann], [x["caption"] for x in ann]

    # Légendes, enregistrées par paquets de 50 pour pouvoir reprendre un calcul interrompu
    caps = json.load(open(a.captions, encoding="utf-8")) if os.path.exists(a.captions) else {}
    todo = [v for v in vids if v not in caps]
    t0, t_cap = time.time(), None
    for i in range(0, len(todo), 50):
        chunk = todo[i:i + 50]
        frames = [middle_frame(os.path.join(a.videos, v + ".mp4")) for v in chunk]
        caps.update(zip(chunk, caption_images(frames)))
        os.makedirs(os.path.dirname(a.captions) or ".", exist_ok=True)
        json.dump(caps, open(a.captions, "w", encoding="utf-8"), indent=0, ensure_ascii=False)
        print(f"  {len(caps)}/{len(vids)} légendes", flush=True)
    if todo:
        t_cap = (time.time() - t0) / len(todo)

    cache = np.load(a.clip_cache)
    vis = np.stack([cache[v].mean(0) for v in vids]).astype("float32")
    vis /= np.linalg.norm(vis, axis=1, keepdims=True)
    enc = ClipEncoder(DEFAULT_MODEL, DEFAULT_PRETRAINED)
    q_clip = np.concatenate([enc.encode_text(q) for q in queries])
    sim_vis = q_clip @ vis.T

    sim_txt = encode_sentences(queries) @ encode_sentences([caps[v] for v in vids]).T

    res = {}
    for beta in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0):
        res[str(beta)] = recall_metrics(fuse(sim_vis, sim_txt, beta))
    out = {"captioner": "BLIP base", "sentence_encoder": "all-MiniLM-L6-v2",
           "caption_s_per_video": t_cap, "examples": {v: caps[v] for v in vids[:10]}, "beta": res}
    json.dump(out, open(a.out, "w"), indent=2, ensure_ascii=False)
    print("beta   R@1   R@5   R@10  MdR   (beta=0 : CLIP seul, beta=1 : légendes seules)")
    for b, m in res.items():
        print(f"{b:5}  {m['R@1']:5.1f} {m['R@5']:5.1f} {m['R@10']:5.1f}  {m['MdR']:.0f}")
    for v in vids[:5]:
        print(f"  {v}: {caps[v]}")


if __name__ == "__main__":
    main()
