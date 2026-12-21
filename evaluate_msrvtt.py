"""Évaluation texte -> vidéo sur MSR-VTT (split de test 1k-A).

Pour chaque vidéo de test : images clés -> CLIP -> embeddings des images.
Pour chaque légende : on cherche la bonne vidéo parmi les 1000.
Métriques : Recall@1/5/10, rang médian (MdR), temps d'indexation et de recherche.

Deux façons de noter une vidéo pour une requête :
  - mean : moyenne des embeddings des images (1 vecteur par vidéo, index FAISS)
  - max  : meilleure image de la vidéo (comme notre moteur de recherche)

Exemple :
    python evaluate_msrvtt.py --videos data/MSRVTT/videos/all --ann data/msrvtt_test_1k.json
"""
import argparse
import json
import os
import statistics
import time

import faiss
import numpy as np

from videosearch.encoder import ClipEncoder, DEFAULT_MODEL, DEFAULT_PRETRAINED
from videosearch.keyframes import extract_keyframes


def recall_metrics(sim: np.ndarray) -> dict:
    """sim[i, j] = score de la légende i pour la vidéo j ; la bonne vidéo est j = i."""
    order = np.argsort(-sim, axis=1)
    ranks = np.where(order == np.arange(len(sim))[:, None])[1] + 1
    return {"R@1": float(np.mean(ranks <= 1) * 100), "R@5": float(np.mean(ranks <= 5) * 100),
            "R@10": float(np.mean(ranks <= 10) * 100), "MdR": float(np.median(ranks)),
            "MnR": float(np.mean(ranks))}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos", required=True, help="dossier contenant videoXXXX.mp4")
    p.add_argument("--ann", required=True, help="msrvtt_test_1k.json")
    p.add_argument("--limit", type=int, default=None, help="n'évaluer que les N premières vidéos")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--pretrained", default=DEFAULT_PRETRAINED)
    p.add_argument("--sample-fps", type=float, default=2.0)
    p.add_argument("--threshold", type=float, default=0.35)
    p.add_argument("--max-gap", type=float, default=1.0)
    p.add_argument("--uniform", action="store_true", help="garder toutes les images échantillonnées (ablation)")
    p.add_argument("--queries", default=None, help="JSON : liste de requêtes à utiliser à la place des légendes")
    p.add_argument("--translate", default=None, help="traduire les requêtes avant l'encodage, ex. fr-en")
    p.add_argument("--cache", default=None, help="fichier .npz pour réutiliser les embeddings")
    p.add_argument("--out", default="results/msrvtt_eval.json")
    a = p.parse_args()

    ann = json.load(open(a.ann, encoding="utf-8"))[: a.limit]
    captions = [x["caption"] for x in ann]
    vids = [x["video_id"] for x in ann]
    if a.queries:
        captions = json.load(open(a.queries, encoding="utf-8"))[: a.limit]
    if a.translate:
        from videosearch.translate import translate
        src, tgt = a.translate.split("-")
        t0 = time.time()
        captions = translate(captions, src, tgt)
        print(f"Traduction {a.translate} : {(time.time() - t0) * 1000 / len(captions):.0f} ms par requête")

    enc = ClipEncoder(a.model, a.pretrained)

    # 1. Embeddings des images clés de chaque vidéo (avec cache)
    cache = dict(np.load(a.cache, allow_pickle=True)) if a.cache and os.path.exists(a.cache) else {}
    frame_embs, n_kf, t_extract, t_encode = [], [], 0.0, 0.0
    for i, v in enumerate(vids):
        if v in cache:
            e = cache[v]
        else:
            t0 = time.time()
            kfs, _ = extract_keyframes(os.path.join(a.videos, v + ".mp4"),
                                       a.sample_fps, a.threshold, a.max_gap, uniform=a.uniform)
            t1 = time.time()
            e = enc.encode_images([k.image for k in kfs])
            t_extract += t1 - t0
            t_encode += time.time() - t1
            cache[v] = e
        frame_embs.append(e)
        n_kf.append(len(e))
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(vids)} vidéos encodées")
            if a.cache:
                np.savez(a.cache, **cache)
    if a.cache:
        np.savez(a.cache, **cache)

    # 2. Embeddings texte (temps mesuré requête par requête, comme en usage réel)
    t0 = time.time()
    text = np.concatenate([enc.encode_text(c) for c in captions])
    t_text_ms = (time.time() - t0) * 1000 / len(captions)

    # 3a. Agrégation "mean" + recherche FAISS
    vid_mean = np.stack([e.mean(0) for e in frame_embs]).astype("float32")
    faiss.normalize_L2(vid_mean)
    index = faiss.IndexFlatIP(vid_mean.shape[1])
    index.add(vid_mean)
    t0 = time.time()
    index.search(text, len(vids))
    t_faiss_ms = (time.time() - t0) * 1000 / len(captions)
    sim_mean = text @ vid_mean.T

    # 3b. Agrégation "max" : meilleure image clé de chaque vidéo
    all_frames = np.concatenate(frame_embs)
    owner = np.repeat(np.arange(len(vids)), n_kf)
    frame_sim = text @ all_frames.T
    sim_max = np.full((len(vids), len(vids)), -np.inf, dtype="float32")
    for j in range(len(vids)):
        sim_max[:, j] = frame_sim[:, owner == j].max(1)

    res = {
        "model": f"{a.model} / {a.pretrained}", "n_videos": len(vids), "device": enc.device,
        "keyframes_per_video": {"mean": statistics.mean(n_kf), "min": min(n_kf), "max": max(n_kf)},
        "mean": recall_metrics(sim_mean),
        "max": recall_metrics(sim_max),
        "timing": {
            "extract_s_per_video": t_extract / len(vids) if t_encode else None,
            "encode_s_per_video": t_encode / len(vids) if t_encode else None,
            "text_encode_ms_per_query": t_text_ms,
            "faiss_search_ms_per_query": t_faiss_ms,
        },
        "queries": a.queries, "translate": a.translate,
        "params": {"uniform": a.uniform, "sample_fps": a.sample_fps, "threshold": a.threshold, "max_gap": a.max_gap},
    }
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)

    print(f"\nMSR-VTT 1k-A, {len(vids)} vidéos, {res['model']}")
    print(f"Images clés par vidéo : {res['keyframes_per_video']['mean']:.1f} en moyenne")
    for agg in ("mean", "max"):
        m = res[agg]
        print(f"  [{agg:4}] R@1 {m['R@1']:5.1f}  R@5 {m['R@5']:5.1f}  R@10 {m['R@10']:5.1f}  MdR {m['MdR']:.0f}")
    tm = res["timing"]
    print(f"Requête : encodage texte {tm['text_encode_ms_per_query']:.1f} ms + FAISS {tm['faiss_search_ms_per_query']:.3f} ms")
    print(f"Résultats enregistrés dans {a.out}")


if __name__ == "__main__":
    main()
