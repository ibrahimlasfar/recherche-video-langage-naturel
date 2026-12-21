"""Indexe une vidéo : images (1 img/s par défaut) -> CLIP -> FAISS, avec miniatures.

Exemple :
    python index_video.py ma_video.mp4 --out index/ma_video
"""
import argparse
import os
import time

from videosearch.encoder import ClipEncoder, DEFAULT_MODEL, DEFAULT_PRETRAINED
from videosearch.pipeline import build_index


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--out", default=None, help="dossier de l'index (défaut : index/<nom de la vidéo>)")
    p.add_argument("--sample-fps", type=float, default=1.0, help="images analysées par seconde")
    p.add_argument("--keyframes-only", action="store_true",
                   help="ne garder que les images clés par plan (index plus petit, pas de lissage fin)")
    p.add_argument("--threshold", type=float, default=0.35, help="seuil de changement de scène (0-1)")
    p.add_argument("--max-gap", type=float, default=3.0, help="écart max entre deux images clés (s), avec --keyframes-only")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--pretrained", default=DEFAULT_PRETRAINED)
    a = p.parse_args()

    out = a.out or os.path.join("index", os.path.splitext(os.path.basename(a.video))[0])
    t0 = time.time()
    enc = ClipEncoder(a.model, a.pretrained)
    build_index(a.video, out, enc, a.sample_fps, a.threshold, a.max_gap, uniform=not a.keyframes_only,
                progress=lambda f, m: print(f"[{f * 100:3.0f} %] {m}"))
    print(f"Index enregistré dans {out}/ en {time.time() - t0:.1f} s (CLIP {a.model} sur {enc.device})")


if __name__ == "__main__":
    main()
