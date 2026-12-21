"""Fonctions de haut niveau partagées par les scripts et la démo Streamlit."""
import os

import cv2
import numpy as np

from .encoder import ClipEncoder
from .index import VideoIndex
from .keyframes import extract_keyframes


def build_index(video_path: str, out_dir: str, enc: ClipEncoder, sample_fps=1.0,
                threshold=0.35, max_gap=3.0, uniform=True, progress=None) -> VideoIndex:
    """Images -> CLIP -> FAISS, avec miniatures JPEG. progress(fraction, message).

    Par défaut : 1 image/s à pas fixe (courbe score(t) régulière pour le lissage), chaque image
    gardant son numéro de plan. uniform=False : seulement les images clés par plan.
    """
    progress = progress or (lambda f, m: None)
    progress(0.0, "Extraction des images clés…")
    kfs, duration = extract_keyframes(video_path, sample_fps, threshold, max_gap, uniform=uniform)
    progress(0.2, f"{len(kfs)} images, encodage CLIP…")

    embs = []
    bs = 32
    for i in range(0, len(kfs), bs):
        embs.append(enc.encode_images([k.image for k in kfs[i:i + bs]]))
        progress(0.2 + 0.75 * min(1.0, (i + bs) / len(kfs)), f"Encodage CLIP {min(i + bs, len(kfs))}/{len(kfs)}")
    embs = np.concatenate(embs)

    idx = VideoIndex(embs.shape[1])
    idx.meta.update(video=os.path.abspath(video_path), duration=duration,
                    model=enc.model_name, pretrained=enc.pretrained)
    idx.add(embs, [k.timestamp for k in kfs], [k.frame_idx for k in kfs], [k.shot for k in kfs])
    idx.save(out_dir)
    thumbs = os.path.join(out_dir, "thumbs")
    os.makedirs(thumbs, exist_ok=True)
    for k in kfs:
        cv2.imwrite(os.path.join(thumbs, f"{k.frame_idx:07d}.jpg"), cv2.cvtColor(k.image, cv2.COLOR_RGB2BGR))
    progress(1.0, f"Index prêt : {len(kfs)} images, {kfs[-1].shot + 1} plans")
    return idx


def frame_scores(idx: VideoIndex, query_emb: np.ndarray):
    """Score de similarité de chaque image, pour tracer la courbe score(t)."""
    times = np.array([f["t"] for f in idx.meta["frames"]])
    return times, idx.frame_scores(query_emb)


def thumb_path(index_dir: str, frame_idx: int) -> str:
    return os.path.join(index_dir, "thumbs", f"{frame_idx:07d}.jpg")
