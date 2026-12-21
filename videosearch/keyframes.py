"""Extraction des images clés par détection de changement de scène (OpenCV).

Principe : on lit la vidéo à un pas fixe (ex. 2 images/s), on calcule un
histogramme HSV par image et on garde une image comme « clé » quand sa
distance (Bhattacharyya) à la dernière image clé dépasse un seuil, ou quand
trop de temps s'est écoulé depuis la dernière (pour ne pas rater les plans longs).
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Keyframe:
    frame_idx: int      # numéro de l'image dans la vidéo
    timestamp: float    # en secondes
    image: np.ndarray   # image RGB (H, W, 3)
    shot: int = 0       # numéro du plan (incrémenté à chaque changement de scène)


def _hsv_hist(frame_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(hist, hist).flatten()


def extract_keyframes(
    video_path: str,
    sample_fps: float = 2.0,
    scene_threshold: float = 0.35,
    max_gap_s: float = 3.0,
    resize_short_side: int = 320,
    uniform: bool = False,
) -> tuple[list[Keyframe], float]:
    """Renvoie (liste d'images clés, durée de la vidéo en secondes).

    uniform=True garde toutes les images échantillonnées (pas de sélection par plan) :
    sert de référence pour les ablations.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Impossible d'ouvrir la vidéo : {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(fps / sample_fps)))

    keyframes: list[Keyframe] = []
    last_hist, last_t = None, -1e9
    shot = -1
    idx = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            t = idx / fps
            hist = _hsv_hist(frame)
            changed = last_hist is None or cv2.compareHist(
                last_hist, hist, cv2.HISTCMP_BHATTACHARYYA) > scene_threshold
            if uniform or changed or (t - last_t) >= max_gap_s:
                if changed:
                    shot += 1
                h, w = frame.shape[:2]
                s = resize_short_side / min(h, w)
                if s < 1:
                    frame = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                keyframes.append(Keyframe(idx, t, rgb, shot))
                last_hist, last_t = hist, t
        idx += 1
    cap.release()
    duration = (n_frames or idx) / fps
    return keyframes, duration
