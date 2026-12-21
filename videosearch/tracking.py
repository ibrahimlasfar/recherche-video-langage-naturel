"""Suivi de l'objet trouvé : YOLOv8 + ByteTrack (Ultralytics).

À partir d'un moment trouvé par CLIP (instant t) :
  1. on détecte et suit tous les objets sur une fenêtre [t - W, t + W] avec YOLO + ByteTrack ;
  2. à l'instant t, on découpe chaque boîte suivie et on la compare à la requête avec CLIP :
     la boîte la plus proche de la requête désigne l'objet cherché (« l'homme en rouge ») ;
  3. on récupère toute la trajectoire de cet identifiant : son intervalle de présence complet ;
  4. option : on exporte un extrait annoté (boîte + identifiant).
"""
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class TrackResult:
    track_id: int
    label: str
    clip_score: float                 # similarité CLIP entre la boîte choisie et la requête
    target_time: float                # instant où la boîte a été choisie
    first_seen: float
    last_seen: float
    segments: list = field(default_factory=list)   # intervalles de présence [(début, fin)]
    boxes: dict = field(default_factory=dict)      # temps -> (x1, y1, x2, y2)
    candidates: int = 0               # nombre de boîtes comparées à t
    cuts: int = 0                     # coupures de plan détectées dans la fenêtre
    clip_path: str | None = None


def _segments(times, max_gap):
    segs = []
    for t in sorted(times):
        if segs and t - segs[-1][1] <= max_gap:
            segs[-1][1] = t
        else:
            segs.append([t, t])
    return [tuple(s) for s in segs]


def _crop(frame_bgr, box, pad=0.1):
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = int(max(0, x1 - dx)), int(max(0, y1 - dy))
    x2, y2 = int(min(w, x2 + dx)), int(min(h, y2 + dy))
    return cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)


def track_moment(video_path, t, query_emb, enc, window_s=30.0, track_fps=10.0,
                 classes=None, det_model="yolov8n.pt", conf=0.3, max_gap=1.0,
                 cut_threshold=0.5, out_clip=None, progress=None) -> TrackResult | None:
    """Renvoie la trajectoire de l'objet qui correspond le mieux à la requête autour de t.

    classes : liste d'identifiants COCO à suivre (None = tous ; [0] = personnes seulement).
    cut_threshold : à chaque coupure de plan (distance d'histogrammes > seuil), le tracker est
    remis à zéro. Sans cela, ByteTrack peut « coller » une boîte d'un plan à un objet du plan
    suivant qui se trouve au même endroit de l'image.
    """
    from .keyframes import _hsv_hist
    from ultralytics import YOLO

    progress = progress or (lambda f, m: None)
    model = YOLO(det_model)  # nouveau modèle = nouveau tracker à chaque appel
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_f = max(0, int((t - window_s) * fps))
    end_f = min(n - 1, int((t + window_s) * fps)) if n > 0 else int((t + window_s) * fps)
    stride = max(1, int(round(fps / track_fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    tracks = {}      # temps -> liste de (id, classe, boîte)
    last_hist, epoch, n_cuts = None, 0, 0
    frames = {}      # temps -> image (gardée seulement si on exporte un extrait, ou près de t)
    f = start_f
    while f <= end_f:
        ok = cap.grab()
        if not ok:
            break
        if (f - start_f) % stride == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            ft = f / fps
            hist = _hsv_hist(frame)
            if last_hist is not None and cv2.compareHist(last_hist, hist, cv2.HISTCMP_BHATTACHARYYA) > cut_threshold:
                model, epoch, n_cuts = YOLO(det_model), epoch + 1, n_cuts + 1   # nouveau plan
            last_hist = hist
            r = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=conf,
                            classes=classes, verbose=False)[0]
            if r.boxes is not None and r.boxes.id is not None:
                tracks[ft] = [(epoch * 100000 + int(i), int(c), b.tolist()) for i, c, b in
                              zip(r.boxes.id, r.boxes.cls, r.boxes.xyxy)]
            if out_clip or abs(ft - t) <= 1.0:
                frames[ft] = frame
            progress((f - start_f) / max(1, end_f - start_f), f"Suivi YOLO + ByteTrack {ft:.1f} s")
        f += 1
    cap.release()
    if not tracks:
        return None

    # Image la plus proche de t qui contient au moins une boîte suivie
    near = sorted((ft for ft in tracks if ft in frames), key=lambda ft: abs(ft - t))
    if not near:
        return None
    t0 = near[0]
    cand = tracks[t0]
    crops = [_crop(frames[t0], b) for _, _, b in cand]
    sims = enc.encode_images(crops) @ query_emb.reshape(-1)
    best = int(np.argmax(sims))
    tid, cls, _ = cand[best]

    boxes = {ft: b for ft, lst in tracks.items() for i, _, b in lst if i == tid}
    times = sorted(boxes)
    res = TrackResult(track_id=tid, label=model.names[cls], clip_score=float(sims[best]),
                      target_time=t0, first_seen=times[0], last_seen=times[-1],
                      segments=_segments(times, max_gap), boxes=boxes, candidates=len(cand),
                      cuts=n_cuts)
    if out_clip:
        res.clip_path = _write_clip(frames, boxes, res, out_clip, fps / stride)
    progress(1.0, "Suivi terminé")
    return res


def _write_clip(frames, boxes, res, out_path, fps):
    """Extrait annoté : boîte verte sur l'objet suivi, encodé en H.264 si FFmpeg est là."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    times = [ft for ft in sorted(frames) if res.first_seen - 1 <= ft <= res.last_seen + 1]
    h, w = frames[times[0]].shape[:2]
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for ft in times:
        img = frames[ft].copy()
        if ft in boxes:
            x1, y1, x2, y2 = map(int, boxes[ft])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 0), 3)
            cv2.putText(img, f"{res.label} #{res.track_id % 100000}", (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0), 2)
        cv2.putText(img, f"t={ft:.1f}s", (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        vw.write(img)
    vw.release()
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", out_path], check=False)
        os.remove(tmp)
    else:
        shutil.move(tmp, out_path)
    return out_path
