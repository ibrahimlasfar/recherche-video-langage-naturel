"""Cherche une requête texte dans une vidéo indexée et renvoie les timestamps.

Exemples :
    python search.py index/ma_video "un homme en rouge avec un sac"
    python search.py index/ma_video "a dog running on the beach" -k 3 --clips extraits/
    python search.py index/ma_video "un homme en rouge avec un sac" --fr
    python search.py index/ma_video "un homme en rouge" --fr --track --clips extraits/
    python search.py index/ma_video            # mode interactif
"""
import argparse
import os
import shutil
import subprocess
import time

from videosearch.encoder import ClipEncoder
from videosearch.index import VideoIndex, fmt_time


def export_clip(video, start, end, out_path, pad=1.0):
    """Coupe un extrait avec FFmpeg (si installé)."""
    if not shutil.which("ffmpeg"):
        print("   (FFmpeg absent : extrait non exporté)")
        return
    s = max(0.0, start - pad)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{s:.2f}", "-i", video,
                    "-t", f"{(end + pad) - s:.2f}", "-c:v", "libx264", "-an", out_path], check=False)
    print(f"   extrait : {out_path}")


COCO = {"person": 0, "car": 2, "dog": 16, "cat": 15, "bicycle": 1, "bag": 26}


def run_track(enc, idx, hit, q, rank, a):
    from videosearch.tracking import track_moment
    classes = None if a.track_class == "all" else [COCO[a.track_class]]
    out = os.path.join(a.clips, f"suivi_rang{rank}_{hit.timestamp:.1f}s.mp4") if a.clips else None
    r = track_moment(idx.meta["video"], hit.timestamp, q, enc, window_s=a.track_window,
                     classes=classes, out_clip=out)
    if r is None:
        print("   suivi : aucun objet détecté autour de ce moment")
        return
    segs = ", ".join(f"{fmt_time(s)} -> {fmt_time(e)}" for s, e in r.segments)
    print(f"   suivi : {r.label} #{r.track_id % 100000} (choisi parmi {r.candidates} boîtes, CLIP {r.clip_score:.3f})")
    print(f"           présent de {fmt_time(r.first_seen)} à {fmt_time(r.last_seen)}  [{segs}]")
    if r.clip_path:
        print(f"           extrait annoté : {r.clip_path}")


def run_query(enc, idx, query, k, clips_dir, fr=False, a=None):
    t0 = time.time()
    if fr:
        from videosearch.translate import translate
        en = translate(query, "fr", "en")
        print(f'Traduction : "{query}" -> "{en}"')
        query = en
    q = enc.encode_text(query)
    hits = idx.search(q, k=k, method=a.method if a is not None else "smooth")
    ms = (time.time() - t0) * 1000
    print(f'\nRequête : "{query}"  ({ms:.0f} ms, encodage texte + recherche)')
    for r, h in enumerate(hits, 1):
        print(f" {r}. {fmt_time(h.start)} -> {fmt_time(h.end)}   score={h.score:.3f}")
        if a is not None and a.track and r <= a.track_top:
            if clips_dir:
                os.makedirs(clips_dir, exist_ok=True)
            run_track(enc, idx, h, q, r, a)
        elif clips_dir:
            os.makedirs(clips_dir, exist_ok=True)
            export_clip(idx.meta["video"], h.start, h.end,
                        os.path.join(clips_dir, f"rang{r}_{h.start:.1f}s.mp4"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("index_dir")
    p.add_argument("query", nargs="?", help="requête (en anglais de préférence pour CLIP)")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--method", default="smooth", choices=["smooth", "shot"],
                   help="localisation : courbe lissée (défaut, meilleure) ou plan entier")
    p.add_argument("--fr", action="store_true", help="requête en français : traduite en anglais avant CLIP")
    p.add_argument("--track", action="store_true",
                   help="suivre l'objet trouvé avec YOLO + ByteTrack (intervalle de présence complet)")
    p.add_argument("--track-class", default="person", choices=["all", *COCO],
                   help="type d'objet à suivre (défaut : person)")
    p.add_argument("--track-top", type=int, default=1, help="suivre les N premiers résultats")
    p.add_argument("--track-window", type=float, default=30.0, help="fenêtre de suivi autour du moment (s)")
    p.add_argument("--clips", default=None, help="dossier où exporter les extraits MP4")
    a = p.parse_args()

    idx = VideoIndex.load(a.index_dir)
    enc = ClipEncoder(idx.meta.get("model", "ViT-B-32"), idx.meta.get("pretrained", "laion2b_s34b_b79k"))
    if a.query:
        run_query(enc, idx, a.query, a.k, a.clips, a.fr, a)
        return
    print("Mode interactif (ligne vide pour quitter)")
    while (q := input("\n> ").strip()):
        run_query(enc, idx, q, a.k, a.clips, a.fr, a)


if __name__ == "__main__":
    main()
