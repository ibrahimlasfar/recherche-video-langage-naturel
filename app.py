"""Démo Streamlit : recherche dans une vidéo en langage naturel.

Lancer :  streamlit run app.py
"""
import os
import time

import pandas as pd
import streamlit as st

from videosearch.encoder import ClipEncoder
from videosearch.index import VideoIndex, fmt_time
from videosearch.pipeline import build_index, frame_scores, thumb_path

TRACK_CLASSES = {"personne": [0], "voiture": [2], "chien": [16], "sac": [24, 26, 28], "tous les objets": None}

VIDEO_DIR, INDEX_DIR = "videos", "index"
MODELS = {"ViT-B-32 (rapide)": ("ViT-B-32", "laion2b_s34b_b79k"),
          "ViT-B-16 (plus précis)": ("ViT-B-16", "laion2b_s34b_b88k")}

st.set_page_config(page_title="Recherche vidéo en langage naturel", page_icon="🎬", layout="wide")


@st.cache_resource(show_spinner="Chargement de CLIP…")
def load_encoder(model, pretrained):
    return ClipEncoder(model, pretrained)


@st.cache_resource(show_spinner=False)
def load_index(index_dir, mtime):  # mtime invalide le cache après une ré-indexation
    return VideoIndex.load(index_dir)


@st.cache_data(show_spinner="Légende BLIP…")
def caption_of(path):
    import cv2
    from videosearch.captions import caption_images
    return caption_images([cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)])[0]


@st.cache_data(show_spinner="Traduction…")
def to_english(text):
    from videosearch.translate import translate
    return translate(text, "fr", "en")


def list_indexes():
    if not os.path.isdir(INDEX_DIR):
        return []
    return sorted(d for d in os.listdir(INDEX_DIR) if os.path.exists(os.path.join(INDEX_DIR, d, "meta.json")))


# ---------------- Barre latérale ----------------
with st.sidebar:
    st.header("1. Vidéo")
    model_label = st.selectbox("Modèle CLIP", list(MODELS))
    model, pretrained = MODELS[model_label]

    up = st.file_uploader("Téléverser une vidéo", type=["mp4", "avi", "mov", "mkv", "webm"])
    sample_fps = st.slider("Images analysées par seconde", 0.5, 4.0, 1.0, 0.5)
    if up is not None and st.button("Indexer", type="primary", width="stretch"):
        os.makedirs(VIDEO_DIR, exist_ok=True)
        path = os.path.join(VIDEO_DIR, up.name)
        with open(path, "wb") as f:
            f.write(up.getbuffer())
        name = os.path.splitext(up.name)[0] + "__" + model
        bar = st.progress(0.0, "Démarrage…")
        t0 = time.time()
        build_index(path, os.path.join(INDEX_DIR, name), load_encoder(model, pretrained),
                    sample_fps=sample_fps, progress=lambda f, m: bar.progress(min(f, 1.0), m))
        st.success(f"Indexée en {time.time() - t0:.0f} s")
        st.session_state["index_name"] = name

    names = list_indexes()
    if names:
        default = names.index(st.session_state["index_name"]) if st.session_state.get("index_name") in names else 0
        index_name = st.selectbox("Vidéo indexée", names, index=default)
    else:
        index_name = None
        st.info("Téléverse une vidéo puis clique sur Indexer.")

    st.header("2. Recherche")
    k = st.slider("Nombre de résultats", 1, 12, 6)
    min_score = st.slider("Score minimal", 0.0, 0.4, 0.15, 0.01)
    fr = st.toggle("Requête en français (traduction automatique)", value=True)
    method_label = st.radio("Découpage des moments", ["Courbe lissée (recommandé)", "Plan entier"],
                            help="Sur QVHighlights, la courbe lissée trouve le bon moment 2 fois plus souvent.")
    method = "smooth" if method_label.startswith("Courbe") else "shot"
    show_captions = st.toggle("Légende automatique de chaque résultat (BLIP)", value=False)

    st.header("3. Suivi (YOLO + ByteTrack)")
    track_label = st.selectbox("Objet à suivre", list(TRACK_CLASSES))
    track_window = st.slider("Fenêtre de suivi autour du moment (s)", 5, 120, 30, 5)

# ---------------- Zone principale ----------------
st.title("🎬 Recherche dans une vidéo en langage naturel")
st.caption("Images clés → CLIP → FAISS : tape une phrase, retrouve le moment.")

if not index_name:
    st.stop()

index_dir = os.path.join(INDEX_DIR, index_name)
idx = load_index(index_dir, os.path.getmtime(os.path.join(index_dir, "meta.json")))
enc = load_encoder(idx.meta.get("model", model), idx.meta.get("pretrained", pretrained))
video_path = idx.meta["video"]
n_shots = len({f.get("shot", i) for i, f in enumerate(idx.meta["frames"])})
st.write(f"**{os.path.basename(video_path)}** · {fmt_time(idx.meta['duration'])} · "
         f"{idx.index.ntotal} images indexées · {n_shots} plans · {idx.meta.get('model')}")

query = st.text_input("Que cherches-tu ?", placeholder="un homme en rouge avec un sac")
if query:
    t0 = time.time()
    q_text = to_english(query) if fr else query
    q = enc.encode_text(q_text)
    hits = [h for h in idx.search(q, k=k, method=method) if h.score >= min_score]
    ms = (time.time() - t0) * 1000
    info = f"{len(hits)} moment(s) en {ms:.0f} ms"
    if fr:
        info += f" · requête traduite : « {q_text} »"
    st.caption(info)

    # Frise des scores sur toute la vidéo
    times, scores = frame_scores(idx, q)
    st.line_chart(pd.DataFrame({"score": scores}, index=pd.Index(times, name="temps (s)")), height=160)

    if not hits:
        st.warning("Aucun moment au-dessus du score minimal. Baisse le seuil ou reformule la requête.")
    else:
        if st.session_state.get("last_query") != query:
            st.session_state["last_query"] = query
            st.session_state["start"] = hits[0].start
        cols = st.columns(3)
        for r, h in enumerate(hits):
            with cols[r % 3]:
                tp = thumb_path(index_dir, h.frame_idx)
                if os.path.exists(tp):
                    st.image(tp, width="stretch")
                st.markdown(f"**#{r + 1}** · {fmt_time(h.start)} → {fmt_time(h.end)} · score {h.score:.3f}")
                if show_captions and os.path.exists(tp):
                    st.caption(f"« {caption_of(tp)} »")
                b1, b2 = st.columns(2)
                if b1.button("▶ Lire", key=f"play{r}", width="stretch"):
                    st.session_state["start"] = h.start
                if b2.button("🎯 Suivre", key=f"track{r}", width="stretch"):
                    st.session_state["track_req"] = (query, r, h.timestamp)

        req = st.session_state.get("track_req")
        if req and req[0] == query:
            from videosearch.tracking import track_moment
            _, r, t = req
            st.subheader(f"Suivi du résultat #{r + 1} ({track_label})")
            key = (req, index_name, track_label, track_window)
            cached = st.session_state.get("track_res")
            if cached and cached[0] == key:
                res = cached[1]   # déjà calculé : ne pas relancer le suivi à chaque clic
            else:
                bar = st.progress(0.0, "Suivi…")
                out = os.path.join(index_dir, "tracks", f"{len(query)}_{r}_{t:.1f}.mp4")
                res = track_moment(video_path, t, q, enc, window_s=track_window,
                                   classes=TRACK_CLASSES[track_label], out_clip=out,
                                   progress=lambda f, m: bar.progress(min(f, 1.0), m))
                bar.empty()
                st.session_state["track_res"] = (key, res)
            if res is None:
                st.warning("Aucun objet de ce type détecté autour de ce moment.")
            else:
                segs = " ; ".join(f"{fmt_time(a)} → {fmt_time(b)}" for a, b in res.segments)
                st.success(f"{res.label} #{res.track_id % 100000} présent de {fmt_time(res.first_seen)} "
                           f"à {fmt_time(res.last_seen)} ({segs})")
                st.caption(f"Choisi parmi {res.candidates} objet(s) détecté(s) à cet instant, "
                           f"similarité CLIP {res.clip_score:.3f}, {res.cuts} coupure(s) de plan dans la fenêtre.")
                if res.clip_path and os.path.exists(res.clip_path):
                    st.video(res.clip_path)

        st.subheader(f"Lecture à {fmt_time(st.session_state['start'])}")
        if os.path.exists(video_path):
            st.video(video_path, start_time=int(st.session_state["start"]))
        else:
            st.error(f"Vidéo introuvable : {video_path}")
