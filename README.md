# Prototype : recherche dans une vidéo en langage naturel (semaines 1 et 2)

Pipeline : **images clés (OpenCV) → CLIP (OpenCLIP) → index FAISS → requête texte → timestamps (+ extraits MP4)**.

## Installation

```bash
python -m venv venv
source venv/bin/activate          # Windows : venv\Scripts\activate
pip install -r requirements.txt
```

FFmpeg est optionnel : il sert uniquement à exporter les extraits vidéo (`--clips`).
Au premier lancement, OpenCLIP télécharge les poids du modèle (~600 Mo) depuis Hugging Face.

## Utilisation

```bash
# 1. Indexer une vidéo (une seule fois)
python index_video.py ma_video.mp4 --out index/ma_video --save-thumbs

# 2. Chercher
python search.py index/ma_video "a man in a red shirt carrying a bag" -k 5
python search.py index/ma_video "a car at night" --clips extraits/   # exporte les extraits
python search.py index/ma_video                                       # mode interactif
```

Sortie type :

```
Requête : "a man in a red shirt carrying a bag"  (35 ms, encodage texte + recherche)
 1. 00:01:12.48 -> 00:01:15.36   score=0.312
 2. ...
```

Requêtes en français : ajouter `--fr`. La requête est traduite en anglais (MarianMT) avant CLIP,
ce qui donne de meilleurs résultats qu'un CLIP multilingue (voir `RESULTATS_ABLATIONS.md`).

## Suivi de l'objet trouvé (YOLO + ByteTrack)

```bash
python search.py index/ma_video "un homme en rouge avec un sac" --fr --track --clips extraits/
python search.py index/ma_video "a dog" --track --track-class dog --track-window 60
```

Pour le moment trouvé par CLIP, YOLOv8 détecte et ByteTrack suit les objets sur une fenêtre
autour de l'instant (30 s par défaut, 10 images/s). À l'instant trouvé, chaque boîte est
découpée et comparée à la requête avec CLIP : la plus proche désigne l'objet cherché. On
renvoie ensuite toute sa trajectoire, c'est-à-dire son intervalle de présence complet, et un
extrait annoté (boîte verte). Le tracker est remis à zéro à chaque coupure de plan, pour éviter
qu'une boîte passe d'un objet à un autre au moment d'un changement de plan.

Dans la démo, chaque résultat a un bouton « 🎯 Suivre ».

## Démo Streamlit

```bash
streamlit run app.py
```

Dans la barre latérale : téléverser une vidéo, choisir le modèle et cliquer sur **Indexer**
(barre de progression). Taper ensuite une phrase, en français si la bascule est activée.
L'application affiche :

- la frise des scores sur toute la vidéo (les pics sont les moments trouvés) ;
- les meilleurs moments avec leur miniature, leurs horodatages et leur score ;
- un lecteur qui démarre au moment choisi (bouton « ▶ Lire ce moment »).

Les vidéos téléversées vont dans `videos/` et les index dans `index/`. Une vidéo déjà indexée
se resélectionne dans la liste, sans recalcul.

## Structure

| Fichier | Rôle |
|---|---|
| `videosearch/keyframes.py` | Échantillonnage (1 img/s par défaut) + détection de changement de plan par histogramme HSV (distance de Bhattacharyya). Chaque image garde son numéro de plan ; option `--keyframes-only` pour ne garder qu'une image par plan (au moins toutes les 3 s). |
| `videosearch/encoder.py` | Encodage CLIP des images et du texte (vecteurs normalisés). Modèle par défaut : ViT-B-32 `laion2b_s34b_b79k`. |
| `videosearch/index.py` | Index FAISS `IndexFlatIP` (similarité cosinus), métadonnées (instants, plans). Recherche `smooth` (défaut : courbe lissée, moments [début, fin]) ou `shot` (plan entier). |
| `videosearch/localize.py` | Méthodes de localisation temporelle (fenêtre fixe, plan, courbe lissée + suppression des non-maxima). |
| `evaluate_moments.py` | Évaluation de la localisation sur QVHighlights (R@1 IoU≥0,5/0,7, mIoU, Hit@1). |
| `videosearch/pipeline.py` | Indexation complète avec miniatures et barre de progression, courbe score(t). |
| `videosearch/tracking.py` | Suivi YOLOv8 + ByteTrack de l'objet qui correspond à la requête, intervalle de présence, extrait annoté. |
| `videosearch/captions.py` | Légendes BLIP, encodeur de phrases et fusion des scores (recherche hybride). |
| `evaluate_hybrid.py` | Évaluation de la recherche hybride CLIP + légendes sur MSR-VTT. |
| `app.py` | Démo Streamlit. |
| `index_video.py` | Script d'indexation. |
| `search.py` | Script de recherche + export d'extraits avec FFmpeg. |
| `evaluate_msrvtt.py` | Évaluation texte → vidéo sur MSR-VTT 1k-A : Recall@1/5/10, rang médian, temps d'indexation et de recherche. |
| `videosearch/translate.py` | Traduction FR→EN des requêtes (MarianMT). |
| `make_french_queries.py` | Construit les requêtes françaises de MSR-VTT pour l'évaluation. |
| `make_test_video.py` | Génère une vidéo synthétique de 18 s pour tester le pipeline. |

## Paramètres utiles (`index_video.py`)

- `--sample-fps` (2.0) : nombre d'images analysées par seconde.
- `--threshold` (0.35) : sensibilité au changement de scène (plus bas = plus d'images clés).
- `--max-gap` (3.0) : écart maximal entre deux images clés, pour les plans longs.
- `--model` / `--pretrained` : n'importe quel modèle OpenCLIP (`ViT-L-14` est plus précis mais plus lent).

## Évaluation MSR-VTT

```bash
# Données : https://huggingface.co/datasets/friedrichor/MSR-VTT
#   msrvtt_test_1k.json + les 1000 vidéos de test extraites de MSRVTT_Videos.zip
python evaluate_msrvtt.py --videos data/test1k --ann data/msrvtt_test_1k.json \
    --cache cache_b32.npz --out results/msrvtt_vitb32_laion2b.json
```

Localisation dans des vidéos longues (QVHighlights, format `.jsonl`) :

```bash
python evaluate_moments.py --videos data/qvh/videos --ann data/qvh/val_300.jsonl \
    --cache cache_qvh.npz --out results/moments_qvh_vitb32.json
```

Les résultats sont dans `results/` et commentés dans `RESULTATS_SEMAINE2.md`, `RESULTATS_ABLATIONS.md`
et `RESULTATS_MOMENTS.md`. Le rapport complet est dans le document « Rapport : recherche dans une vidéo en langage naturel ».

## Suite (semaines 3 et suivantes)

- Indexation de plusieurs vidéos dans un même index.
- Évaluation de la localisation sur des vidéos personnelles annotées.
