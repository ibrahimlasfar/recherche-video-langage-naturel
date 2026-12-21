# Localisation des moments dans des vidéos longues (QVHighlights)

**Résultat** : lisser la courbe score(t) double la précision. Le 1er moment proposé recouvre le bon
(IoU ≥ 0,5) dans 57,7 % des cas, contre 30,2 % en renvoyant le plan entier.

## Protocole

- 300 vidéos de validation QVHighlights (150 s chacune, vlogs et actualités), tirées au hasard
  (graine 0), soit 305 requêtes avec leurs moments annotés (39 s en moyenne).
- Annotations : `huggingface.co/datasets/jwnt4/qvhighlights-val` ; vidéos :
  `huggingface.co/datasets/ayushsdev/qvhighlights-videos`.
- Chaque requête est cherchée dans sa propre vidéo, échantillonnée à 1 image/s, CLIP ViT-B-32.
- Script : `evaluate_moments.py` ; résultats bruts : `results/moments_qvh_vitb32.json`.

## Résultats

| Méthode | R@1 IoU≥0,5 | R@1 IoU≥0,7 | R@5 IoU≥0,5 | mIoU | Hit@1 | Durée prédite |
|---|---|---|---|---|---|---|
| Fenêtre ±5 s autour de la meilleure image | 18,7 | 4,3 | 40,0 | 29,1 | 76,1 | 9,8 s |
| Plan entier | 30,2 | 22,0 | 51,8 | 33,5 | 76,1 | 14,8 s |
| Courbe, sans lissage (w = 1 s, α = 0,7) | 43,6 | 32,1 | 57,4 | 43,5 | 79,0 | 13,9 s |
| **Courbe lissée (w = 5 s, α = 0,7)** | **57,7** | **43,6** | **69,2** | **54,7** | 82,6 | 22,0 s |

Hit@1 = l'instant proposé tombe dans un moment annoté (« on saute au bon endroit »).

## Méthode retenue

Moyenne glissante de 5 s sur la courbe des scores, puis, à partir du pic, extension de
l'intervalle tant que le score reste au-dessus de `pic − α × (pic − médiane)`. L'intervalle est
retiré et on cherche le pic suivant (suppression des non-maxima temporelle).

## Robustesse

- Grille de 25 réglages (w de 1 à 9 s, α de 0,3 à 0,9) : entre 56 et 60 % dès que w ≥ 3 s et
  α = 0,7 ou 0,8.
- Validation croisée sur deux moitiés de vidéos : 54,6 % et 56,9 % sur la moitié non vue, contre
  30,9 % et 29,4 % pour le plan entier. Le gain ne vient pas du choix des paramètres.

## Échecs (IoU < 0,1 : 50 requêtes sur 305)

Actions et mouvements (« lifts the crate »), ordre dans le temps (« … and walk together after »),
contexte invisible (« Hurricane Iota », « fly to Fiji »), petits objets (« petting a lizard »),
scène qui se répète tout au long d'un vlog.

# Légendes automatiques et recherche hybride (MSR-VTT 1k-A)

BLIP base légende l'image du milieu de chaque vidéo ; la requête est comparée à la légende avec
all-MiniLM-L6-v2, puis mélangée au score CLIP : `(1 − β) × visuel + β × textuel` (scores
standardisés). Script : `evaluate_hybrid.py` ; légendes : `results/captions_msrvtt.json`.

| β | R@1 | R@5 | R@10 | MdR |
|---|---|---|---|---|
| 0 (CLIP seul) | 33,8 | 57,3 | 68,3 | 3 |
| 0,1 | 33,9 | 58,2 | 69,1 | 4 |
| 0,3 | 28,8 | 53,4 | 65,5 | 4 |
| 0,5 | 22,7 | 44,1 | 56,3 | 7 |
| 1 (légendes seules) | 10,9 | 23,4 | 30,8 | 40 |

Pas de gain en R@1 ; un peu en R@5 et R@10 avec β = 0,1. Une légende d'une seule image résume mal
un clip, et BLIP base reste générique. Dans la démo, les légendes servent à expliquer les résultats.
