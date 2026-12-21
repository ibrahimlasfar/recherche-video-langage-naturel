# Ablations : fréquence d'échantillonnage et requêtes en français

Même protocole que dans `RESULTATS_SEMAINE2.md` : MSR-VTT 1k-A, 1000 requêtes texte → vidéo,
CLIP zéro-shot, CPU 4 cœurs. Les fichiers bruts sont dans `results/`.

## 1. Fréquence d'échantillonnage (ViT-B-32)

| Échantillonnage | Images par vidéo | R@1 (mean) | R@5 | R@10 | MdR | R@1 (max) |
|---|---|---|---|---|---|---|
| Uniforme 0,5 img/s | 8,3 | 34,1 | 57,1 | 66,8 | 4 | 31,0 |
| Uniforme 1 img/s | 16,0 | **34,4** | 57,1 | 67,4 | 3 | 32,2 |
| Uniforme 2 img/s | 23,8 | 34,0 | 57,3 | 68,0 | 3 | 32,4 |
| Par plans (notre méthode, au moins 1 img/s) | 13,5 | 33,8 | 57,3 | 68,3 | 3 | 32,9 |

**Ce qu'on en retient**

- Sur MSR-VTT, la fréquence change très peu le score (entre 33,8 et 34,4 en R@1, ce qui reste
  dans le bruit pour 1000 requêtes). Les clips font 10 à 30 s et ne contiennent souvent qu'un ou
  deux plans : quelques images suffisent pour les résumer.
- Le coût, lui, change beaucoup : 0,5 img/s demande presque 3 fois moins d'images à encoder que
  2 img/s, pour le même score.
- Avec le score *max* (meilleure image), plus d'images aide un peu (31,0 → 32,4), et la sélection
  par plans obtient le meilleur score *max* (32,9) avec moins d'images que 2 img/s. C'est le score
  qui compte pour localiser un moment dans une longue vidéo.
- MSR-VTT ne permet pas de mesurer l'intérêt réel de la détection de plans, qui sert surtout dans
  les vidéos longues. Il faudra l'évaluer sur des vidéos annotées avec début et fin (étape suivante).

## 2. Requêtes en français

Les 1000 légendes ont été traduites en français automatiquement (MarianMT `opus-mt-en-fr`),
puis utilisées comme requêtes.

| Méthode | Requêtes | R@1 | R@5 | R@10 | MdR | Temps par requête (CPU) |
|---|---|---|---|---|---|---|
| CLIP ViT-B-32 (référence) | anglais | 33,8 | 57,3 | 68,3 | 3 | 36 ms |
| CLIP ViT-B-32, français tel quel | français | 16,8 | 35,5 | 44,6 | 15 | 36 ms |
| **Traduction FR→EN (opus-mt-fr-en) + CLIP ViT-B-32** | français | **31,4** | 53,9 | 65,3 | 4 | 36 + 161 ms |
| CLIP multilingue (xlm-roberta-base-ViT-B-32) | français | 29,9 | 52,0 | 62,1 | 5 | 89 ms |
| CLIP multilingue (xlm-roberta-base-ViT-B-32) | anglais | 33,7 | 56,9 | 68,1 | 4 | 94 ms |

**Ce qu'on en retient**

- Envoyer du français directement à CLIP divise le R@1 par deux : la traduction est indispensable.
- La traduction FR→EN récupère presque tout (31,4 contre 33,8 en anglais) et bat le CLIP
  multilingue (29,9). Elle ajoute environ 160 ms par requête sur CPU, ce qui reste acceptable.
- Biais à signaler dans le rapport : les requêtes françaises viennent elles-mêmes d'une traduction
  automatique, ce qui favorise un peu l'aller-retour. Des requêtes écrites à la main seront plus
  variées.
- Choix retenu pour la démo : traduction FR→EN (`search.py --fr`) avec ViT-B-32.

## 3. Changements dans le code

- `search.py --fr` : traduit la requête en anglais avant CLIP.
- `videosearch/translate.py` : traduction MarianMT (chargée une seule fois).
- `evaluate_msrvtt.py` : options `--uniform`, `--queries` et `--translate`.
- `make_french_queries.py` : construit les requêtes françaises de MSR-VTT.
