# Résultats semaine 2 : évaluation sur MSR-VTT

## Protocole

- **Données** : MSR-VTT, split de test 1k-A (1000 vidéos de 10 à 30 s, une légende par vidéo),
  récupéré depuis `huggingface.co/datasets/friedrichor/MSR-VTT`.
- **Tâche** : texte → vidéo. Pour chaque légende, on classe les 1000 vidéos ; la bonne vidéo
  doit arriver en tête.
- **Pipeline** : celui du prototype, sans aucun entraînement (zéro-shot). Images clés par détection
  de changement de scène (2 images analysées/s, seuil 0,35, au moins une image clé par seconde),
  soit 13,5 images clés par vidéo en moyenne.
- **Score d'une vidéo** :
  - *mean* : moyenne des embeddings des images clés, 1 vecteur par vidéo dans FAISS ;
  - *max* : meilleure image clé de la vidéo (c'est ce que fait `search.py` dans une longue vidéo).
- **Machine** : CPU 4 cœurs, sans GPU.

## Résultats (1000 requêtes)

| Modèle CLIP | Score | R@1 | R@5 | R@10 | Rang médian |
|---|---|---|---|---|---|
| ViT-B-32 (laion2b_s34b_b79k) | mean | **33,8** | 57,3 | 68,3 | 3 |
| ViT-B-32 (laion2b_s34b_b79k) | max | 32,9 | 57,3 | 66,1 | 4 |
| ViT-B-16 (laion2b_s34b_b88k) | mean | **34,7** | 59,1 | 69,9 | 3 |
| ViT-B-16 (laion2b_s34b_b88k) | max | 34,3 | 58,2 | 67,6 | 3 |

## Temps

| | ViT-B-32 | ViT-B-16 |
|---|---|---|
| Extraction des images clés (par vidéo) | 0,03 s | 0,03 s |
| Encodage des images clés (par vidéo, CPU) | 0,36 s | 1,33 s |
| Encodage d'une requête texte | 36 ms | 34 ms |
| Recherche FAISS (1000 vidéos) | 0,04 ms | 0,03 ms |

## Analyse

1. **CLIP zéro-shot fonctionne bien** : dans un tiers des cas la bonne vidéo est 1re sur 1000,
   et dans 2 cas sur 3 elle est dans le top 10. C'est du même ordre que les scores zéro-shot de
   CLIP publiés pour MSR-VTT (autour de 30 % en R@1), sans aucun entraînement.
2. **ViT-B-16 gagne environ 1 point** partout, mais l'indexation est 3,7 fois plus lente sur CPU.
   Pour la démo sur laptop, ViT-B-32 reste le bon compromis.
3. **mean vs max** : la moyenne est un peu meilleure pour retrouver une *vidéo* entière (elle
   lisse le bruit), alors que *max* sert à localiser un *moment* précis dans une longue vidéo.
   L'écart est faible (moins de 1 point en R@1), ce qui valide l'approche par image clé.
4. **La recherche est instantanée** : le coût d'une requête vient de l'encodage du texte (~35 ms) ;
   FAISS est négligeable à cette échelle.

## Changement dans le moteur

Les résultats de `search.py` sont maintenant fusionnés par **plan** : les images clés d'un même plan
forment un seul segment (début et fin du plan), noté par sa meilleure image. Le problème de la
semaine 1 (le 2e résultat était la suite du même plan) est corrigé.

## Pistes pour la suite

- Modèle plus gros (ViT-L-14) sur GPU (Colab) pour mesurer le gain.
- Requêtes en français avec un CLIP multilingue.
- Démo Streamlit (semaine suivante du plan).
