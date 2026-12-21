# Vidéo de test : video_test.mp4

Montage de 8 clips du jeu de test MSR-VTT (2 min 02 s, 640×360, 3 Mo, sans son).

| Clip | Début → fin | Contenu |
|---|---|---|
| 1 | 0:00 → 0:11 | Un couple promène un chien sur la plage |
| 2 | 0:11 → 0:37 | Course de voitures rouges (jeu vidéo) |
| 3 | 0:37 → 0:52 | Un surfeur sur une vague |
| 4 | 0:52 → 1:08 | Un homme joue de la guitare |
| 5 | 1:08 → 1:19 | Un chat lèche un bébé |
| 6 | 1:19 → 1:37 | Course de chevaux (télévision) |
| 7 | 1:37 → 1:49 | Match de basket |
| 8 | 1:49 → 2:02 | Un chef cuisine sur scène |

## Requêtes à essayer (bascule « français » activée)

| Requête | Moment trouvé (1er résultat) |
|---|---|
| un couple et un chien sur la plage | 0:00 → 0:11 |
| une voiture de course rouge | 0:08 → 0:36 |
| un surfeur sur une vague | 0:37 → 0:55 |
| un homme qui joue de la guitare | 0:51 → 1:09 |
| un chat et un bébé | 1:07 → 1:21 |
| une course de chevaux | 1:20 → 1:39 |
| des joueurs de basket | 1:36 → 1:50 |
| un chef qui cuisine | 1:52 → 2:00 |

Les 8 requêtes trouvent le bon clip en 1er résultat (vérifié avec `search.py --fr`).

Pour le suivi : cherche « un chat noir », choisis « tous les objets » dans « Objet à suivre », puis
clique sur « 🎯 Suivre » sur le 1er résultat. Le chat est suivi de 1:08,8 à 1:19,3 (fin du clip).

Pour montrer un échec : « un homme en chemise rouge » renvoie d'abord la guitare aux couleurs
rouges (0:51), et le clip du chef, où un homme porte du rouge, n'arrive qu'en 2e position. CLIP associe mal une couleur
à une personne précise.
