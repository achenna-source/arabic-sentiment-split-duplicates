# Résultats de l'expérience principale (2026-12-18)

## Exécution

- Analyse : analyze_main.py principal (gelé, tag noyau-b-v1), lancé sans modification sur les sorties du noyau B ; sorties dans results/analyse/ (analyse_principale.json, rapport_principal.md).
- Lecture : lecteur A, règle de 0,80 ; variante principale q80 pour LABR, ASTD et HARD (tag lecture-v1).
- Noyaux CPU Kaggle, version 1 chacun, numpy 2.1.3, scikit-learn 1.6.1, 4 processus :
  - b1 (L5u) : 85 min ;
  - b2 (L2u, L5b, L2b) : 37 min ;
  - b3 (A4u, A4b, Hb) : 23 min.
- Tous les blocs ont été lancés et sont complets : 281 SVM et 81 LR par tâche, aucun bloc manquant, aucun avertissement de convergence.
- Le bras transformeur n'a pas été lancé.

## Contrôles

- **Sources :** empreintes identiques à celles du noyau A, pour les trois noyaux.
- **Structures :** ensembles retirés, drapeaux de fuite et premier tirage recalculés à l'identique sur les 7 tâches.
- **Voie rapide :** matrices identiques à celles de sklearn sur COMPLET et DÉD, pour le SVM et la LR, sur les 7 tâches ; accord des prédictions 1,0.
- **Comparaison avec G0 :** sous COMPLET, a_all et a_clean sont exactement égaux à ceux de G0 sur les 7 tâches (écart 0,000000 point).
  - Le rapport automatique affiche « n.d. » à cette ligne, à cause d'un chemin de clé erroné : le script lit g0["a_clean"] au lieu de g0["model"]["a_clean"].
  - La comparaison a été refaite à la main le 2026-12-18. Cette ligne est descriptive et ne touche aucune règle de décision.

## H1 (LinearSVC, q80, Holm sur 4 tâches)

| Tâche | f | a(DÉD) | moyenne a(ALÉ) [min ; max] | E (points) | IC 95 % | p | Holm | Notable |
|---|---|---|---|---|---|---|---|---|
| L5u | 0,091 | 0,4595 | 0,4868 [0,4830 ; 0,4902] | 2,73 | [2,31 ; 3,16] | 0,010 | soutenue | oui |
| L5b | 0,034 | 0,3986 | 0,4096 [0,4031 ; 0,4143] | 1,10 | [0,53 ; 1,70] | 0,010 | soutenue | oui |
| L2b | 0,055 | 0,8136 | 0,8259 [0,8212 ; 0,8306] | 1,23 | [0,78 ; 1,70] | 0,010 | soutenue | oui |
| A4u | 0,053 | 0,6848 | 0,6836 [0,6768 ; 0,6893] | -0,12 | [-0,56 ; 0,34] | 0,750 | non soutenue | non |

Note du tableau :
- sur L5u, L5b et L2b, aucun des 99 tirages ALÉ n'est au niveau de DÉD ou en dessous ;
- p = 0,010 est le plancher du test de rang avec R = 99 ;
- p_boot vaut 0,0005 sur ces trois tâches.

**Issue, selon la table gelée :**
- **LABR :** gonflement établi, sur L5u, L5b et L2b.
- **ASTD :** non concluant. La borne haute de l'IC à 95 % d'A4u vaut 0,34 point, sous le seuil de notabilité de 0,5.
- **Bootstrap par utilisateur, L5u :** IC [2,30 ; 3,13], p_boot 0,0005.

## H2 et H3

**H2, décisive sur L5u : soutenue.**
- E_leak = 30,19 points [26,99 ; 33,41] ;
- E_clean = 0,00, avec un IC à 90 % de [-0,26 ; 0,27], inclus dans ±0,5 ;
- E_leak - E_clean = 30,19 [26,94 ; 33,44].

L'effet est entièrement porté par les items fuités.

**H3 (descriptive), sur L5u :**

| Groupe | E (points) | n |
|---|---|---|
| Concordants | +38,6 | 911 |
| Mixtes | +1,4 | 172 |
| Discordants | -12,3 | 63 |

Le même profil se retrouve sur L5b (+37,9 ; 0,0 ; -16,5) et sur A4u (+7,7 ; 0,0 ; -11,2).

**Lectures écrites d'avance (section 6 du protocole) :**
- **L2b :** E_clean = +0,57, avec un IC à 90 % de [0,25 ; 0,90]. Sa version stricte vaut aussi +0,57. Les doubles manqués ne sont donc pas des voisins de Jaccard entre 0,50 et 0,80 : il s'agit plutôt d'items proches à un niveau plus bas, ou d'un effet de contexte.
- **A4u :** E_clean = -0,34, avec un IC à 90 % de [-0,65 ; -0,01]. C'est le signe d'un témoin légèrement mal apparié, à dire tel quel.

## Sensibilités (sans correction)

- **L5u :** E de 2,51 (exacte), 2,74 (fermée) et 2,92 (0,60). Avec la LR : 2,34 en q80 et 2,23 en exacte.
- **L5b :** E de 1,06 à 1,33 selon la variante. Avec la LR : 0,21 [-0,36 ; 0,76] en q80. Le signe est le même, mais l'intervalle contient 0.
- **L2b :** E de 1,17 à 1,23. Avec la LR : 0,63 [0,28 ; 1,01].
- **A4u :** E de -0,12 à 0,16. Avec la LR : 0,05.
- **Tâches secondaires :**
  - L2u (le découpage d'AraBERT) : E = 0,4995 [0,29 ; 0,71], p = 0,010 ;
  - A4b : 0,03 [-1,00 ; 1,06] ;
  - Hb : -0,03 [-0,10 ; 0,03], le cas témoin attendu nul.

## Descriptifs (écart 1 et section 9)

**Argument de l'écart 1.** ALÉ retire plus de textes distincts que DÉD sur L5u (+483), L2u (+473), L2b (+43), L5b (+3), A4b (+1) et Hb (+584).
- Sur A4u, les deux en retirent 165, et le drapeau automatique vaut donc « False ».
- L'appariement d'A4u est presque parfait : le manque n'est que de 1,2 %, et il porte sur 2 items. L'argument du biais conservateur n'y est donc pas nécessaire.
- L'article le dit.

**Nature des items fuités d'A4u.**
- 87 des 105 items fuités sont objectifs (OBJ), la classe majoritaire (67 % du test).
- DÉD retire 143 items OBJ sur 166.
- Sous COMPLET, l'écart test seul d'A4u (0,84 point ; a_leak 0,838 contre a_clean 0,678) suggérait un gonflement. Le témoin apparié montre qu'il n'y en a pas : les items fuités sont simplement faciles.

**Catégories d'items fuités, L5u :**
- même utilisateur et même livre : 848, dont 762 de 5 mots ou plus ;
- autres utilisateurs : 254, dont 194 de moins de 5 mots ;
- même utilisateur et autre livre : 44.

**Fuite du test vers la validation :**
- A4u : 0,5 % en doublons exacts, 2,9 % en quasi-doublons ;
- A4b : 0,2 % et 0,6 % ;
- Hb : 1,3 % et 1,5 %.

## Reste à faire

- **Bras transformeur** (CAMeLBERT, L5u et A4u, environ 2,5 h de GPU) : il n'est lancé que si le quota laissé par τ-Twin le permet. Il faut d'abord exécuter `python kaggle/make_kernel_b.py --gpu`.
- Report des résultats dans le manuscrit.
