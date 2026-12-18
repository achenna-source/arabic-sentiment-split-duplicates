# Résultat de G0 (2026-12-17)

Règle gelée appliquée par analyze_g0.py (commit 0dfb67c, tag protocole-g0-v1), sans écart.

Exécution du noyau Kaggle abdelbassetchenna/jjcit-c1-g0-leakage :
- version 1, sur CPU, en 526 s ;
- numpy 2.1.3, scikit-learn 1.6.1, pandas 2.3.3 ;
- commits des sources : LABR 7f8a53f, ASTD 0eac69a, HARD 503eb3f.

Contrôles de lecture :
- LABR compte 63 257 avis et ASTD 10 006 tweets. Les deux découpages de lignes donnent le même total, sans ligne vide.
- HARD compte 105 698 avis (utf-16, colonnes attendues), répartis en 84 558 pour l'entraînement, 10 570 pour la validation et 10 570 pour le test.

## Verdict : G0 PASSE (2 bancs sur 3)

Légende des colonnes :
- f : part des items de test qui ont un double dans l'entraînement ;
- f exact : part limitée aux doublons exacts après normalisation ;
- a_clean et a_leak : exactitude de TF-IDF + LinearSVC sur les items non fuités et sur les items fuités ;
- C : plafond de la baisse, en points d'exactitude.

| Tâche | n test | f | f exact | a_clean | a_leak | C (pts) |
|---|---|---|---|---|---|---|
| L5u | 12 651 | 0,091 | 0,084 | 0,460 | 0,784 | **4,90** |
| L2u | 10 211 | 0,093 | 0,086 | 0,897 | 0,967 | 0,96 |
| L5b | 2 935 | 0,034 | 0,032 | 0,395 | 0,770 | **2,06** |
| L2b | 3 288 | 0,055 | 0,054 | 0,815 | 0,989 | **1,01** |
| A4u | 1 999 | 0,053 | 0,011 | 0,678 | 0,838 | **1,69** |
| A4b | 636 | 0,019 | 0,005 | 0,476 | 0,667 | 0,99 |
| H2 | 10 570 | 0,031 | 0,025 | 0,928 | 0,982 | 0,22 |

Bancs :
- LABR passe (meilleur C 4,90) ;
- ASTD passe (meilleur C 1,69) ;
- HARD échoue (C 0,22).

## Constats descriptifs (non décisionnels)

**LABR**
- 10,0 % du corpus a un doublon exact normalisé ailleurs dans le corpus.
- En L5u, 7,5 % des items de test ont un double strictement identique, octet pour octet, dans l'entraînement. La part reste de 7,3 % parmi les textes de 5 mots ou plus : ce ne sont donc pas seulement des avis courts.
- En L5u, 8,0 % des items de test partagent le couple utilisateur et livre avec un item d'entraînement. Cela suggère des avis enregistrés deux fois.
- Écart mesuré a_all moins a_clean, sans témoin :
  - L5u : 2,94 points ;
  - L5b : 1,28 ;
  - L2b : 0,95 ;
  - L2u : 0,66.

**ASTD**
- La fuite vient surtout de quasi-doublons : en A4u, 4,2 % de quasi-doublons contre 1,1 % de doublons exacts (retweets retouchés).
- Parmi les items fuités d'A4u, 17 % n'ont aucun double portant la même étiquette (33 % en A4b). C'est du bruit d'étiquette visible à travers les doublons.

**HARD**
- 3,1 % de fuite sous une séparation aléatoire, mais le plafond reste bas, car l'exactitude est d'environ 93 %. Ce résultat est conforme au calcul fait avant la porte.

**Ce qui reste à faire**
- Le témoin par retrait aléatoire, la séparation entre fuite et bruit d'étiquette, et les modèles transformeurs relèvent du protocole principal.
- Avant toute rédaction, il faut contrôler à l'œil un échantillon de doublons LABR (même utilisateur, même livre).
