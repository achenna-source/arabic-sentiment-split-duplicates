# Protocole G0, version 1 (gelé le 2026-12-17, avant toute lecture des données)

Projet : fuite entre séparations dans les bancs de sentiment arabe (piste C1 du conseil du 2026-12-17, voir C:\claude\jjcit_arabic_injection\conseil_2_2026-12-17.md). Revue visée : JJCIT.

## 1. Question de la porte

La part des items de test qui ont un double (exact ou quasi exact) dans l'entraînement est-elle assez grande pour pouvoir déplacer l'exactitude de test d'au moins un point ?

G0 est une porte de faisabilité, pas le résultat de l'article. Elle ne comprend :
- ni témoin par retrait aléatoire ;
- ni modèle transformeur ;
- ni annotation du bruit d'étiquette.

Ces éléments relèvent du protocole principal, à écrire seulement si G0 passe.

## 2. Sources (gelées)

Les fichiers sont lus depuis les dépôts d'origine (branche master, raw.githubusercontent.com). Le noyau enregistre la somme SHA-256 de chaque fichier et l'empreinte du dernier commit de chaque dépôt.

- **LABR** (mohamedadaly/LABR, GPL-2.0) :
  - données : data/reviews.tsv ;
  - découpages officiels : data/{2,5}class-{balanced,unbalanced}-{train,test}.txt.
- **ASTD** (mahmoudnabil/ASTD, GPL-2.0) :
  - données : data/Tweets.txt ;
  - découpages officiels : data/4class-{balanced,unbalanced}-{train,validation,test}.txt.
- **HARD** (elnagara/HARD-Arabic-Dataset) : data/balanced-reviews.zip.

Les copies Hugging Face (mohamedadaly/labr, Elnagara/hard) sont exclues. Leurs premières lignes montrent la lettre ف corrompue (octets invalides), constat fait le 2026-12-17 par l'API de métadonnées.

## 3. Lecture (reproduction des lecteurs officiels)

### LABR
- Lignes ne commençant pas par « # », espaces de bord retirés, découpées par tabulation.
- Champs : note, review_id, user_id, book_id, texte (texte vide s'il manque).
- Indices de découpage : base 0, dans cet ordre de lignes.
- Classes : en 5 classes, la note de 1 à 5 ; en 2 classes, 1 et 2 donnent 0, 4 et 5 donnent 1. Contrôle : aucune note 3 dans un découpage à 2 classes.

### ASTD
- Lignes débarrassées des espaces de bord, découpées par tabulation.
- Le texte est le premier champ, l'étiquette (POS, NEG, NEUTRAL, OBJ) le dernier.
- Indices de découpage : base 0.

### HARD
- Fichier texte du zip, séparé par tabulation. Encodage essayé dans l'ordre : utf-16, utf-8-sig, utf-8.
- Colonnes exigées : « rating » et « review ».
- Étiquette binaire : note ≤ 2 donne 0, note ≥ 4 donne 1, note 3 exclue.
- HARD n'a pas de séparation officielle. On fixe une séparation 80/10/10 stratifiée par l'étiquette (train_test_split de scikit-learn, random_state = 42) :
  - d'abord 10 % pour le test ;
  - puis 1/9 du reste pour la validation.

Contrôle : les indices d'entraînement et de test d'une même tâche sont disjoints.

## 4. Tâches gelées

| Code | Banc | Découpage | Classes |
|---|---|---|---|
| L5u | LABR | 5class-unbalanced | 5 |
| L2u | LABR | 2class-unbalanced | 2 |
| L5b | LABR | 5class-balanced | 5 |
| L2b | LABR | 2class-balanced | 2 |
| A4u | ASTD | 4class-unbalanced | 4 |
| A4b | ASTD | 4class-balanced | 4 |
| H2 | HARD | 80/10/10, graine 42 | 2 |

## 5. Normalisation N(t)

Étapes, dans cet ordre :

1. NFKC.
2. Suppression des URL, des entités HTML, des mentions @… et du marqueur RT.
3. « _ » remplacé par une espace.
4. Suppression des signes diacritiques (U+0610 à U+061A, U+064B à U+065F, U+0670, U+06D6 à U+06ED) et du tatweel.
5. Remplacements : أ إ آ ٱ donnent ا ; ى donne ي ; ة donne ه ; ؤ donne و ; ئ donne ي.
6. Chiffres arabes-indiens et persans convertis en chiffres ASCII.
7. Minuscules.
8. Ponctuation, symboles et caractères de contrôle ou de format (catégories Unicode P, S, C) remplacés par une espace.
9. Toute suite de 3 caractères identiques ou plus réduite à 2.
10. Espaces réduites et retirées aux bords.

## 6. Doublons

Définitions :
- **Doublon exact** : N(test) = N(train), N non vide.
- **Quasi-doublon** : similarité de Jaccard ≥ 0,80 entre les ensembles de 5-grammes de caractères de N(test) et de N(train). Les textes de moins de 5 caractères n'ont que la voie exacte. Les 5-grammes sont hachés (crc32 modulo 2^31 − 1).
- **Item de test fuité** : il a un doublon exact ou un quasi-doublon dans l'entraînement de la même tâche.
- **f** = items de test fuités / items de test.

Recherche des quasi-doublons :
- MinHash à 128 permutations, en 32 bandes de 4 lignes, graine 20261217.
- Chaque candidat est vérifié par le calcul exact de la similarité de Jaccard sur les ensembles hachés.
- Le rappel théorique de cette recherche à J = 0,80 dépasse 0,9999999.

## 7. Modèle de référence

- **Entrées et pondération** : TF-IDF sur N(t), analyseur char_wb, n-grammes de 2 à 5, min_df = 2, sublinear_tf, au plus 500 000 attributs.
- **Classifieur** : LinearSVC (C = 1, random_state = 0, max_iter = 5000).
- **Entraînement** : sur tout l'entraînement officiel de la tâche, sans réglage.

Mesures :
- a_all : exactitude sur tout le test ;
- a_leak : exactitude sur les items de test fuités ;
- a_clean : exactitude sur les items de test non fuités.

## 8. Règle de la porte (décisionnelle)

- **Plafond** de chaque tâche : C = 100 × f × (1 − a_clean), en points d'exactitude. C'est la baisse maximale que le retrait des items fuités peut produire, puisque a_all − a_clean = f × (a_leak − a_clean) ≤ f × (1 − a_clean).
- **Banc** : un banc passe si au moins une de ses tâches gelées a C ≥ 1,00.
- **G0** passe si au moins 2 des 3 bancs (LABR, ASTD, HARD) passent.

Si G0 échoue, la piste C1 est close sans expérience supplémentaire.

Limite assumée : un modèle plus fort a un a_clean plus élevé, donc un plafond plus bas. Le plafond de G0 est donc optimiste pour les transformeurs. Le protocole principal recalculera le plafond pour chaque modèle.

## 9. Mesures descriptives (non décisionnelles)

- f_exact, f calculé sur les textes bruts (égalité stricte), et f limité aux textes de 5 mots ou plus.
- Intervalle de Wilson à 95 % de f.
- Doublons contradictoires parmi les items fuités :
  - au moins un double d'entraînement porte une autre étiquette ;
  - aucun double ne porte la même étiquette.
- Fuite test vers validation (ASTD, HARD).
- Taux de doublons dans tout le corpus.
- Pour LABR : part des items de test dont l'utilisateur, ou le couple utilisateur et livre, apparaît dans l'entraînement.
- a_all − a_clean (mesuré, sans témoin, donc non interprétable seul) et F1 macro.

## 10. Conduite

- Le noyau tourne sur CPU Kaggle, avec internet.
- Le script d'analyse (analyze_g0.py) est écrit et commité avant tout lancement.
- Toute modification après le gel est datée dans ecarts.md avant la lecture des résultats.
- Une correction de plantage qui ne change aucune définition est permise, et elle est notée.
