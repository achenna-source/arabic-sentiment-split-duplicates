# Protocole principal, version 1 (2026-12-17)

Ce protocole fait suite à G0, passée le 2026-12-17 (tag g0-passe, voir resultats_G0.md). Il intègre la relecture méthodologique du même jour (revue_protocole_2026-12-17.md). Il est gelé avant toute nouvelle exécution.

Il reprend sans changement les éléments suivants de protocole_G0.md (sections 2 à 6) :
- les sources ;
- les lecteurs ;
- les découpages ;
- la normalisation N(t) ;
- la définition des doublons (exact : N égal ; quasi : Jaccard ≥ 0,80 sur les 5-grammes de caractères) ;
- la recherche MinHash.

Les mesures de prévalence de G0 sont déterministes et sont reprises comme résultats descriptifs.

Les découpages de validation d'ASTD et de HARD ne servent ni à l'entraînement ni à aucune sélection. On rapporte seulement la fuite du test vers la validation.

## 1. Questions

- **Q1. Prévalence.** Quelle part des items de test a un double dans l'entraînement ? Combien de textes fuités sont distincts, et de quelle nature sont ces doubles ?
- **Q2. Gonflement.** Un modèle entraîné sans les doubles des items de test obtient-il un score plus bas qu'un modèle privé d'autant d'items comparables tirés au hasard ? Le test est le même pour les deux.
- **Q3. Fuite et incohérence d'étiquette.** L'effet diffère-t-il selon que les doubles portent la même étiquette que l'item de test ou une autre ? Quel taux minimal d'incohérence d'étiquette les doublons révèlent-ils ?
- **Q4. Transformeur.** Avec un modèle préentraîné (CAMeLBERT), l'effet garde-t-il le même signe ? Ce bras est secondaire et dépend du GPU disponible.

## 2. Tâches

- **Tâches principales** (plafond C ≥ 1,00 point en G0) : L5u, L5b, L2b, A4u.
- **Tâches secondaires**, décrites sans test décisionnel : L2u, A4b, Hb.
  - Hb est la tâche HARD binaire, appelée H2 dans G0. Elle est renommée pour ne pas être confondue avec l'hypothèse H2.
  - Hb sert de cas témoin : son écart test seul est borné à 0,22 point par le plafond de G0.

## 3. Graphe des doublons et grappes

Pour chaque tâche, on construit un graphe sur l'union de l'entraînement et du test :
- les nœuds sont les items ;
- une arête relie deux items doubles l'un de l'autre (exact, ou Jaccard ≥ 0,80).

Les doubles internes au test et internes à l'entraînement y sont inclus.

Une **grappe** est une composante connexe contenant au moins un item de test. Les items de test sans arête forment des grappes d'un seul élément. Les grappes sont les unités du bootstrap (section 7).

Pour les analyses de sensibilité, on repère aussi les voisins de Jaccard dans [0,50 ; 0,80) et [0,60 ; 0,80). Le rappel théorique de MinHash (32 bandes de 4 lignes) est d'environ 0,87 à J = 0,50 et de 0,99 à J = 0,60. On le rapporte.

On rapporte aussi :
- le nombre d'items de test fuités ;
- le nombre de textes fuités distincts (N(t) distincts) ;
- le nombre de grappes fuitées ;
- la part du test dans la plus grande grappe.

## 4. Conditions d'entraînement

Le test officiel complet reste inchangé. Seul l'entraînement varie.

### Retraits

- **D_tr :** items d'entraînement reliés directement, par une arête, à au moins un item de test.
- **DÉD :** l'entraînement privé de D_tr. C'est la condition principale.
- **DÉD-fermé** (sensibilité) : l'entraînement privé de tout item d'entraînement situé dans une grappe fuitée (fermeture transitive à 0,80).
- **DÉD-0,60** (sensibilité) : comme DÉD, avec un seuil de Jaccard de 0,60.

### Témoin aléatoire apparié (ALÉ r)

On retire des items hors de l'ensemble à retirer, appariés à cet ensemble, en tirant par groupes de copies.

**Unité de tirage.** L'unité est le groupe de copies d'entraînement : les items qui partagent le même N(t).

**Description de l'ensemble à retirer.** On le décrit groupe par groupe, selon trois critères :
- l'étiquette majoritaire du groupe (en cas d'égalité, la plus petite) ;
- le quintile de longueur, mesurée en mots de N(t) sur tout l'entraînement de la tâche ; les bornes en double sont fusionnées et le nombre de quintiles effectifs est consigné ;
- la taille du groupe dans l'entraînement : 1, 2, 3, ou 4 et plus.

**Tirage.** Dans chaque case, on tire sans remise autant de groupes hors de l'ensemble à retirer, avec la graine 20261218 + r.
- Si une case manque de groupes, on les prend tous, puis on complète dans le quintile voisin de même étiquette et de même taille.
- Dans la classe « 4 et plus », chaque groupe de l'ensemble à retirer est remplacé par le groupe disponible de taille la plus proche.
- L'effectif total retiré est ensuite ajusté avec des singletons de même étiquette et de même quintile, jusqu'à |écart| ≤ 1 % de l'ensemble à retirer.

**Contrôles rapportés par le noyau A :**
- le taux de remplissage de chaque case ;
- le manque total ;
- le recouvrement moyen entre tirages (Jaccard des ensembles retirés, sur toutes les paires de tirages) ;
- la composition en étiquettes des groupes mixtes retirés, dans DÉD et dans ALÉ.

**Règle :** si le manque total dépasse 10 % de l'ensemble à retirer pour une tâche, un écart daté est écrit avant le lancement du noyau B.

**Nombre de tirages R.**
- R = 99 pour DÉD avec LinearSVC ;
- R = 39 pour DÉD-fermé, DÉD-0,60 et LogisticRegression ;
- R = 3 pour le transformeur.

**Interprétation.** ALÉ contrôle la taille d'entraînement perdue, la composition en étiquettes, la longueur et la redondance des items retirés. La différence entre ALÉ et DÉD estime l'effet d'avoir vu les doubles, sous l'hypothèse que cet appariement suffit.

**COMPLET.** L'entraînement officiel entier, qui reproduit le cadre des articles publiés. Il sert aux mesures descriptives (section 6).

## 5. Modèles

### Principal : LinearSVC, sur CPU, sans préentraînement
- TF-IDF char_wb sur N(t), n-grammes de 2 à 5, min_df = 2, sublinear_tf, au plus 500 000 attributs.
- LinearSVC (C = 1, random_state = 0, max_iter = 5000).
- Le vectoriseur est réajusté dans chaque condition. Les avertissements de convergence sont consignés.

### Robustesse : LogisticRegression, sur CPU
- TF-IDF en mots sur N(t), uni- et bigrammes, min_df = 2, sublinear_tf.
- LogisticRegression multinomiale (C = 1, solveur saga, max_iter = 2000, random_state = 0).

### Secondaire : CAMeLBERT, sur GPU, conditionnel
- **Modèle :** CAMeL-Lab/bert-base-arabic-camelbert-mix, révision 9be352797bdf28a9ae21e2ae582aaaca7abdb22d, Apache-2.0.
- **Tâches :** L5u et A4u.
- **Texte et troncature :** texte brut, troncature à 256 jetons (LABR) ou 128 (ASTD).
- **Réglages :**
  - lr 2e-5, lot de 32 ;
  - 2 époques (LABR) ou 4 (ASTD) ;
  - échauffement 6 %, décroissance des poids 0,01, fp16 ;
  - aucun réglage, aucun arrêt précoce, aucune sélection.
- **Conditions :**
  - DÉD avec les graines 0, 1 et 2 ;
  - ALÉ r (r = 1, 2, 3) avec la graine r − 1.

  Cela fait 6 entraînements par tâche, sans COMPLET.
- **Budget :** environ 2,5 h de GPU. Le bras ne tourne que si le quota laissé par τ-Twin le permet ; sinon l'article le dit.

## 6. Mesures

- **Mesures :**
  - principale : l'exactitude sur le test officiel complet ;
  - secondaire : le F1 macro.
- **Gonflement :** E = moyenne sur r de a(ALÉ r) − a(DÉD), en points.
- **Effet local :**
  - E_leak : même calcul sur les items de test fuités ;
  - E_clean : même calcul sur les items non fuités.

  On a E = f × E_leak + (1 − f) × E_clean.
- **E_clean strict :** E_clean recalculé sans les items de test qui ont un voisin d'entraînement de Jaccard dans [0,50 ; 0,80).
- **Lecture écrite d'avance :**
  - E_clean > 0 signale des doubles manqués par le seuil ;
  - E_clean < 0 signale un témoin mal apparié.
- **Décomposition des items fuités en trois groupes :**
  - concordants : tous leurs doubles portent leur étiquette ;
  - mixtes ;
  - discordants : aucun double ne porte leur étiquette.

  E est calculé pour chaque groupe.
- **Descriptif sous COMPLET :**
  - écart test seul a_all − a_clean ;
  - plafond 100 × f × (1 − a_clean). Il borne l'écart test seul, pas E, qui peut le dépasser.
- **Taille d'entraînement :** a(COMPLET) − moyenne sur r de a(ALÉ r), et le rapport E / C.

## 7. Inférence

**Bootstrap à deux niveaux** (B = 2000, graine 20261219). À chaque réplique :
- on rééchantillonne les grappes de test avec remise ;
- on rééchantillonne avec remise les R tirages ALÉ ;
- on calcule E*.

On en tire un intervalle percentile à 95 %, et p_boot = (1 + #{E* ≤ 0}) / (B + 1).

**Test de rang.** p_rang = (1 + #{r : a(ALÉ r) ≤ a(DÉD)}) / (R + 1), calculé sur le test complet.

**p décisionnel :** p = max(p_boot, p_rang). La décision suit p. L'intervalle bootstrap reste descriptif.

Avec R = 99, les ex aequo comptent contre DÉD, ce qui est conservateur. Aux seuils de Holm (0,0125 ; 0,0167 ; 0,025 ; 0,05), cela impose :
- aucun tirage au niveau de DÉD ou en dessous aux étapes 1 et 2 ;
- au plus 1 tirage à l'étape 3 ;
- au plus 4 tirages à l'étape 4.

Le test de rang suppose que DÉD et les tirages sont échangeables, ce que l'appariement ne rend qu'approximativement.

**Sensibilité pour LABR :** bootstrap sur les composantes de l'union « doublons ∪ même utilisateur ». Deux items sont reliés s'ils sont doubles ou s'ils ont le même utilisateur.

**Effet minimal détectable,** gelé avant lancement. C'est un ordre de grandeur, calculé à partir de G0 :
- SE ≈ √(d_leak + d_clean) / n ;
- d_leak = k × |a_leak − a_clean| ;
- d_clean = 4 % des items non fuités, hypothèse d'items qui changent de prédiction entre modèles réentraînés ;
- puissance 80 %.

| Tâche | MDE, unilatéral α = 0,05 (points) | MDE, α = 0,0125 (points) | Écart test seul en G0 (points) |
|---|---|---|---|
| L5u | 0,57 | 0,70 | 2,94 |
| L5b | 1,04 | 1,29 | 1,28 |
| L2b | 0,94 | 1,17 | 0,95 |
| A4u | 1,20 | 1,48 | 0,84 |

**Conséquence assumée :** seule L5u a une puissance confortable. Les trois autres tâches sont au bord de la détection, et un non-rejet y sera dit « non concluant ».

Cette table ignore la dispersion entre tirages, dont dépend p_rang. Elle est donc optimiste.

## 8. Hypothèses et règles de décision (gelées)

### H1 (principale)

Pour chaque tâche principale, avec LinearSVC et DÉD : E > 0.

- **Correction :** Holm sur les 4 tâches principales, avec α = 0,05, appliquée aux p décisionnels.
- **Notabilité :** un effet est dit pratiquement notable si l'estimation ponctuelle de E vaut au moins 0,5 point.
- **Conclusions par banc :**
  - LABR : « le découpage officiel de LABR gonfle les scores » si H1 est soutenue sur L5u ; la portée s'étend aux autres tâches LABR soutenues ;
  - ASTD : la même phrase exige H1 sur A4u ;
  - les deux bancs à la fois : il faut les deux.

### Table des issues

| Issue | Ce que dit l'article |
|---|---|
| L5u et A4u soutenues | Gonflement dans les deux découpages officiels |
| L5u seule | Gonflement établi pour LABR ; ASTD non concluant, avec la borne supérieure de son intervalle |
| A4u seule | Gonflement établi pour ASTD ; LABR non concluant (issue inattendue, à examiner) |
| L5b ou L2b soutenue, sans L5u | Effet rapporté pour cette tâche seulement, sans conclusion pour le banc, et signalé comme inattendu au vu de la puissance |
| Aucune | « L'intervalle à 95 % exclut un gonflement supérieur à U points », U étant la borne haute, tâche par tâche. Prévalence, incohérence d'étiquette et découpages nettoyés restent les apports. |

**E < 0** est rapporté avec son intervalle bilatéral, sans interprétation causale.

**A4u non testable** (section 10) : elle reste dans la famille de Holm avec p = 1, pour qu'on ne puisse pas jouer sur la taille de la famille.

### H2

E_leak > E_clean, et E_clean équivalent à 0 : son intervalle à 90 % est inclus dans [−0,5 ; +0,5] point (deux tests unilatéraux à 5 %, marge égale au seuil de notabilité). Le test est décisif sur L5u seulement et descriptif ailleurs, où la puissance ne permet pas l'équivalence.

### H3 (descriptive)

E est positif sur les concordants et négatif ou nul sur les discordants.

### Sensibilités, sans correction

- DÉD-fermé et DÉD-0,60 ;
- E_clean strict ;
- bootstrap par utilisateur pour LABR ;
- LogisticRegression : on rapporte l'accord de signe et l'intervalle.

### Transformeur

On rapporte le signe de E et la dispersion sur 3 graines. L'effet n'est dit « robuste au modèle » que si E dépasse l'étendue des graines de DÉD. Aucun test de signification.

## 9. Taux minimal d'incohérence d'étiquette

- **Groupes :** items du corpus entier dont le texte brut est identique (octet pour octet après retrait des espaces de bord), groupes de taille 2 ou plus.
  - En sensibilité : groupes sur N(t). Cette normalisation efface les émojis et la ponctuation, ce qui peut fusionner des textes de sentiment opposé.
- **Groupe incohérent :** au moins 2 étiquettes distinctes dans l'espace de la tâche.
- **Taux :** TMI = Σ (taille du groupe − effectif de l'étiquette majoritaire) / N, avec N = nombre d'items étiquetés de l'espace considéré. En 2 classes, les notes 3 sont exclues de N et des groupes.
- **Calcul :** en 5 classes et en 2 classes pour LABR, en 4 classes pour ASTD, en 2 classes pour HARD ; aussi limité aux textes de 5 mots ou plus.
- **Lecture :**
  - en 2 classes et pour ASTD, et sous l'hypothèse « même texte, même sentiment », TMI est une borne basse du bruit d'étiquette ;
  - en 5 classes, c'est une incohérence de note, pas forcément une erreur.
- **LABR :** groupes de même couple (utilisateur, livre), classés selon que les textes sont identiques, quasi identiques ou différents, et selon que les notes sont égales ou non. C'est un constat d'intégrité des données.
- **Comparaison :** avec l'estimation manuelle d'Alhawarat et al. (2026) sur HARD, en signalant que la méthode diffère.

## 10. Contrôle humain des doubles, en aveugle et avant tout modèle

### Ordre d'exécution

Le noyau A (sur CPU, sans aucun modèle) calcule :
- la prévalence ;
- les graphes et les grappes ;
- les retraits et les tirages, pour les deux versions (exacte et quasi, exacte seule) ;
- les taux d'incohérence.

Il exporte ensuite la feuille de lecture. Les modèles ne tournent qu'après la lecture, dans le noyau B.

La précision est mesurée par item fuité, sur son double de plus forte similarité. Ce n'est pas la précision de toutes les paires retirées dans D_tr.

### Feuille de lecture, par banc (L5u, A4u)

- Tous les items de test fuités par quasi-doublon seulement, environ 89 en L5u et 84 en A4u. Chacun est apparié à son double d'entraînement de plus forte similarité.
- 20 paires exactes tirées au hasard.
- 30 paires leurres de Jaccard dans [0,50 ; 0,80), tirées au hasard.
- Ordre mélangé (graine 20261220). Étiquettes, similarité et type de paire masqués.

### Lecture

L'auteur (locuteur natif) répond à une seule question : « même texte, à des retouches près ? », par oui, non ou douteux. « Douteux » compte comme « non ».

### Mesures

- **Précision des quasi-doublons :** oui / total, avec un intervalle de Wilson.
- **Taux de oui sur les leurres :** il mesure ce que le seuil manque.
- **Taux de oui sur les exactes :** il contrôle la normalisation.

### Règle

Si la précision des quasi-doublons est inférieure à 0,80 pour un banc, l'analyse principale de ce banc se fait avec les doublons exacts seulement. Le noyau B calcule de toute façon les deux versions. Si A4u est ainsi replié (f exact ≈ 1,1 %), la tâche est déclarée non testable, pas négative.

### Catégories automatiques

- LABR : même utilisateur et même livre ; même utilisateur et autre livre ; autres utilisateurs.
- ASTD : texte identique après retrait de RT, mentions et liens ; quasi-copie.
- Les deux : moins de 5 mots, ou non.

## 11. Découpages nettoyés (livrable)

Pour chaque découpage officiel, on publie :
- les indices de test sans double dans l'entraînement ;
- les indices d'entraînement privés de D_tr ;
- les grappes.

Ce sont des listes d'indices sur les fichiers d'origine, diffusées sous GPL-2.0 comme les sources, sur GitHub puis Zenodo.

## 12. Exécution et gel

1. Gel de ce protocole (tag protocole-principal-v1).
2. Noyau A, analyse descriptive, feuille de lecture : code testé sur données synthétiques, commité et étiqueté avant lancement.
3. Lecture humaine, consignée dans un fichier commité.
4. Noyau B, sur CPU, et analyze_main.py, commités avant lancement.
5. Noyau GPU, si le quota le permet.

Toute modification après le gel est datée dans ecarts.md avant la lecture des résultats concernés.

**Recherche bibliographique,** hors expérience : recenser les articles qui rapportent des scores sur les découpages officiels de LABR et d'ASTD, dont ceux de JJCIT. Elle sert à situer l'enjeu, sans méta-analyse.

## 13. Limites assumées d'avance

- La contamination du préentraînement de CAMeLBERT par ces corpus publics ne peut pas être retirée. Les modèles sans préentraînement servent de référence.
- L'appariement d'ALÉ peut ne pas suffire. E_clean en sert d'indicateur.
- Le seuil de 0,80 et la normalisation sont des choix. Les leurres et DÉD-0,60 en mesurent l'effet.
- La fuite d'utilisateur dans LABR (même utilisateur, autre livre ; environ 86 % des items de test en L5u) n'est pas traitée. Elle est seulement signalée.
- HARD n'a pas de découpage officiel : ses résultats valent pour une séparation aléatoire usuelle, pas pour des articles précis.
- Trois des quatre tâches principales ont une puissance limitée (section 7).
