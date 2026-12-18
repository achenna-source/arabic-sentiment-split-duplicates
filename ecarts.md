# Écarts au protocole principal v1

## Écart 1 (2026-12-17) : manque d'appariement supérieur à 10 % dans les tirages ALÉ

Cet écart est écrit après le noyau A (commit bf1f03f, tag noyau-a-v1) et avant toute écriture ou exécution du noyau B. Aucun modèle n'a été entraîné. Il est requis par la section 4 du protocole : « si le manque total dépasse 10 % de l'ensemble à retirer pour une tâche, un écart daté est écrit avant le lancement du noyau B ».

### Constat (results/ka/ka_summary.json)

Le manque est la part des items de l'ensemble à retirer dont le groupe n'a pas trouvé d'équivalent dans sa propre case (étiquette × quintile × taille). Il est identique sur les 99 tirages, car il dépend de la disponibilité des groupes, pas du hasard.

| Tâche | Variante DÉD (q80) | Exacte (e) | Fermée | Seuil 0,60 |
|---|---|---|---|---|
| L5u | 13,1 % | 10,3 % | 13,3 % | 17,4 % |
| L2u | 21,3 % | 22,8 % | 21,3 % | 19,5 % |
| L5b | 22,6 % | 23,9 % | 22,6 % | 25,8 % |
| L2b | 15,7 % | 13,9 % | 15,7 % | 14,2 % |
| A4u | 1,2 % | 8,7 % | 1,2 % | 1,0 % |
| A4b | 11,1 % | 50,0 % (4 items) | 10,5 % | 8,3 % |
| Hb | 7,2 % | 4,2 % | 7,2 % | 21,8 % |

Dans tous les cas, l'effectif total retiré reste dans la tolérance de 1 % grâce à l'ajustement par singletons de même étiquette majoritaire et de même quintile.

**Composition en étiquettes (au niveau des items, variante q80).** L'écart maximal entre l'ensemble à retirer et la moyenne des tirages vaut :
- 87 items en L5u, soit 5,2 % de l'ensemble retiré et 0,17 % de l'entraînement : 457 items 4 étoiles retirés par DÉD contre 370 en moyenne par ALÉ, et 847 items 5 étoiles contre 917 ;
- 14 items en L2u ;
- 6 items ou moins ailleurs.

**Cause.** Le protocole apparie chaque groupe sur son étiquette majoritaire. Les gros groupes génériques de LABR (textes courts répétés) mêlent des notes 4 et 5 et sont comptés entiers dans la classe majoritaire.

### Cause du manque

Les groupes les plus redondants (textes courts génériques, avis enregistrés deux fois) sont justement ceux qui ont un double dans le test. Ils sont donc presque tous dans l'ensemble à retirer, et le réservoir manque de groupes comparables.

L'algorithme gelé complète ensuite :
1. dans le quintile voisin ;
2. puis par des singletons de même étiquette majoritaire et de même quintile.

### Décision

Les tirages gelés du noyau A sont conservés tels quels, sans nouveau tirage. Trois raisons :
1. **Ce qui reste apparié.** La taille totale reste appariée, ainsi que l'étiquette majoritaire et le quintile pour la quasi-totalité des items.
2. **Sens du biais résiduel.** Le défaut d'appariement porte surtout sur la redondance. Là où un groupe de k copies ne trouve pas d'équivalent, ALÉ retire k textes distincts au lieu d'un seul. ALÉ prive donc le modèle de plus d'information distincte que DÉD, ce qui tend à baisser a(ALÉ) et donc E. Le biais attendu va contre H1 : il est conservateur.
3. **Pourquoi ne pas élargir les cases.** Des cases plus larges (par exemple taille 1 contre 2 ou plus) affaibliraient l'appariement de toutes les tâches, y compris celles où il est bon (A4u à 1,2 %).

### Ajouts au noyau B (descriptifs, sans effet sur les règles de décision)

Pour chaque tâche et chaque variante, le noyau B rapporte :
- la décomposition du manque par classe de taille et par étiquette ;
- le nombre de textes distincts (N(t) distincts) retirés par DÉD et, en moyenne, par ALÉ. C'est ce chiffre qui vérifie le point 2. Si, pour une tâche, ALÉ ne retire pas plus de textes distincts que DÉD, l'argument du biais conservateur tombe pour cette tâche, et l'article le dit ;
- la longueur moyenne (en mots) des items retirés par DÉD et par ALÉ ;
- la composition en étiquettes, au niveau des items, de DÉD et d'ALÉ.

H1, les tâches, la correction de Holm, les seuils et l'inférence restent inchangés.

## Écart 2 (2026-12-17) : précisions opérationnelles du noyau B et de l'analyse

Cet écart est écrit avant la lecture humaine et avant tout lancement du noyau B. Aucun modèle n'a été entraîné sur les données réelles. Il précise ce que le protocole laisse ouvert. Aucun point ne change une hypothèse, une tâche, un seuil ou une règle de décision.

1. **Réajustement du vectoriseur, calculé de façon exacte.**
   - Les comptes de n-grammes de tout le corpus sont calculés une fois.
   - Pour chaque condition, on recalcule sur le seul entraînement de la condition : le vocabulaire (min_df = 2, puis, pour le SVM, les 500 000 termes les plus fréquents, dans l'ordre que retient sklearn), l'idf, le tf sous-linéaire et la norme l2.
   - C'est la même opération qu'un TfidfVectorizer réajusté, sans relire les textes.
   - Le noyau compare les deux voies sur COMPLET et sur DÉD, pour chaque tâche et chaque modèle. Si les matrices diffèrent, il revient au TfidfVectorizer de sklearn pour toute la tâche.
   - L'ordre de stockage des colonnes à l'intérieur d'une ligne peut différer, ce qui peut changer le dernier bit d'un produit scalaire. L'accord des prédictions entre les deux voies est consigné.
2. **Parallélisme :** 4 processus. Chaque entraînement est déterministe, donc les résultats n'en dépendent pas. Si l'exécution parallèle échoue, le bloc est refait en série.
3. **Trois noyaux CPU :** b1 (L5u), b2 (L2u, L5b, L2b), b3 (A4u, A4b, Hb).
   - Ordre de priorité dans chaque tâche : SVM q80, SVM exacte, SVM COMPLET, SVM fermée, SVM 0,60, LR q80, LR exacte, LR COMPLET.
   - Arrêt de sécurité à 11 h. Tout bloc non lancé est consigné, et l'article le dit.
4. **LogisticRegression :**
   - variantes q80 et exacte, car l'une ou l'autre peut devenir principale après la lecture ;
   - tirages gelés r = 1 à 39, sur les 7 tâches ;
   - le paramètre multi_class n'est pas passé : avec le solveur saga, sklearn 1.6 ajuste un modèle multinomial dès qu'il y a plus de 2 classes ;
   - même type float32 que le SVM.
5. **Grappes du bootstrap :** les composantes à 0,80 (clu_q) servent pour toutes les variantes, y compris l'exacte et celle à 0,60. Pour la variante exacte, ces grappes sont plus grosses que les composantes exactes, ce qui est conservateur.
6. **E_clean strict :** les items non fuités dans la variante, sans voisin d'entraînement de Jaccard dans [0,50 ; 0,80) et non fuités à 0,80. Pour la variante exacte, les quasi-doublons sortent donc aussi.
7. **H2 rendue opérationnelle :**
   - E_leak > E_clean si le p_boot unilatéral de la différence, calculé sur les mêmes répliques, vaut au plus 0,05 ;
   - équivalence si l'intervalle percentile à 90 % de E_clean est inclus dans [−0,5 ; +0,5] ;
   - H2 est soutenue si les deux tiennent. Elle reste décisive sur L5u seulement.
8. **F1 macro :** E est calculé de la même façon, avec un intervalle bootstrap, sans test. Dans chaque réplique, la moyenne porte sur les classes présentes.
9. **Lecture :**
   - réponses acceptées : « oui », « non » et « douteux », sans tenir compte de la casse ; une case vide ou une autre réponse bloque l'analyse ;
   - la variante principale de chaque banc est écrite dans lecture/lecture_resultats.json ;
   - HARD, qui n'a pas de lecture, reste en q80 ;
   - une tâche A4u non testable n'est pas dite notable.
10. **Bras transformeur :**
    - la variante (q80 ou exacte) est celle que la règle de la lecture retient pour le banc ;
    - réglages par défaut de Hugging Face Trainer : décroissance des poids 0,01 sauf biais et LayerNorm, écrêtage de la norme du gradient à 1,0, AdamW (0,9 ; 0,999 ; 1e-8), échauffement de ⌈0,06 × nombre de pas⌉ pas puis décroissance linéaire jusqu'à 0 ;
    - remplissage dynamique par lot ;
    - ALÉ r utilise le tirage gelé r ;
    - E = moyenne de a(ALÉ r) moins moyenne de a(DÉD) sur les 3 graines. L'effet est dit « robuste au modèle » si E dépasse l'étendue des 3 graines de DÉD.
11. **Contrôles d'intégrité ajoutés :**
    - le noyau B vérifie que les sources ont les mêmes empreintes que pour le noyau A ;
    - il recalcule les ensembles à retirer, les drapeaux de fuite et le premier tirage, et s'arrête au moindre écart ;
    - l'analyse compare a_clean sous COMPLET avec la valeur de G0.
12. **Descriptifs ajoutés, calculés par le noyau B :**
    - les catégories automatiques des items fuités (section 10) ;
    - la fuite du test vers la validation pour ASTD et HARD (section 1 du protocole).

## Écart 3 (2026-12-18) : la lecture en aveugle est faite par deux lecteurs IA, à la demande de l'auteur

Cet écart est écrit avant toute lecture et avant tout lancement du noyau B. Aucune réponse n'existe encore. La feuille lecture/feuille_lecture.xlsx est vide.

### Ce qui change

La section 10 prévoyait une lecture par l'auteur, locuteur natif. Le 2026-12-18, l'auteur a demandé que la lecture soit faite par l'assistant IA. Elle est donc faite par deux lecteurs IA indépendants :
- deux instances neuves d'un grand modèle de langage (Claude Opus 5.5, Anthropic), lancées comme sous-agents ;
- sans accès au dépôt, à la clé (results/ka/sheet_key.json), au code, ni aux réponses de l'autre lecteur ;
- chacun reçoit seulement, par banc, un fichier texte avec l'identifiant de la paire, les deux textes et les consignes de la feuille (section 10, mot pour mot), ainsi que le genre de texte (critiques de livres pour LABR, tweets pour ASTD), comme le titre des onglets de la feuille ;
- consigne : juger chaque paire en la lisant, sans calcul de similarité par programme.

Les deux fichiers d'entrée sont produits par lecture_ia.py (commande export), qui ne lit pas la clé :
- **lecteur A :** l'ordre de la feuille ;
- **lecteur B :** un autre ordre (graine 20261221) et les deux textes de chaque paire permutés.

### Règle de décision, fixée avant la lecture

- Les réponses du lecteur A remplissent la colonne « réponse » de la feuille. La règle de 0,80 de la section 10 s'applique à elles seules, avec analyze_main.py lecture, sans changement. « Douteux » compte comme « non ».
- Le lecteur B sert à mesurer l'accord, par banc et par type de paire : accord en trois catégories, accord et kappa de Cohen en « oui » contre le reste. On rapporte aussi la précision des quasi-doublons sous le lecteur B et sous la combinaison prudente (« oui » seulement si les deux lecteurs disent oui). Ces chiffres sont descriptifs. Ils ne changent pas la variante retenue.
- Si la variante retenue diffère sous le lecteur B ou sous la combinaison prudente, l'article le dit. Le noyau B calcule de toute façon les deux variantes (q80 et exacte), et les deux sont rapportées.
- Une éventuelle lecture humaine ultérieure, partielle ou complète, sera rapportée comme mesure d'accord avec le lecteur A. Elle ne remplacera pas la décision.

### Conséquences pour l'article

- La précision des quasi-doublons est une précision jugée par un modèle de langage, pas par un locuteur natif. L'article le dit dans la méthode et dans les limites.
- Les taux de « oui » sur les paires exactes (contrôle d'attention) et sur les leurres (ce que le seuil manque) sont rapportés pour chaque lecteur.
- Les fichiers remis aux lecteurs et leurs réponses brutes sont commités dans lecture/lecteurs/.

## Écart 4 (2026-12-18) : type de GPU du bras transformeur fixé à T4

Daté avant le lancement du bras transformeur, après la lecture des résultats du noyau B (CPU). Rien dans cet écart ne touche l'analyse.

- **Changement :** `make_kernel_b.py --gpu` écrit `"machine_shape": "NvidiaTeslaT4"` dans les métadonnées du noyau k_bg.
- **Raison :** sans ce champ, Kaggle choisit lui-même la carte. Les autres noyaux GPU de l'auteur fixent la T4 ; ce choix rend le matériel connu d'avance. La carte utilisée est de toute façon écrite dans le manifeste du noyau (`gpu`).
- **Inchangé :** modèle et révision, réglages, graines, tirages, variante (q80 pour LABR et ASTD, d'après la lecture), règle de robustesse au modèle et analyse.
- **Lecture des résultats :** ce bras reste secondaire et descriptif (Q4). Les résultats du noyau B étant connus, l'article le dira : le bras transformeur a été lancé après la lecture de H1, sans aucun changement de réglage.
