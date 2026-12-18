# Lecture en aveugle des doublons (section 10, écart 3), 2026-12-18

## Déroulement

- La lecture a été faite par deux lecteurs IA indépendants (Claude Opus 5.5), à la demande de l'auteur (écart 3, tag ecart-3, daté avant toute réponse).
- Chaque lecteur n'a reçu que le fichier de son banc : identifiants, textes et consignes (lecture/lecteurs/entree/). Aucun n'a eu accès à la clé, au dépôt ni aux réponses de l'autre.
- Lecteur A : ordre de la feuille. Lecteur B : autre ordre (graine 20261221), textes permutés dans chaque paire.
- Toutes les paires ont reçu une réponse : 139 pour LABR (L5u), 133 pour ASTD (A4u).
- Les réponses du lecteur A ont été copiées dans lecture/feuille_lecture.xlsx. La règle de 0,80 a été appliquée par analyze_main.py lecture, sans changement (lecture/lecture_resultats.json).

## Résultats (lecteur A, celui qui décide)

| Banc | Quasi-doublons : oui | Exactes : oui | Leurres [0,50 ; 0,80) : oui | Variante principale |
|---|---|---|---|---|
| LABR | 89/89 (1,000 ; IC95 [0,959 ; 1]) | 20/20 | 18/30 (0,60 ; IC95 [0,42 ; 0,75]) | q80 |
| ASTD | 83/83 (1,000 ; IC95 [0,956 ; 1]) | 20/20 | 17/30 (0,57 ; IC95 [0,39 ; 0,73]) | q80 |

Note du tableau : sur les leurres, LABR compte 5 non et 7 douteux, ASTD 3 non et 10 douteux. Les intervalles sont de Wilson.

Conséquences :
- Les deux bancs gardent la variante à 0,80. A4u reste testable.
- Les deux lecteurs jugent la totalité des quasi-doublons comme de vraies copies.
- La règle donne la même variante sous le lecteur B et sous la combinaison prudente (« oui » si les deux disent oui).

## Accord entre les lecteurs (lecture/accord_lecteurs.md)

- **LABR :** accord de 0,971 en trois catégories, 0,993 en « oui » contre le reste, kappa 0,953.
- **ASTD :** accord de 0,962 en trois catégories, 0,970 en « oui » contre le reste, kappa 0,829.
- Les désaccords ne portent que sur des leurres. Le lecteur B dit oui à 19/30 leurres pour LABR et à 17/30 pour ASTD.

## Ce que montrent les leurres

Plus de la moitié des paires de Jaccard compris entre 0,50 et 0,80 sont jugées comme le même texte retouché. Le seuil de 0,80 manque donc de vraies copies.

La prévalence mesurée à 0,80 est une borne basse, et l'effet estimé en q80 est prudent. La variante à 0,60, que le noyau B calcule comme analyse de sensibilité, prend de ce fait plus d'intérêt. Elle sera rapportée à côté de la variante principale, sans remplacer celle-ci (règle fixée d'avance).

## Copies tronquées (constat ajouté après la lecture, descriptif)

Le lecteur A a signalé un cas que les consignes ne règlent pas. L'un des deux textes s'arrête en plein mot ou en pleine phrase, et l'autre en est la version complète. Il a répondu « oui » dans ce cas.

Un comptage automatique a été ajouté après la lecture (lecture_ia.py troncatures, lecture/troncatures.json) :
- **LABR :** 62 des 89 quasi-doublons sont des copies tronquées. Le texte court garde en médiane 89 % de la longueur du texte long. Deux seulement en gardent moins de 75 %.
- **ASTD :** 18 sur 83, avec une médiane de 94 % et aucune sous 75 %.

Même si l'on comptait ces deux fortes troncatures comme « non », la précision de LABR serait de 87/89 (0,978) et la décision ne changerait pas.

Ces troncatures sont un trait des données : les mêmes critiques ont été recueillies deux fois, l'une coupée. Pour la fuite, une copie tronquée reste une copie : le modèle a vu la plus grande part du texte.

## Limites à dire dans l'article

- La précision est jugée par un modèle de langage, pas par un locuteur natif.
- Une précision de 100 % ne permet pas, à elle seule, de distinguer un détecteur précis d'un lecteur indulgent. Plusieurs éléments vont contre l'indulgence générale :
  - les lecteurs disent « non » ou « douteux » à 12 et 13 leurres sur 30 ;
  - ils s'accordent fortement entre eux.

  La feuille n'a toutefois aucun témoin négatif garanti, car les leurres ne sont pas des non-copies par construction.
- Une lecture humaine partielle reste possible. Si elle est faite, elle sera rapportée comme mesure d'accord et ne changera pas la décision (écart 3).
