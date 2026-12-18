# Relecture méthodologique du protocole principal (2026-12-17)

Un relecteur indépendant a lu le brouillon du protocole, protocole_G0.md, resultats_G0.md et le code du noyau G0. Il n'avait pas accès au raisonnement de l'assistant. Verdict : corrections majeures. Ci-dessous, chaque demande et la suite qui lui a été donnée dans la version 1.

| N° | Demande | Suite dans la v1 |
|---|---|---|
| 1 | Prendre en compte la variance entre tirages | R = 99 ; p_rang ; p = max(p_boot, p_rang) ; tirages ALÉ rééchantillonnés dans le bootstrap (sections 4 et 7) |
| 2 | Items de test non indépendants | Bootstrap par grappes (composantes du graphe des doublons sur entraînement et test) ; nombre de textes fuités distincts rapporté (sections 3 et 7) |
| 3 | La redondance biaise E vers 0 | Tirage par groupes de copies, appariés sur étiquette × quintile × taille du groupe ; formule « estime, sous l'hypothèse que l'appariement suffit » (section 4) |
| 4 | Chaînes et doubles sous le seuil | DÉD-fermé, DÉD-0,60, E_clean strict, lecture écrite d'avance ; H2 testée par équivalence à ±0,3 point (sections 4, 6 et 8) |
| 5 | Règles de décision | Holm sur les 4 tâches, conclusions par banc, table des issues, notabilité sur l'estimation ponctuelle, E < 0 rapporté en bilatéral, formule du nul corrigée, effet minimal détectable gelé (sections 7 et 8) |
| 6 | Contrôle humain | Lecture de tous les quasi-doublons fuités, en aveugle, avec 30 leurres ; « douteux » compte comme « non » ; aucun modèle avant la lecture (noyaux A et B) ; A4u replié déclaré non testable (section 10) |
| 7 | Borne du bruit et normalisation | Taux sur textes bruts identiques, N(t) en sensibilité ; N sans les notes 3 ; textes de 5 mots ou plus ; intitulé « taux minimal d'incohérence » (section 9) |
| 8 | Bras transformeur incohérent | DÉD avec 3 graines, ALÉ r avec la graine r − 1, COMPLET retiré ; « même signe » ; « robuste » seulement au-delà de l'étendue des graines (sections 1, 5 et 8) |
| 9 | Cohérence avec G0 et libellés | Validation non utilisée (en-tête) ; tâche H2 renommée Hb ; plafond × 100 et borne de l'écart test seul ; « borné à 0,22 point » ; quintiles sur N(t) avec bornes fusionnées (sections 2, 4 et 6) |

## Écart avec la proposition du relecteur (point 5)

Le relecteur proposait une séquence fixe L5u, A4u, L5b, L2b, arrêtée au premier échec.

On a retenu Holm sur les 4 tâches. L'effet minimal détectable calculé à partir de G0 montre qu'A4u est la tâche la moins puissante (1,20 point contre un écart test seul de 0,84). La placer en deuxième position bloquerait L5b et L2b presque à coup sûr.

Holm contrôle le risque d'erreur global sans cet effet de blocage. Avec R = 99, le plus petit p_rang possible (0,01) reste sous le seuil de Holm le plus strict (0,0125).

## Améliorations facultatives retenues

- H3 en trois groupes.
- Bootstrap par utilisateur pour LABR.
- Fuite d'utilisateur signalée comme non traitée.
- Réajustement du vectoriseur et avertissements de convergence consignés.
- E / C et effet de taille d'entraînement rapportés.

## Second passage (même relecteur)

Verdict : corrections mineures. La déviation du point 5 (Holm avec p = max(p_boot, p_rang), R = 99) est jugée valide. Suites données avant le gel :
- Hb : « écart test seul borné à 0,22 point », et non « effet » (section 2) ;
- part du test dans la plus grande grappe rapportée (section 3) ;
- classe « 4 et plus » : groupe de taille la plus proche, effectif total ajusté par singletons à ±1 %. Le noyau A rapporte le remplissage par case, le manque total, le recouvrement entre tirages et la composition des groupes mixtes. Écart daté si le manque dépasse 10 % (section 4) ;
- les ex aequo comptent contre DÉD, avec les seuils de rang de Holm écrits ; la décision suit p et l'intervalle reste descriptif ; la table de MDE est dite optimiste ; le bootstrap par utilisateur porte sur l'union « doublons ∪ même utilisateur » (section 7) ;
- issue « L5b ou L2b sans L5u » ajoutée ; A4u non testable maintenue dans Holm avec p = 1 ; équivalence de H2 à ±0,5 point, décisive sur L5u seulement (section 8) ;
- le noyau A produit les retraits et les tirages pour les deux versions ; la précision est par item (section 10).
