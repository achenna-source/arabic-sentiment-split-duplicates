# Analyse principale (produite par analyze_main.py)

Variante principale par banc après la lecture : LABR q80, ASTD q80, HARD q80.

## H1, LinearSVC, variante principale

| Tâche | f | E (points) | IC 95 % | p_boot | p_rang | p | Holm (étape, seuil) | Soutenue | Notable |
|---|---|---|---|---|---|---|---|---|---|
| L5u | 0,0906 | 2,73 | [2,31 ; 3,16] | 0,0005 | 0,0100 | 0,0100 | 3, 0,0250 | oui | oui |
| L5b | 0,0341 | 1,10 | [0,53 ; 1,70] | 0,0005 | 0,0100 | 0,0100 | 2, 0,0167 | oui | oui |
| L2b | 0,0547 | 1,23 | [0,78 ; 1,70] | 0,0005 | 0,0100 | 0,0100 | 1, 0,0125 | oui | oui |
| A4u | 0,0525 | -0,12 | [-0,56 ; 0,34] | 0,7181 | 0,7500 | 0,7500 | 4, 0,0500 | non | non |

Issue : L5u seule : gonflement établi pour LABR ; ASTD non concluant (borne haute U de A4u)

## Toutes les tâches et variantes

| Tâche | Modèle | R | E | IC 95 % | E_leak | E_clean | E_clean strict | E (F1 macro) | p |
|---|---|---|---|---|---|---|---|---|---|
| L5u | svm_q80 | 99 | 2,73 | [2,31 ; 3,16] | 30,19 | -0,00 | 0,03 | 3,48 | 0,0100 |
| L5u | svm_e | 99 | 2,51 | [2,10 ; 2,91] | 30,48 | -0,04 | 0,02 | 3,20 | 0,0100 |
| L5u | svm_closed | 39 | 2,74 | [2,32 ; 3,17] | 30,14 | 0,01 | 0,04 | 3,54 | 0,0250 |
| L5u | svm_q60 | 39 | 2,92 | [2,46 ; 3,39] | 29,08 | -0,03 | -0,02 | 3,46 | 0,0250 |
| L5u | lr_q80 | 39 | 2,34 | [1,97 ; 2,71] | 26,03 | -0,02 | -0,02 | 2,41 | 0,0250 |
| L5u | lr_e | 39 | 2,23 | [1,86 ; 2,60] | 26,63 | 0,00 | 0,03 | 2,32 | 0,0250 |
| L5b | svm_q80 | 99 | 1,10 | [0,53 ; 1,70] | 23,77 | 0,30 | 0,32 | 1,06 | 0,0100 |
| L5b | svm_e | 99 | 1,33 | [0,73 ; 1,92] | 26,19 | 0,51 | 0,53 | 1,30 | 0,0100 |
| L5b | svm_closed | 39 | 1,10 | [0,53 ; 1,69] | 23,90 | 0,30 | 0,32 | 1,06 | 0,0250 |
| L5b | svm_q60 | 39 | 1,06 | [0,43 ; 1,72] | 20,56 | 0,25 | 0,27 | 1,03 | 0,0250 |
| L5b | lr_q80 | 39 | 0,21 | [-0,36 ; 0,76] | 20,15 | -0,49 | -0,53 | 0,22 | 0,2500 |
| L5b | lr_e | 39 | 0,30 | [-0,25 ; 0,87] | 20,21 | -0,36 | -0,40 | 0,31 | 0,1534 |
| L2b | svm_q80 | 99 | 1,23 | [0,78 ; 1,70] | 12,72 | 0,57 | 0,57 | 1,23 | 0,0100 |
| L2b | svm_e | 99 | 1,18 | [0,74 ; 1,63] | 12,94 | 0,51 | 0,52 | 1,18 | 0,0100 |
| L2b | svm_closed | 39 | 1,22 | [0,78 ; 1,71] | 12,75 | 0,55 | 0,56 | 1,23 | 0,0250 |
| L2b | svm_q60 | 39 | 1,17 | [0,72 ; 1,66] | 12,85 | 0,44 | 0,44 | 1,18 | 0,0250 |
| L2b | lr_q80 | 39 | 0,63 | [0,28 ; 1,01] | 11,60 | -0,00 | -0,00 | 0,64 | 0,0250 |
| L2b | lr_e | 39 | 0,57 | [0,22 ; 0,94] | 11,62 | -0,06 | -0,06 | 0,58 | 0,0250 |
| A4u | svm_q80 | 99 | -0,12 | [-0,56 ; 0,34] | 3,80 | -0,34 | -0,34 | 0,17 | 0,7500 |
| A4u | svm_e | 99 | -0,01 | [-0,26 ; 0,26] | 9,00 | -0,11 | -0,12 | 0,22 | 0,6100 |
| A4u | svm_closed | 39 | -0,09 | [-0,55 ; 0,39] | 3,81 | -0,31 | -0,31 | 0,19 | 0,7500 |
| A4u | svm_q60 | 39 | 0,16 | [-0,45 ; 0,79] | 4,45 | -0,16 | -0,21 | 1,18 | 0,3108 |
| A4u | lr_q80 | 39 | 0,05 | [-0,16 ; 0,25] | -0,95 | 0,11 | 0,11 | 0,47 | 0,4750 |
| A4u | lr_e | 39 | 0,05 | [-0,07 ; 0,18] | -0,00 | 0,05 | 0,05 | 0,05 | 0,4000 |
| L2u | svm_q80 | 99 | 0,50 | [0,29 ; 0,71] | 5,63 | -0,03 | -0,02 | 1,22 | 0,0100 |
| L2u | svm_e | 99 | 0,49 | [0,28 ; 0,70] | 5,89 | -0,02 | -0,03 | 1,20 | 0,0100 |
| L2u | svm_closed | 39 | 0,49 | [0,28 ; 0,69] | 5,65 | -0,04 | -0,03 | 1,20 | 0,0250 |
| L2u | svm_q60 | 39 | 0,55 | [0,35 ; 0,77] | 5,16 | 0,01 | 0,01 | 1,37 | 0,0250 |
| L2u | lr_q80 | 39 | 0,18 | [0,07 ; 0,29] | 1,24 | 0,07 | 0,07 | 0,55 | 0,0250 |
| L2u | lr_e | 39 | 0,18 | [0,07 ; 0,29] | 1,25 | 0,08 | 0,08 | 0,57 | 0,0250 |
| A4b | svm_q80 | 99 | 0,03 | [-1,00 ; 1,06] | 8,33 | -0,13 | -0,13 | 0,04 | 0,5500 |
| A4b | svm_e | 99 | 0,06 | [-0,48 ; 0,68] | 33,33 | -0,09 | -0,10 | 0,06 | 0,5300 |
| A4b | svm_closed | 39 | 0,00 | [-0,98 ; 1,05] | 8,33 | -0,16 | -0,16 | 0,01 | 0,6250 |
| A4b | svm_q60 | 39 | 0,68 | [-0,49 ; 1,90] | 22,22 | 0,05 | -0,11 | 0,64 | 0,1249 |
| A4b | lr_q80 | 39 | 0,07 | [-0,92 ; 1,07] | 8,33 | -0,09 | -0,09 | 0,05 | 0,5500 |
| A4b | lr_e | 39 | 0,25 | [-0,43 ; 1,01] | 33,33 | 0,10 | 0,26 | 0,25 | 0,2750 |
| Hb | svm_q80 | 99 | -0,03 | [-0,10 ; 0,03] | 0,05 | -0,04 | -0,04 | -0,03 | 0,8401 |
| Hb | svm_e | 99 | 0,01 | [-0,05 ; 0,07] | 0,00 | 0,01 | 0,02 | 0,01 | 0,4500 |
| Hb | svm_closed | 39 | -0,03 | [-0,09 ; 0,04] | 0,02 | -0,03 | -0,03 | -0,03 | 0,8166 |
| Hb | svm_q60 | 39 | -0,02 | [-0,11 ; 0,06] | 0,26 | -0,04 | -0,04 | -0,02 | 0,6932 |
| Hb | lr_q80 | 39 | 0,04 | [-0,01 ; 0,10] | 0,61 | 0,02 | 0,02 | 0,04 | 0,1250 |
| Hb | lr_e | 39 | 0,01 | [-0,03 ; 0,05] | -0,00 | 0,01 | 0,01 | 0,01 | 0,3500 |

## Descriptifs sous COMPLET (LinearSVC, q80)

| Tâche | a_all | a_clean | écart test seul | plafond C | effet de taille | E / C |
|---|---|---|---|---|---|---|
| L5u | 0,4888 | 0,4595 | 2,94 | 4,90 | 0,20 | 0,56 |
| L5b | 0,4075 | 0,3947 | 1,28 | 2,06 | -0,21 | 0,53 |
| L2b | 0,8248 | 0,8153 | 0,95 | 1,01 | -0,11 | 1,22 |
| A4u | 0,6863 | 0,6779 | 0,84 | 1,69 | 0,27 | -0,07 |
| L2u | 0,9031 | 0,8965 | 0,66 | 0,96 | -0,03 | 0,52 |
| A4b | 0,4796 | 0,4760 | 0,36 | 0,99 | -0,03 | 0,03 |
| Hb | 0,9294 | 0,9277 | 0,17 | 0,22 | 0,01 | -0,15 |

## H2 et H3

- L5u : E_leak - E_clean = 30,19 [26,94 ; 33,44] ; E_clean IC 90 % [-0,26 ; 0,27] ; H2 soutenue (décisive). H3 : concordants 38,57, mixtes 1,36, discordants -12,33 (n = [911, 172, 63]).
- L5b : E_leak - E_clean = 23,47 [14,34 ; 33,07] ; E_clean IC 90 % [-0,11 ; 0,73] ; H2 non soutenue (descriptive). H3 : concordants 37,86, mixtes 0,00, discordants -16,50 (n = [68, 20, 12]).
- L2b : E_leak - E_clean = 12,16 [7,59 ; 17,50] ; E_clean IC 90 % [0,25 ; 0,90] ; H2 non soutenue (descriptive). H3 : concordants 12,86, mixtes 0,00, discordants n.d. (n = [178, 2, 0]).
- A4u : E_leak - E_clean = 4,14 [-0,82 ; 9,70] ; E_clean IC 90 % [-0,65 ; -0,01] ; H2 non soutenue (descriptive). H3 : concordants 7,69, mixtes 0,00, discordants -11,17 (n = [78, 9, 18]).
- L2u : E_leak - E_clean = 5,66 [4,22 ; 7,22] ; E_clean IC 90 % [-0,16 ; 0,11] ; H2 soutenue (descriptive). H3 : concordants 5,95, mixtes -7,07, discordants -25,00 (n = [933, 14, 4]).
- A4b : E_leak - E_clean = 8,46 [-22,26 ; 38,49] ; E_clean IC 90 % [-0,87 ; 0,65] ; H2 non soutenue (descriptive). H3 : concordants 28,57, mixtes 0,00, discordants -25,00 (n = [7, 1, 4]).
- Hb : E_leak - E_clean = 0,09 [-0,01 ; 0,23] ; E_clean IC 90 % [-0,09 ; 0,02] ; H2 soutenue (descriptive). H3 : concordants 0,05, mixtes 0,00, discordants 0,00 (n = [316, 9, 4]).

## Transformeur

- L5u (q80) : E = 0,75 points, étendue des graines DÉD = 0,49, robuste au modèle : oui, même signe que le SVM : oui.
- A4u (q80) : E = 0,08 points, étendue des graines DÉD = 0,75, robuste au modèle : non, même signe que le SVM : non.

## Contrôles

- L5u : structures du noyau A recalculées à l'identique : True ; voie rapide SVM True, LR True ; écart à G0 sur a_clean : n.d. point ; argument de l'écart 1 tenu : True ; non lancés : aucun.
- L5b : structures du noyau A recalculées à l'identique : True ; voie rapide SVM True, LR True ; écart à G0 sur a_clean : n.d. point ; argument de l'écart 1 tenu : True ; non lancés : aucun.
- L2b : structures du noyau A recalculées à l'identique : True ; voie rapide SVM True, LR True ; écart à G0 sur a_clean : n.d. point ; argument de l'écart 1 tenu : True ; non lancés : aucun.
- A4u : structures du noyau A recalculées à l'identique : True ; voie rapide SVM True, LR True ; écart à G0 sur a_clean : n.d. point ; argument de l'écart 1 tenu : False ; non lancés : aucun.
- L2u : structures du noyau A recalculées à l'identique : True ; voie rapide SVM True, LR True ; écart à G0 sur a_clean : n.d. point ; argument de l'écart 1 tenu : True ; non lancés : aucun.
- A4b : structures du noyau A recalculées à l'identique : True ; voie rapide SVM True, LR True ; écart à G0 sur a_clean : n.d. point ; argument de l'écart 1 tenu : True ; non lancés : aucun.
- Hb : structures du noyau A recalculées à l'identique : True ; voie rapide SVM True, LR True ; écart à G0 sur a_clean : n.d. point ; argument de l'écart 1 tenu : True ; non lancés : aucun.
