# Train-test duplicates in the official splits of LABR and ASTD

Companion repository of the article *Train-Test Duplicates in the Official Splits of Arabic Sentiment Benchmarks: Prevalence, Label Conflicts and a Matched-Control Estimate of Score Inflation* by Abdelbassette Chenna (Université de Batna 2, Algeria).

The official training and test splits of two Arabic sentiment benchmarks, LABR (book reviews) and ASTD (tweets), share texts. This repository releases:

- **cleaned split indices** for the four LABR splits and the two ASTD splits, and for a random HARD split used as a reference;
- the code that found the duplicates and measured their effect (Kaggle kernels, analysis, tests);
- the kernel outputs and the analysis that give every number of the article;
- the protocol, frozen before any model was trained, its dated amendments, and the blind check of the duplicate detector.

**No benchmark text is included.** Every file refers to items by their index in the original releases. The reading sheets of the blind check can be rebuilt from the original files (see below).

## Cleaned splits

A test item is *leaked* when its normalized text equals that of a training item (exact duplicate) or when the Jaccard similarity of their sets of character 5-grams is at least 0.80 (near duplicate). The cleaned training set (DEDUP in the article) is the official training set without the training items that are duplicates of at least one test item.

For each split, `splits/<benchmark>/` holds:

| File | Content |
|---|---|
| `<split>-train-dedup.txt` | official training indices without the duplicates of test items (main definition) |
| `<split>-train-dedup-exact.txt` | same, exact duplicates only |
| `<split>-test-leaked.txt` | test indices with a duplicate in training (main definition) |
| `<split>-test-leaked-exact.txt` | same, exact duplicates only |
| `<split>-test-clean.txt` | the other test indices |

The test sets are unchanged. We recommend training on the cleaned training indices and reporting accuracy on the full test set and on its clean part. One index per line, in the order of the official file. HARD has no official split: `splits/HARD/` also holds the training and test indices of the random split used here.

| Benchmark | Split | Train | Removed | Train (DEDUP) | Test | Leaked | Leaked (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| LABR | 5class-unbalanced | 50,606 | 1,688 | 48,918 | 12,651 | 1,146 | 9.1 |
| LABR | 2class-unbalanced | 40,845 | 1,438 | 39,407 | 10,211 | 951 | 9.3 |
| LABR | 5class-balanced | 11,760 | 124 | 11,636 | 2,935 | 100 | 3.4 |
| LABR | 2class-balanced | 13,160 | 248 | 12,912 | 3,288 | 180 | 5.5 |
| ASTD | 4class-unbalanced | 6,008 | 166 | 5,842 | 1,999 | 105 | 5.3 |
| ASTD | 4class-balanced | 1,924 | 18 | 1,906 | 636 | 12 | 1.9 |
| HARD | random-80-10-10-seed42 | 84,558 | 1,245 | 83,313 | 10,570 | 329 | 3.1 |

The ASTD validation parts were not cleaned and were never used. `splits/summary.csv` gives the same counts.

### Index conventions

The indices follow the official split files, which this study used unchanged:

- **LABR** ([mohamedadaly/LABR](https://github.com/mohamedadaly/LABR)): position of the review in `data/reviews.tsv`, counted from 0, after skipping empty lines and lines that start with `#`.
- **ASTD** ([mahmoudnabil/ASTD](https://github.com/mahmoudnabil/ASTD)): position of the tweet in `data/Tweets.txt`, counted from 0.
- **HARD** ([elnagara/HARD-Arabic-Dataset](https://github.com/elnagara/HARD-Arabic-Dataset)): row of the table in `data/balanced-reviews.zip`, counted from 0. The random split removes the reviews rated 3, labels ratings 1 and 2 negative and 4 and 5 positive, and draws a stratified 80/10/10 split with scikit-learn `train_test_split` and seed 42.

The loaders `load_labr`, `load_astd` and `load_hard` in `kaggle/k_a/run.py` implement these conventions. The commits and SHA-256 of the files that were read are in `results/ka/ka_manifest.json`.

```python
def read_indices(path):
    with open(path, encoding="utf-8") as fh:
        return [int(line) for line in fh if line.strip()]

train = read_indices("splits/LABR/5class-unbalanced-train-dedup.txt")
test = read_indices("5class-unbalanced-test.txt")  # official file, data/ folder of the LABR repository
leaked = set(read_indices("splits/LABR/5class-unbalanced-test-leaked.txt"))
```

## Repository layout

| Path | Content |
|---|---|
| `splits/` | cleaned split indices and their counts |
| `kaggle/` | the kernels as run on Kaggle (`k_*/run.py`), the sources they are generated from (`*_body.py`, `make_kernel_*.py`) |
| `results/g0/` | feasibility check: prevalence and a single linear model per split |
| `results/ka/` | kernel A: duplicate clusters, removal sets, matched random removals, reading-sheet key |
| `results/kb/` | kernel B: test predictions of every training condition (linear SVM and logistic regression) |
| `results/kbg/` | transformer arm: test predictions of CAMeLBERT on L5u and A4u (three DEDUP seeds, three matched random removals), log and manifest |
| `results/analyse/` | the frozen analysis of kernel B and of the transformer arm (`analyse_principale.json`, `rapport_principal.md`) |
| `lecture/` | blind check of the near-duplicate detector: answers of both readers, agreement, report |
| `analyze_g0.py`, `analyze_main.py` | analysis scripts, committed before the runs they analyse |
| `lecture_ia.py`, `make_reading_xlsx.py`, `rebuild_reading_texts.py` | reading-sheet tools |
| `tests/` | offline tests on synthetic corpora in the real formats |
| `protocole_G0.md`, `protocole_principal.md`, `ecarts.md` | frozen protocols and dated amendments |
| `revue_protocole_2026-12-17.md`, `resultats_G0.md`, `resultats_principaux.md` | protocol review and result summaries |
| `PROVENANCE.md`, `SHA256SUMS.txt` | dates and hashes of the frozen files, hashes of every file |

## Reproducing the study

1. **Kernels.** `kaggle/k_g0`, `kaggle/k_a` and `kaggle/k_b1` to `k_b3` ran on Kaggle CPU sessions (Python 3.13, numpy 2.1.3, scikit-learn 1.6.1). Each kernel downloads the benchmarks from their original repositories and writes its outputs to the working directory; their logs and manifests are in `results/`. `kaggle/k_bg` ran on a Kaggle T4 GPU session (torch 2.11.0, transformers 5.20.2) in about two hours. Push one with `kaggle kernels push -p kaggle/k_a` after setting your own user name in its `kernel-metadata.json`.
2. **Analysis.** `python analyze_main.py principal` recomputes `results/analyse/` from the released kernel outputs.
3. **Blind check.** `python -I rebuild_reading_texts.py` downloads LABR and ASTD at the recorded commits and rebuilds the two reading sheets, checked against the hashes of the sheets that were read. The answers of the two readers are in `lecture/lecteurs/`, their summary in `lecture/lecture_resultats.json` and `lecture/accord_lecteurs.json`.
4. **Tests.** `python -I tests/test_kernel_a.py`, `tests/test_kernel_b_units.py`, `tests/test_kernel_b_e2e.py` and `tests/test_rebuild_reading.py` run offline on synthetic corpora.

The transformer arm (CAMeLBERT, `kaggle/k_bg`) ran on 2026-12-19, after the results of kernel B were known, with the settings frozen in the protocol unchanged; the only amendment that concerns it (amendment 4) fixed the GPU type before it ran. Its outputs are in `results/kbg/`.

## Frozen records

The protocols, amendments and result summaries were written in French during the study. They are released unchanged, as they were frozen; `PROVENANCE.md` gives their dates and hashes. Terms used in them:

| French | Article |
|---|---|
| porte G0 | feasibility check |
| noyau A, noyau B | kernel A, kernel B |
| bras transformeur (k_bg) | transformer arm |
| écart | dated amendment to the protocol |
| COMPLET, DÉDUP, ALÉ | FULL, DEDUP, RAND conditions |
| lecteur, leurre | reader, decoy pair |
| quasi-doublon | near duplicate |

## Licenses

- Code (`*.py`): MIT License (`LICENSE`).
- Indices, results and documents: Creative Commons Attribution 4.0 International (CC BY 4.0).
- The benchmarks keep their own terms: LABR and ASTD are distributed under GPL-2.0; HARD is distributed by its authors without an explicit license, with a request to cite their paper. This repository contains no text from them.

## Versions

- 1.1.0 (2026-12-19): outputs and analysis of the transformer arm.
- 1.0.0 (2026-12-18): first release.

## Citation

Please cite the article and the archived version of this repository (Zenodo DOI on the repository page). `CITATION.cff` gives the metadata.
