# Provenance

This release was built from commit b8b80a0 of the development repository, which is not public because it also holds the reading sheets with the benchmark texts. The tags below mark the order of the study; dates are UTC+1.

| Tag | Date | Commit | Commit message |
|---|---|---|---|
| protocole-g0-v1 | 2026-12-17 21:12:23 +0100 | 0dfb67c | G0 protocol v1, kernel, analysis script and synthetic tests (frozen before any run) |
| g0-passe | 2026-12-17 21:22:41 +0100 | a09eb29 | G0 results: gate PASS under frozen rules (LABR C=4.90, ASTD C=1.69, HARD C=0.22) |
| protocole-principal-v1 | 2026-12-17 21:43:47 +0100 | b906494 | Main protocol v1 after two methodological review passes (frozen before kernel A) |
| noyau-a-v1 | 2026-12-17 21:51:05 +0100 | bf1f03f | Kernel A (no model): leakage graph, clusters, matched draws, incoherence rates, blind reading sheet; synthetic tests pass |
| ecart-1 | 2026-12-17 21:57:49 +0100 | a58b157 | Kernel A outputs, deviation 1 (matching shortfall >10%, frozen draws kept, conservative direction), blind reading workbook |
| noyau-b-v1 | 2026-12-17 23:53:41 +0100 | a1d65ed | Kernel B (CPU groups b1-b3, transformer arm template) and analyze_main.py, frozen before the reading and before any launch; deviation 2 (operational details); unit, end-to-end and transformer smoke tests pass |
| ecart-3 | 2026-12-18 10:15:26 +0100 | 669f3bd | Deviation 3: blind reading by two independent AI readers at the author's request, decision rule fixed before any answer (reader A decides, reader B for agreement); lecture_ia.py (export without the key, merge, agreement) |
| lecture-v1 | 2026-12-18 10:20:30 +0100 | 560c553 | Blind reading by two AI readers (deviation 3): reader A fills the sheet, 0.80 rule keeps q80 for LABR and ASTD (near precision 89/89 and 83/83), agreement kappa 0.953 and 0.829; reader files, raw answers, agreement, post hoc truncation count, reading report |
| resultats-principaux | 2026-12-18 12:21:34 +0100 | 3c61ba6 | Main experiment: kernel B outputs (b1-b3, all blocks complete), frozen analysis; H1 supported on L5u, L5b, L2b (E 2.73, 1.10, 1.23 points), not on A4u (E -0.12, upper bound 0.34); H2 supported on L5u; results summary |
| ecart-4 | 2026-12-18 12:30:23 +0100 | 21fd444 | Deviation 4: transformer arm on a T4 GPU; kernel k_bg generated from the reading (q80 for LABR and ASTD), offline smoke test passed |
| noyau-bg-v1 | 2026-12-18 12:30:23 +0100 | 21fd444 | Deviation 4: transformer arm on a T4 GPU; kernel k_bg generated from the reading (q80 for LABR and ASTD), offline smoke test passed |
| manuscrit-16p | 2026-12-18 17:39:59 +0100 | 35028f8 | Data availability: public repository achenna-source/arabic-sentiment-split-duplicates and Zenodo DOI 10.5281/zenodo.25391684 (all versions; v1.0 is 10.5281/zenodo.25391685) |
| resultats-transformeur | 2026-12-19 15:53:54 +0100 | 439bdea | Bras transformeur (CAMeLBERT) : résultats et manuscrit complet |

## Frozen files

SHA-256 of each file as committed at its tag, and whether the released copy is identical. `ecarts.md` grew by dated amendments; the released copy is the last one. A local file path, which pointed to the author's computer, is replaced by "[chemin local retiré]" in the released copies of the Markdown files; such a copy is marked "identical except a local path removed".

| Tag | File | SHA-256 at the tag | Released copy |
|---|---|---|---|
| protocole-g0-v1 | `protocole_G0.md` | `d7ae515dc6125cb0b8d7d65f1cc17a6caa148d410f69d7c404177965686b4df3` | identical except a local path removed |
| protocole-g0-v1 | `analyze_g0.py` | `7be3c272a70ebbb0431503de83c0facfd5cc017641c285fa012e6183422d04aa` | identical |
| protocole-g0-v1 | `kaggle/k_g0/run.py` | `75dac7ec27ead789df86ba84d73115eb74d554868369a08c150c8a337e449739` | identical |
| protocole-principal-v1 | `protocole_principal.md` | `5329cdcc9b40a05aa3ea232daf26b585fadcef637353a3474da581f872965609` | identical |
| noyau-a-v1 | `kaggle/k_a/run.py` | `80175cb31a612a89557f55cf47519e10810bed9e5eddffbc3837b9978d494370` | identical |
| ecart-1 | `ecarts.md` | `70b4a679a5ca115a88e85c8f264b0e84eb29e772060015256fdbcf174b5a4c3b` | later version |
| noyau-b-v1 | `ecarts.md` | `8661f7c045592ac27f0cde4e8acc19ebdb89ce2ba2c8fe2fe98f273360808770` | later version |
| noyau-b-v1 | `analyze_main.py` | `3dd57633db1e7a2d3c7fc4717a7bc0ec0fbbc632a2884e821091e6a8c37e715b` | identical |
| noyau-b-v1 | `kaggle/k_b1/run.py` | `46f0daf6f2ad74378542690ade43501f33a4cc76b5474cc94838653d76098e98` | identical |
| noyau-b-v1 | `kaggle/k_b2/run.py` | `98dd709eba58227de9c899bb2cecce75015ed2c528d771a58ce0148acb626cd5` | identical |
| noyau-b-v1 | `kaggle/k_b3/run.py` | `5254390392cb01dfe696547e436746638ea15649a9d66a8d866df12b7b60a9f2` | identical |
| ecart-3 | `ecarts.md` | `26f79ca9e4c891a8160bd5e81d72753198aed07c9bb59bffa90ea535e64aa3f9` | later version |
| ecart-3 | `lecture_ia.py` | `e3d2e9e3d1c1aa328d75fed72d6bf451b89b86df2838834d99675df904302854` | later version |
| ecart-4 | `ecarts.md` | `09555a001e18f5f9df9c4eba8c469ad3c7fb06f91d640ef0027c83f207476651` | identical |
| noyau-bg-v1 | `kaggle/k_bg/run.py` | `9bb23159efaf25293bc786a6fdaa5bcbd747032ce67d6daf19f6f393c92bb6b3` | identical |
