# -*- coding: utf-8 -*-
"""End-to-end offline check: kernel A -> kernel B (three groups) -> simulated reading -> analyze_main.py.

Synthetic corpora in the real formats (tests/synth_sources.py), no network. Kernel B runs serially
(N_JOBS = 1), since Windows has no fork. Usage: python -I tests/test_kernel_b_e2e.py [workdir]
"""
import argparse
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import synth_sources as S  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main(work):
    t0 = time.time()
    ka_dir, kb_dir = os.path.join(work, "ka"), os.path.join(work, "kb")
    for d in (ka_dir, kb_dir):
        os.makedirs(d, exist_ok=True)
    ka = load("run_a_e2e", os.path.join(ROOT, "kaggle", "k_a", "run.py"))
    src = S.sources(ka)

    def fake_fetch(url, tries=4):
        return src[url]

    ka.fetch, ka.repo_head, ka.OUT = fake_fetch, (lambda repo: "synthetic"), ka_dir
    ka.main()
    print("kernel A done", round(time.time() - t0, 1), "s")

    for g in ("b1", "b2", "b3"):
        kb = load("run_%s_e2e" % g, os.path.join(ROOT, "kaggle", "k_%s" % g, "run.py"))
        kb.fetch, kb.OUT, kb.KA_DIR, kb.N_JOBS = fake_fetch, kb_dir, ka_dir, 1
        kb.main_b()
        print("kernel B", g, "done", round(time.time() - t0, 1), "s")

    for code in ("L5u", "L2u", "L5b", "L2b", "A4u", "A4b", "Hb"):
        with open(os.path.join(kb_dir, "kb_task_%s.json" % code), encoding="utf-8") as fh:
            rep = json.load(fh)
        assert rep["checks"]["kernel_a_recomputed"] is True
        for kind in ("svm", "lr"):
            for c in rep["checks"]["fast_path_" + kind]:
                assert c["same_matrices"], (code, kind, c)
                assert c["prediction_agreement"] >= 0.99, (code, kind, c)
        assert not rep["not_run"]
        assert rep["fits"]["svm_q80"]["done"] == 100 and rep["fits"]["svm_closed"]["done"] == 40
        assert rep["fits"]["lr_e"]["done"] == 40 and rep["fits"]["lr_complet"]["done"] == 1
        d = rep["descriptives"]
        assert "removal_q80" in d and "leaked_categories" in d
        if code.startswith("A") or code == "Hb":
            assert "test_to_validation" in d

    # simulated reading: answers derived from the key (only possible in a test)
    import make_reading_xlsx
    from openpyxl import load_workbook
    sheet = os.path.join(work, "feuille.xlsx")
    make_reading_xlsx.main(ka_dir, sheet)
    with open(os.path.join(ka_dir, "sheet_key.json"), encoding="utf-8") as fh:
        key = {k["id"]: k for k in json.load(fh)}
    wb = load_workbook(sheet)
    for ws in wb.worksheets[1:]:
        for row in ws.iter_rows(min_row=2):
            k = key[row[0].value]
            row[3].value = {"near": "oui", "exact": "oui", "decoy": "non"}[k["type"]]
            if k["type"] == "near" and k["id"].startswith("A4u") and k["J"] < 0.85:
                row[3].value = "douteux"
    wb.save(sheet)

    import analyze_main as AM
    lec = os.path.join(work, "lecture_resultats.json")
    out = os.path.join(work, "analyse")
    sys.argv = ["analyze_main.py", "lecture", "--sheet", sheet, "--key", os.path.join(ka_dir, "sheet_key.json"),
                "--out", lec]
    AM.main()
    sys.argv = ["analyze_main.py", "principal", "--ka", ka_dir, "--kb", kb_dir, "--kbg", os.path.join(work, "none"),
                "--g0", os.path.join(work, "none.json"), "--lecture", lec, "--out", out]
    AM.main()
    with open(os.path.join(out, "analyse_principale.json"), encoding="utf-8") as fh:
        res = json.load(fh)
    assert not res["missing_tasks"]
    assert set(res["H1"]) == {"L5u", "L5b", "L2b", "A4u"}
    for code, h in res["H1"].items():
        assert 0 < h["p"] <= 1
    for code, tr in res["tasks"].items():
        assert tr["models"]["svm_q80"]["R_used"] == 99 and tr["models"]["lr_q80"]["R_used"] == 39
        assert "q80" in tr["models"]["svm_complet"]
    with open(os.path.join(out, "rapport_principal.md"), encoding="utf-8") as fh:
        rep_md = fh.read()
    assert chr(0x2014) not in rep_md
    print("outcome:", res["outcome"])
    print("all end-to-end checks passed", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("work", nargs="?")
    a = ap.parse_args()
    w = a.work or tempfile.mkdtemp(prefix="kb_e2e_")
    try:
        main(w)
    finally:
        if not a.work:
            shutil.rmtree(w, ignore_errors=True)
