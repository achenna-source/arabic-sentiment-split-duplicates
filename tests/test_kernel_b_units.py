# -*- coding: utf-8 -*-
"""Unit checks of kernel B (fast TF-IDF refit) and of analyze_main.py (planted effect, Holm)."""
import importlib.util
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import synth_sources as S  # noqa: E402
import analyze_main as AM  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


KB = load("run_b1_units", os.path.join(ROOT, "kaggle", "k_b1", "run.py"))


def test_fast_tfidf_equals_sklearn():
    rng = random.Random(3)
    texts = [KB.normalize(S.text(rng, rng.choice([-1, 0, 1]), rng.randint(2, 25))) for _ in range(400)]
    texts += texts[:30] + [""] * 3
    te = np.arange(350, len(texts))
    for kind in ("svm", "lr"):
        x = KB.full_counts(texts, kind)
        for mf in (None, 40, 300, 5000):
            for seed in range(3):
                rows = np.array(sorted(random.Random(seed).sample(range(350), 250)), dtype=np.int64)
                a1, b1 = KB.tfidf_fast(x, rows, te, mf)
                f = KB.FEATS[kind]
                from sklearn.feature_extraction.text import TfidfVectorizer
                vec = TfidfVectorizer(analyzer=f["analyzer"], ngram_range=f["ngram_range"], min_df=2,
                                      sublinear_tf=True, max_features=mf, dtype=np.float32)
                a2 = vec.fit_transform([texts[i] for i in rows])
                b2 = vec.transform([texts[i] for i in te])
                assert KB.same_matrix(a1, a2), (kind, mf, seed)
                assert KB.same_matrix(b1, b2), (kind, mf, seed)


def planted(n=3000, R=99, f=0.1, seed=0):
    rng = np.random.RandomState(seed)
    y = rng.randint(0, 3, n).astype(np.int16)
    leak = np.zeros(n, dtype=bool)
    leak[: int(f * n)] = True
    preds = np.empty((R + 1, n), dtype=np.int16)
    for r in range(R + 1):
        p_ok = np.where(leak, 0.5 if r == 0 else 0.9, 0.7)
        ok = rng.rand(n) < p_ok
        preds[r] = np.where(ok, y, (y + 1) % 3)
    return y, preds, leak


def test_planted_effect():
    y, preds, leak = planted()
    clusters = np.arange(len(y))
    out = AM.analyse_block(y, preds, {"leak": leak, "clean": ~leak, "clean_strict": ~leak,
                                      "concordant": leak, "mixed": np.zeros_like(leak), "discordant": np.zeros_like(leak)},
                           clusters)
    assert 2.5 < out["E"] < 5.5, out["E"]
    assert out["p_rank"] == 0.01 and out["p_boot"] < 0.01 and out["E_ci95"][0] > 0
    assert 30 < out["leak"]["E"] < 50 and out["clean"]["ci95"][0] < 0 < out["clean"]["ci95"][1]
    f = leak.mean()
    assert abs(out["E"] - (f * out["leak"]["E"] + (1 - f) * out["clean"]["E"])) < 1e-6
    assert out["leak_minus_clean"]["p_boot"] < 0.01


def test_null_effect():
    y, preds, leak = planted(seed=1)
    preds[0] = preds[1]
    clusters = np.arange(len(y)) // 2
    out = AM.analyse_block(y, preds, {"leak": leak, "clean": ~leak}, clusters, with_f1=False)
    assert out["p_rank"] >= 0.02 and out["p"] >= out["p_rank"]


def test_holm():
    h = AM.holm({"A": 0.01, "B": 0.04, "C": 0.03, "D": 0.2})
    assert h["A"]["rejected"] and not h["C"]["rejected"] and not h["B"]["rejected"] and not h["D"]["rejected"]
    assert abs(h["C"]["threshold"] - 0.05 / 3) < 1e-12
    h = AM.holm({"A": 0.01, "B": 0.01, "C": 0.02, "D": 0.05})
    assert all(v["rejected"] for v in h.values())


def test_bootstrap_reproducible():
    y, preds, leak = planted(n=800, R=9)
    AM._BOOT.clear()
    a = AM.analyse_block(y, preds, {}, np.arange(800) // 3, with_f1=True)
    AM._BOOT.clear()
    b = AM.analyse_block(y, preds, {}, np.arange(800) // 3, with_f1=True)
    assert a["E_ci95"] == b["E_ci95"] and a["E_f1_ci95"] == b["E_f1_ci95"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
