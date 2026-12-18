# -*- coding: utf-8 -*-
"""Synthetic checks of the G0 kernel functions (no dataset download)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kaggle", "k_g0"))
import run  # noqa: E402


def test_normalize():
    n = run.normalize
    assert n("أحمد إلى آخر") == n("احمد الي اخر")
    assert n("مدرسة") == "مدرسه"
    assert n("مُمْتَاز") == "ممتاز"
    assert n("ممـــتاز") == "ممتاز"
    assert n("حلوووووو") == "حلوو"
    assert n("RT @user: رائع جدا http://t.co/x") == "رايع جدا"
    assert n("#الحرية_والعدالة") == "الحريه والعداله"
    assert n("٣ نجوم") == "3 نجوم"
    assert n("GOOD!!! ok") == "good ok"
    assert n("") == ""


def test_shingles_and_minhash():
    h = run.shingle_hashes("abcdefg")
    assert h.size == 3 and np.all(np.diff(h) > 0)
    assert run.shingle_hashes("abc").size == 0
    sig = run.minhash(h)
    assert sig.shape == (run.NUM_PERM,)
    assert np.array_equal(sig, run.minhash(run.shingle_hashes("abcdefg")))


def test_near_index_finds_near_and_rejects_far():
    base = "كان الفندق نظيفا جدا والموظفون متعاونون والموقع ممتاز قرب البحر وسأعود اليه مرة اخرى بالتاكيد"
    near = base.replace("بالتاكيد", "حتما")
    far = "الغرفة صغيرة والخدمة بطيئة ولم يعجبني الافطار ابدا ولن انصح احدا بهذا المكان السيء"
    tr = [run.normalize(base), run.normalize(far)]
    idx = run.NearIndex(sorted(tr))
    q = run.normalize(near)
    j = run.jaccard(run.shingle_hashes(q), run.shingle_hashes(tr[0]))
    hits = [idx.uniques[k] for k in idx.query(q)]
    if j >= run.JACCARD:
        assert tr[0] in hits
    assert tr[1] not in hits


def test_leak_flags_and_contradiction():
    train = ["ممتاز", "سيء جدا", "كان الفندق نظيفا جدا والموظفون متعاونون والموقع ممتاز قرب البحر"]
    ytr = [1, 0, 1]
    test = ["مُمتاز!!", "رائع", "كان الفندق نظيفا جدا والموظفون متعاونون والموقع ممتاز قرب البحر.", "ممتاز"]
    yte = [1, 1, 0, 0]
    rows, _, _ = run.leak_flags(train, ytr, test, yte)
    assert rows[0]["exact"] and rows[0]["leaked"] and not rows[0]["contra_any"]
    assert not rows[1]["leaked"]
    assert rows[2]["leaked"] and rows[2]["contra_all"]
    assert rows[3]["raw_exact"] and rows[3]["contra_all"]


def test_ceiling_and_wilson():
    assert abs(run.ceiling(0.25, 0.96) - 1.0) < 1e-12
    lo, hi = run.wilson(10, 100)
    assert 0.05 < lo < 0.10 < hi < 0.18
    assert run.wilson(0, 0) == [None, None]


def test_svm_eval_shapes():
    tr = ["جيد جدا", "رائع", "ممتاز", "سيء", "رديء جدا", "سيء للغاية"] * 5
    ytr = [1, 1, 1, 0, 0, 0] * 5
    te = ["جيد", "سيء جدا"]
    m, pred = run.svm_eval(tr, ytr, te, [1, 0], [True, False])
    assert set(m) >= {"a_all", "a_leak", "a_clean", "macro_f1_all"}
    assert len(pred) == 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
