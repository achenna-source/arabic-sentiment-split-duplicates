# -*- coding: utf-8 -*-
"""Synthetic checks of kernel A (no download, no model)."""
import collections
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kaggle", "k_a"))
import run  # noqa: E402

random.seed(1)
WORDS = ("كان الفندق نظيفا جدا والموظفون متعاونون والموقع ممتاز قرب البحر الغرفة صغيرة والخدمة بطيئة "
         "ولم يعجبني الافطار ابدا ولن انصح احدا بهذا المكان الكتاب رائع والقصة مشوقة والنهاية حزينة").split()


def sent(n):
    return " ".join(random.choice(WORDS) for _ in range(n))


def make_corpus():
    base = [sent(random.randint(3, 25)) for _ in range(300)]
    texts = list(base)
    texts += [base[k] for k in range(0, 40)]                      # exact copies
    texts += [base[k] + " حتما" for k in range(40, 70)]           # near copies (one word added)
    texts += ["ممتاز"] * 6 + ["سيء"] * 4                          # short generic duplicates
    return texts


def test_edges_match_g0_index():
    c = run.Corpus(make_corpus())
    e80 = {(a, b) for a, nb in c.adj.items() for b, j in nb if j >= run.THR_MAIN}
    idx = run.NearIndex(c.uniques)
    g0 = set()
    for a, u in enumerate(c.uniques):
        for b in idx.query(u):
            if b != a:
                g0.add((a, b))
    assert e80 == g0, (len(e80), len(g0))


def build_toy():
    texts = make_corpus()
    c = run.Corpus(texts)
    n = len(texts)
    idx = list(range(n))
    random.Random(7).shuffle(idx)
    te, tr = sorted(idx[: n // 5]), sorted(idx[n // 5:])
    y = [random.Random(i).randint(0, 1) for i in range(n)]
    users = ["u%d" % (i % 37) for i in range(n)]
    task = run.build_task(c, tr, te, [y[i] for i in tr], [y[i] for i in te], users)
    return c, tr, te, y, task


def test_build_task_consistency():
    c, tr, te, y, task = build_toy()
    q, e, q60 = task["variants"]["q80"], task["variants"]["e"], task["variants"]["q60"]
    assert np.all(e["leaked"] <= q["leaked"]) and np.all(q["leaked"] <= q60["leaked"])
    trs = set(tr)
    for k, i in enumerate(te):
        has_exact = any(c.uid[j] == c.uid[i] for j in tr) and c.uid[i] >= 0
        assert bool(e["leaked"][k]) == has_exact
    assert set(q["d_tr"]) <= set(task["variants"]["closed"]["d_tr"]) <= trs
    assert (q["concord"] > 0).sum() == q["leaked"].sum()
    st = task["cluster_stats"]
    assert 0 < st["largest_cluster_test_share"] <= 1
    assert "n_user_union_clusters" in st


def test_draw_matched_properties():
    c, tr, te, y, task = build_toy()
    ytr = [y[i] for i in tr]
    groups, info, n_q = run.train_groups(c, tr, ytr)
    v = task["variants"]["q80"]
    s_keys = set(v["d_uids"])
    assert sorted(i for k in s_keys for i in groups[k]) == v["d_tr"]
    pool = run.make_pool(s_keys, groups, info)
    items, dg = run.draw_matched(s_keys, groups, info, n_q, np.random.RandomState(5), pool)
    assert not set(items) & set(v["d_tr"])
    s_items = len(v["d_tr"])
    assert abs(len(items) - s_items) <= int(np.floor(0.01 * s_items)) or dg["unfilled_items"] > 0
    items2, _ = run.draw_matched(s_keys, groups, info, n_q, np.random.RandomState(5), pool)
    assert items == items2
    items3, _ = run.draw_matched(s_keys, groups, info, n_q, np.random.RandomState(6), pool)
    assert items != items3 or len(items) == 0
    # label composition of the draw follows the removal set closely
    lab = dict(zip(tr, ytr))
    cs = collections.Counter(lab[i] for i in v["d_tr"])
    cd = collections.Counter(lab[i] for i in items)
    for l in cs:
        assert abs(cs[l] - cd[l]) <= max(2, 0.2 * cs[l])


def test_tmi():
    r = run.tmi(["a", "a", "a", "b", "b", "c", ""], [1, 1, 0, 1, 1, 0, 1], [1] * 7)
    assert r["N"] == 7 and r["dup_groups"] == 2 and r["incoherent_groups"] == 1 and r["min_flips"] == 1
    r5 = run.tmi(["a", "a"], [1, 0], [3, 6], min_words=5)
    assert r5["N"] == 1 and r5["dup_groups"] == 0


def test_user_book():
    texts = ["كتاب رائع جدا", "كتاب رائع جدا", "قصة مملة", "قصة طويلة ومملة جدا لم تعجبني ابدا", "شيء اخر"]
    c = run.Corpus(texts)
    labr = {"user": ["u1", "u1", "u2", "u2", "u3"], "book": ["b1", "b1", "b2", "b2", "b3"], "rating": [5, 5, 2, 1, 3]}
    r = run.labr_user_book(c, labr)
    assert r["groups"].get("identical_raw|same_rating") == 1
    assert r["groups"].get("different|diff_rating") == 1


def test_reading_sheet_blind():
    c, tr, te, y, task = build_toy()
    sheet, key = run.reading_sheet("T", c, te, [y[i] for i in te], task, np.random.RandomState(3))
    assert len(sheet) == len(key) and all(set(r) == {"id", "texte_1", "texte_2"} for r in sheet)
    types = collections.Counter(k["type"] for k in key)
    assert types["exact"] <= run.N_EXACT_PAIRS and types["decoy"] <= run.N_DECOYS
    near_expected = int((task["variants"]["q80"]["leaked"] & ~task["exact_leaked"]).sum())
    assert types["near"] == near_expected
    assert all(k["J"] >= run.THR_MAIN for k in key if k["type"] == "near")
    assert all(run.THR_LOW <= k["J"] < run.THR_MAIN for k in key if k["type"] == "decoy")



def test_draw_big_groups_and_adjust():
    # synthetic groups: key -> items; info: (label, quintile, size, mixed)
    groups, info, nxt = {}, {}, 0

    def add(label, q, size):
        nonlocal nxt
        key = len(groups)
        groups[key] = list(range(nxt, nxt + size))
        info[key] = (label, q, size, False)
        nxt += size
        return key

    s_keys = {add(0, 1, 40), add(1, 2, 6), add(0, 0, 1), add(1, 1, 2)}
    for _ in range(3):
        add(0, 1, 4)          # big groups much smaller than 40 -> singleton adjustment needed
    add(1, 2, 7)
    for q in range(3):
        for lab in (0, 1):
            for _ in range(60):
                add(lab, q, 1)
            for _ in range(5):
                add(lab, q, 2)
    items, dg = run.draw_matched(s_keys, groups, info, 3, np.random.RandomState(1))
    s_items = sum(info[k][2] for k in s_keys)
    assert not set(items) & {i for k in s_keys for i in groups[k]}
    assert abs(len(items) - s_items) <= int(np.floor(0.01 * s_items))
    assert dg["singleton_adjust"] > 0
    sizes = sorted(info[k][2] for k in groups if set(groups[k]) <= set(items) and info[k][2] >= 4)
    assert 7 in sizes and 4 in sizes


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
