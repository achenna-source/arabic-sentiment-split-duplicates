# ================================================================ kernel B (CPU)
# Implements protocole_principal.md v1, sections 4 to 6 (LinearSVC and LogisticRegression), the automatic
# categories of section 10, and the descriptive additions dated in ecarts.md (deviations 1 and 2).
# Everything above this line is copied verbatim from kaggle/k_g0/run.py and kaggle/ka_body.py.
# Kernel A's main() is defined above but never called. The removal sets and the random draws are read
# from kernel A's frozen outputs and checked against a recomputation.
import glob
import multiprocessing as mp
import warnings

GROUP = "__GROUP__"
GROUPS = {"b1": ["L5u"], "b2": ["L2u", "L5b", "L2b"], "b3": ["A4u", "A4b", "Hb"]}
R_LR = 39
N_JOBS = 4
DEADLINE_S = 11 * 3600
KA_DIR = None
PLAN = [("svm", "q80"), ("svm", "e"), ("svm", "complet"), ("svm", "closed"), ("svm", "q60"),
        ("lr", "q80"), ("lr", "e"), ("lr", "complet")]
R_OF = {"svm": {"q80": R_MAIN, "e": R_MAIN, "closed": R_SENS, "q60": R_SENS, "complet": 0},
        "lr": {"q80": R_LR, "e": R_LR, "complet": 0}}
FEATS = {"svm": {"analyzer": "char_wb", "ngram_range": (2, 5), "max_features": 500000},
         "lr": {"analyzer": "word", "ngram_range": (1, 2), "max_features": None}}


# ---------------------------------------------------------------- features (section 5)
def sk_vectorizer(kind):
    """The vectorizer of the protocol, as sklearn builds it (reference path)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    f = FEATS[kind]
    return TfidfVectorizer(analyzer=f["analyzer"], ngram_range=f["ngram_range"], min_df=2, sublinear_tf=True,
                           max_features=f["max_features"], dtype=np.float32)


def full_counts(texts, kind):
    """Raw n-gram counts of every document of a corpus, columns in sorted term order (no min_df, no limit)."""
    from sklearn.feature_extraction.text import CountVectorizer
    f = FEATS[kind]
    cv = CountVectorizer(analyzer=f["analyzer"], ngram_range=f["ngram_range"], dtype=np.float32)
    x = cv.fit_transform(texts).tocsr()
    x.sort_indices()
    return x


def tfidf_fast(x, rows_tr, rows_te, max_features):
    """Refit of the TF-IDF vectorizer on rows_tr, computed from the precomputed counts.

    Same vocabulary rule as sklearn (min_df = 2 on the training rows, then the max_features most frequent
    terms with sklearn's own ordering), same idf, same sublinear tf, same l2 norm. Checked against
    sk_vectorizer in the kernel before use (fast_path_check)."""
    from sklearn.feature_extraction.text import TfidfTransformer
    xtr = x[rows_tr]
    df = np.bincount(xtr.indices, minlength=x.shape[1])
    present = np.flatnonzero(df > 0)
    mask = df[present] >= 2
    if max_features is not None and mask.sum() > max_features:
        tfs = np.asarray(xtr.sum(axis=0)).ravel()[present]
        assert tfs.dtype == np.float32 and tfs.max() < 2 ** 24, "float32 term counts are not exact"
        inds = (-tfs[mask]).argsort()[:max_features]
        new = np.zeros(len(present), dtype=bool)
        new[np.where(mask)[0][inds]] = True
        mask = new
    cols = present[mask]
    a = xtr[:, cols]
    b = x[rows_te][:, cols]
    a.sort_indices()
    b.sort_indices()
    t = TfidfTransformer(sublinear_tf=True)
    return t.fit_transform(a), t.transform(b)


def same_matrix(a, b):
    """Same entries (storage order inside a row ignored)."""
    if a.shape != b.shape:
        return False
    a = a.tocsr().copy()
    b = b.tocsr().copy()
    a.sort_indices()
    b.sort_indices()
    return bool(np.array_equal(a.indptr, b.indptr) and np.array_equal(a.indices, b.indices)
                and np.array_equal(a.data, b.data))


def make_clf(kind):
    if kind == "svm":
        from sklearn.svm import LinearSVC
        return LinearSVC(C=1.0, random_state=0, max_iter=5000)
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=1.0, solver="saga", max_iter=2000, random_state=0)


_G = {}


def _features(kind, rows_tr):
    if _G["fast"][kind]:
        return tfidf_fast(_G["X"][kind], rows_tr, _G["te"], FEATS[kind]["max_features"])
    vec = sk_vectorizer(kind)
    a = vec.fit_transform([_G["norm"][i] for i in rows_tr])
    return a, vec.transform(_G["te_norm"])


def _fit_one(job):
    from sklearn.exceptions import ConvergenceWarning
    kind, variant, r, rows_tr = job
    t = time.time()
    a, b = _features(kind, rows_tr)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        clf = make_clf(kind).fit(a, _G["code_at"][rows_tr])
    conv = any(issubclass(x.category, ConvergenceWarning) for x in w)
    pred = clf.predict(b).astype(np.int16)
    return kind, variant, r, pred, int(a.shape[1]), bool(conv), round(time.time() - t, 2)


def fast_path_check(kind, rows_list):
    """Compare tfidf_fast with sklearn's TfidfVectorizer on the given training sets; fit both models."""
    out = []
    for rows in rows_list:
        a1, b1 = tfidf_fast(_G["X"][kind], rows, _G["te"], FEATS[kind]["max_features"])
        vec = sk_vectorizer(kind)
        a2 = vec.fit_transform([_G["norm"][i] for i in rows])
        b2 = vec.transform(_G["te_norm"])
        ok = same_matrix(a1, a2) and same_matrix(b1, b2)
        y = _G["code_at"][rows]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p1 = make_clf(kind).fit(a1, y).predict(b1)
            p2 = make_clf(kind).fit(a2, y).predict(b2)
        out.append({"n_train": len(rows), "same_matrices": ok, "n_features": int(a1.shape[1]),
                    "prediction_agreement": float(np.mean(p1 == p2))})
    return out


# ---------------------------------------------------------------- descriptives (ecarts.md, section 10)
STRIP_RT = re.compile(r"\s+")


def strip_rt_mentions_links(t):
    t = URL.sub(" ", t)
    t = MENTION.sub(" ", t)
    t = RT.sub(" ", t)
    return STRIP_RT.sub(" ", t).strip()


def removal_profiles(corpus, tr, lab_of, groups, info, d_items, draws):
    """Distinct texts, length, labels and per-cell deficit of the dedup removal and of the random draws."""
    cell_of = {}
    for key, items in groups.items():
        lab, q, s, _ = info[key]
        for i in items:
            cell_of[i] = (lab, q, size_class(s))

    def prof(items):
        items = [int(i) for i in items]
        keys = {int(corpus.uid[i]) if corpus.uid[i] >= 0 else -1 - i for i in items}
        return {"items": len(items), "distinct_texts": len(keys),
                "mean_words": float(np.mean(corpus.wc[items])) if items else None,
                "labels": collections.Counter(str(lab_of[i]) for i in items),
                "cells": collections.Counter(cell_of[i] for i in items)}

    d = prof(d_items)
    rs = [prof(x) for x in draws]
    out = {"dedup": {k: (dict(v) if isinstance(v, collections.Counter) else v) for k, v in d.items() if k != "cells"}}
    if rs:
        labs = sorted({l for p in rs for l in p["labels"]} | set(d["labels"]))
        mw = [p["mean_words"] for p in rs if p["mean_words"] is not None]
        out["random_mean"] = {
            "items": float(np.mean([p["items"] for p in rs])),
            "distinct_texts": float(np.mean([p["distinct_texts"] for p in rs])),
            "mean_words": float(np.mean(mw)) if mw else None,
            "labels": {l: float(np.mean([p["labels"].get(l, 0) for p in rs])) for l in labs},
        }
        out["distinct_texts_random_minus_dedup"] = out["random_mean"]["distinct_texts"] - d["distinct_texts"]
        by_size, by_label = collections.Counter(), collections.Counter()
        for p in rs:
            for c, n in d["cells"].items():
                gap = max(0, n - p["cells"].get(c, 0))
                by_size["size_%s" % ("4+" if c[2] == 4 else c[2])] += gap / len(rs)
                by_label[str(c[0])] += gap / len(rs)
        out["deficit_by_size_class"] = {k: round(v, 2) for k, v in sorted(by_size.items())}
        out["deficit_by_label"] = {k: round(v, 2) for k, v in sorted(by_label.items())}
    return out


def leaked_categories(bench, corpus, te, leaked, thr, exact_only, train_uids, tr_by_uid, meta):
    c = collections.Counter()
    for k, i in enumerate(te):
        if not leaked[k]:
            continue
        u = int(corpus.uid[i])
        m = matched_uids(corpus, u, train_uids, thr, exact_only)
        doubles = [t for v in m for t in tr_by_uid[v]]
        if bench == "LABR":
            us, bk = meta["user"][i], meta["book"][i]
            if any(meta["user"][t] == us and meta["book"][t] == bk for t in doubles):
                rel = "same_user_same_book"
            elif any(meta["user"][t] == us for t in doubles):
                rel = "same_user_other_book"
            else:
                rel = "other_users"
        else:
            if bench == "ASTD":
                base = strip_rt_mentions_links(corpus.texts[i])
                same = any(strip_rt_mentions_links(corpus.texts[t]) == base for t in doubles)
                tag = "identical_after_rt_mentions_links"
            else:
                same = any(corpus.texts[t].strip() == corpus.texts[i].strip() for t in doubles)
                tag = "identical_raw"
            if same:
                rel = tag
            elif u in m:
                rel = "identical_after_normalization"
            else:
                rel = "near_copy"
        c[rel + ("|lt5words" if corpus.wc[i] < 5 else "|ge5words")] += 1
    return dict(sorted(c.items()))


def test_to_validation(corpus, te, va):
    va_uids = {int(corpus.uid[i]) for i in va if corpus.uid[i] >= 0}
    ex = qu = 0
    for i in te:
        u = int(corpus.uid[i])
        if u < 0:
            continue
        if u in va_uids:
            ex += 1
            qu += 1
        elif matched_uids(corpus, u, va_uids, THR_MAIN, False):
            qu += 1
    n = len(te)
    return {"n_test": n, "n_validation": len(va), "k_exact": ex, "k_quasi": qu,
            "f_exact": ex / n, "f_quasi": qu / n}


# ---------------------------------------------------------------- main
def find_ka_dir():
    if KA_DIR:
        return KA_DIR
    hits = sorted(glob.glob("/kaggle/input/**/ka_task_L5u.npz", recursive=True))
    if not hits:
        raise RuntimeError("kernel A outputs not found under /kaggle/input")
    return os.path.dirname(hits[0])


def task_labels(bench, split, data):
    if bench == "LABR":
        rat = data["rating"]
        return (lambda i: 0 if rat[i] <= 2 else 1) if split.startswith("2class") else (lambda i: rat[i])
    if bench == "ASTD":
        return lambda i: data["label"][i]
    return lambda i: 0 if data["rating"][i] <= 2 else 1


def save_task(code, preds, classes, te, rep):
    arrays = {"classes": np.array(classes), "te": np.array(te, dtype=np.int64)}
    for (kind, v), p in preds.items():
        arrays["%s_%s" % (kind, v)] = p
    np.savez_compressed(os.path.join(OUT, "kb_pred_%s.npz" % code), **arrays)
    with open(os.path.join(OUT, "kb_task_%s.json" % code), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1, default=str)


def main_b():
    t0 = time.time()
    tasks = GROUPS[GROUP]
    ka_dir = find_ka_dir()
    with open(os.path.join(ka_dir, "ka_manifest.json"), encoding="utf-8") as fh:
        ka_man = json.load(fh)
    import scipy
    import sklearn
    import pandas
    manifest = {"protocol": "protocole_principal.md v1 (kernel B, CPU), ecarts 1-2", "group": GROUP, "tasks": tasks,
                "ka_dir": ka_dir, "python": sys.version, "platform": platform.platform(),
                "cpu_count": os.cpu_count(), "n_jobs": N_JOBS, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
                             "pandas": pandas.__version__}, "files": {}}
    benches = sorted({b for c, b, s in TASKS_A if c in tasks})
    prefix = {"LABR": "labr/", "ASTD": "astd/", "HARD": "hard/"}
    files = {}
    for k, meta in ka_man["files"].items():
        if not any(k.startswith(prefix[b]) for b in benches):
            continue
        b = fetch(meta["url"])
        h = hashlib.sha256(b).hexdigest()
        assert h == meta["sha256"], "source file changed since kernel A: %s" % k
        files[k] = b
        manifest["files"][k] = {"url": meta["url"], "sha256": h}
    log("fetched", len(files), "files, identical to kernel A")

    data, corpora, splits_extra = {}, {}, {}
    if "LABR" in benches:
        data["LABR"] = load_labr(files)
    if "ASTD" in benches:
        data["ASTD"] = load_astd(files)
    if "HARD" in benches:
        hard = load_hard(files)
        data["HARD"] = hard
        from sklearn.model_selection import train_test_split
        keep = [i for i, r in enumerate(hard["rating"]) if r != 3]
        hy = np.array([0 if hard["rating"][i] <= 2 else 1 for i in keep])
        trva, hte = train_test_split(np.array(keep), test_size=0.10, stratify=hy, random_state=HARD_SEED)
        yv = np.array([0 if hard["rating"][i] <= 2 else 1 for i in trva])
        htr, hva = train_test_split(trva, test_size=1.0 / 9.0, stratify=yv, random_state=HARD_SEED)
        splits_extra["Hb"] = {"tr": [int(i) for i in htr], "te": [int(i) for i in hte], "va": [int(i) for i in hva]}
    for b in benches:
        ts = time.time()
        corpora[b] = Corpus(data[b]["text"])
        log("corpus", b, corpora[b].edge_diag, round(time.time() - ts, 1), "s")

    xcache = {b: {} for b in benches}
    ctx = mp.get_context("fork") if N_JOBS > 1 else None
    for code, bench, split in TASKS_A:
        if code not in tasks:
            continue
        ts = time.time()
        corpus = corpora[bench]
        z = np.load(os.path.join(ka_dir, "ka_task_%s.npz" % code))
        tr = [int(i) for i in z["tr"]]
        te = [int(i) for i in z["te"]]
        labf = task_labels(bench, split, data[bench])
        ytr = [labf(i) for i in tr]
        yte = [labf(i) for i in te]
        assert [str(y) for y in ytr] == z["y_tr"].tolist() and [str(y) for y in yte] == z["y_te"].tolist()
        rep = {"code": code, "n_train": len(tr), "n_test": len(te), "checks": {}, "descriptives": {}, "fits": {},
               "not_run": []}

        # 1. recomputation of kernel A structures
        task = build_task(corpus, tr, te, ytr, yte, data[bench].get("user") if bench == "LABR" else None)
        for v in ("q80", "e", "closed", "q60"):
            assert task["variants"][v]["d_tr"] == z["D_" + v].tolist(), "removal set differs from kernel A: " + v
        for v in ("q80", "e", "q60"):
            assert np.array_equal(task["variants"][v]["leaked"], z["leaked_" + v]), "leak flags differ: " + v
        groups, info, n_q = train_groups(corpus, tr, ytr)
        draws = {}
        for v in ("q80", "e", "closed", "q60"):
            off = z["draws_off_" + v]
            dr = z["draws_" + v]
            draws[v] = [dr[off[r]:off[r + 1]] for r in range(len(off) - 1)]
        s_keys = set(task["variants"]["q80"]["d_uids"])
        again, _ = draw_matched(s_keys, groups, info, n_q, np.random.RandomState(SEED_DRAW + 1),
                                make_pool(s_keys, groups, info))
        assert sorted(again) == sorted(draws["q80"][0].tolist()), "draw 1 differs from kernel A"
        rep["checks"]["kernel_a_recomputed"] = True

        # 2. descriptives
        lab_of = dict(zip(tr, ytr))
        for v in ("q80", "e", "closed", "q60"):
            rep["descriptives"]["removal_" + v] = removal_profiles(corpus, tr, lab_of, groups, info,
                                                                   z["D_" + v].tolist(), draws[v])
        cats = {}
        for v, thr, exact_only in (("q80", THR_MAIN, False), ("e", THR_MAIN, True)):
            cats[v] = leaked_categories(bench, corpus, te, z["leaked_" + v], thr, exact_only,
                                        task["train_uids"], task["tr_by_uid"], data[bench])
        rep["descriptives"]["leaked_categories"] = cats
        if bench == "ASTD":
            va = read_index_file(files["astd/%s-validation.txt" % split])
            rep["descriptives"]["test_to_validation"] = test_to_validation(corpus, te, va)
        elif bench == "HARD":
            assert splits_extra["Hb"]["tr"] == tr and splits_extra["Hb"]["te"] == te
            rep["descriptives"]["test_to_validation"] = test_to_validation(corpus, te, splits_extra["Hb"]["va"])
        log(code, "checks and descriptives", round(time.time() - ts, 1), "s")

        # 3. fits
        classes = sorted({str(y) for y in ytr} | {str(y) for y in yte})
        cidx = {c: k for k, c in enumerate(classes)}
        code_at = np.full(len(corpus.texts), -1, dtype=np.int16)
        code_at[np.array(tr)] = [cidx[str(y)] for y in ytr]
        code_at[np.array(te)] = [cidx[str(y)] for y in yte]
        tr_arr = np.array(tr, dtype=np.int64)

        def minus(remove):
            rm = set(int(i) for i in remove)
            return np.array([i for i in tr if i not in rm], dtype=np.int64)

        _G.clear()
        _G.update({"norm": corpus.norm, "te": np.array(te, dtype=np.int64), "te_norm": [corpus.norm[i] for i in te],
                   "code_at": code_at, "X": {}, "fast": {}})
        for kind in ("svm", "lr"):
            if kind not in xcache[bench]:
                xcache[bench][kind] = full_counts(corpus.norm, kind)
            _G["X"][kind] = xcache[bench][kind]
            _G["fast"][kind] = True
            chk = fast_path_check(kind, [tr_arr, minus(z["D_q80"])])
            _G["fast"][kind] = all(c["same_matrices"] for c in chk)
            rep["checks"]["fast_path_" + kind] = chk
            log(code, kind, "fast path", _G["fast"][kind], chk)

        preds = {}
        for kind, v in PLAN:
            if time.time() - t0 > DEADLINE_S:
                rep["not_run"].append([kind, v])
                continue
            R = R_OF[kind][v]
            if v == "complet":
                jobs = [(kind, v, 0, tr_arr)]
            else:
                jobs = [(kind, v, 0, minus(z["D_" + v]))] + [(kind, v, r, minus(draws[v][r - 1])) for r in range(1, R + 1)]
            p = np.full((len(jobs), len(te)), -1, dtype=np.int16)
            info_fit = {"n_fits": len(jobs), "done": 0, "convergence_warnings": 0, "seconds": [], "n_features": []}
            tb = time.time()

            def take(res):
                _, _, r, pred, nf, conv, sec = res
                p[r] = pred
                info_fit["done"] += 1
                info_fit["convergence_warnings"] += int(conv)
                info_fit["seconds"].append(sec)
                info_fit["n_features"].append(nf)

            parallel_ok = False
            if N_JOBS > 1:
                from concurrent.futures import ProcessPoolExecutor, as_completed
                ex = ProcessPoolExecutor(max_workers=N_JOBS, mp_context=ctx)
                try:
                    futs = [ex.submit(_fit_one, j) for j in jobs]
                    for fu in as_completed(futs):
                        take(fu.result())
                        if time.time() - t0 > DEADLINE_S + 1800:
                            break
                    parallel_ok = True
                except Exception as e:  # noqa: BLE001  (e.g. a worker killed for lack of memory)
                    log(code, kind, v, "parallel run failed, block redone serially:", repr(e))
                    rep.setdefault("parallel_failures", []).append([kind, v, repr(e)])
                    p[:] = -1
                    info_fit.update({"done": 0, "convergence_warnings": 0, "seconds": [], "n_features": []})
                finally:
                    ex.shutdown(wait=False, cancel_futures=True)
            if not parallel_ok:
                for j in jobs:
                    take(_fit_one(j))
                    if time.time() - t0 > DEADLINE_S + 1800:
                        break
            if sys.platform.startswith("linux"):
                import resource
                info_fit["max_rss_children_mb"] = round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024, 1)
            info_fit["wall_seconds"] = round(time.time() - tb, 1)
            info_fit["mean_fit_seconds"] = float(np.mean(info_fit["seconds"])) if info_fit["seconds"] else None
            info_fit["n_features"] = [int(min(info_fit["n_features"])), int(max(info_fit["n_features"]))] if info_fit["n_features"] else None
            del info_fit["seconds"]
            preds[(kind, v)] = p
            rep["fits"]["%s_%s" % (kind, v)] = info_fit
            save_task(code, preds, classes, te, rep)
            log(code, kind, v, "fits", info_fit["done"], "/", len(jobs), "wall", info_fit["wall_seconds"], "s",
                "conv", info_fit["convergence_warnings"])
        rep["seconds"] = round(time.time() - ts, 1)
        save_task(code, preds, classes, te, rep)
        log(code, "done", rep["seconds"], "s")

    manifest["seconds_total"] = round(time.time() - t0, 1)
    manifest["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(OUT, "kb_manifest_%s.json" % GROUP), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)
    log("done", manifest["seconds_total"], "s")


if __name__ == "__main__":
    main_b()
