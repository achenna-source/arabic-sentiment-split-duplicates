# -*- coding: utf-8 -*-
"""G0 kernel: cross-split leakage ceiling in Arabic sentiment benchmarks.

Implements protocole_G0.md v1 (frozen 2026-12-17). CPU only.
Writes g0_results.json, g0_manifest.json and g0_items.jsonl to the working dir.
"""
import hashlib
import io
import json
import os
import platform
import re
import sys
import time
import unicodedata
import urllib.request
import zipfile
import zlib

import numpy as np

# ---------------------------------------------------------------- constants
NUM_PERM = 128
BANDS = 32
ROWS = 4
SEED_LSH = 20261217
JACCARD = 0.80
SHINGLE = 5
PRIME = 2147483647  # 2^31 - 1
HARD_SEED = 42

RAW = "https://raw.githubusercontent.com"
REPOS = {
    "LABR": "mohamedadaly/LABR",
    "ASTD": "mahmoudnabil/ASTD",
    "HARD": "elnagara/HARD-Arabic-Dataset",
}
LABR_SPLITS = ["2class-balanced", "2class-unbalanced", "5class-balanced", "5class-unbalanced"]
ASTD_SPLITS = ["4class-balanced", "4class-unbalanced"]
TASKS = [
    ("L5u", "LABR", "5class-unbalanced"),
    ("L2u", "LABR", "2class-unbalanced"),
    ("L5b", "LABR", "5class-balanced"),
    ("L2b", "LABR", "2class-balanced"),
    ("A4u", "ASTD", "4class-unbalanced"),
    ("A4b", "ASTD", "4class-balanced"),
    ("H2", "HARD", "random-80-10-10-seed42"),
]

OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- download
def fetch(url, tries=4):
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-kernel"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(5 * (k + 1))
    raise RuntimeError("download failed: %s (%r)" % (url, last))


def repo_head(repo):
    try:
        b = fetch("https://api.github.com/repos/%s/commits/master" % repo, tries=2)
        return json.loads(b.decode("utf-8")).get("sha")
    except Exception as e:  # noqa: BLE001
        return "unavailable: %r" % (e,)


# ---------------------------------------------------------------- normalisation
TASHKEEL = re.compile("[ؐ-ًؚ-ٰٟۖ-ۭ]")
URL = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
ENT = re.compile(r"&[A-Za-z0-9#]+;")
MENTION = re.compile(r"@\w+")
RT = re.compile(r"(^|\s)RT(?=\s|:|$)")
REPEAT = re.compile(r"(.)\1{2,}")
_map = {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"}
for i in range(10):
    _map[chr(0x0660 + i)] = str(i)  # Arabic-Indic digits
    _map[chr(0x06F0 + i)] = str(i)  # Extended (Persian) digits
CHARMAP = str.maketrans(_map)


def normalize(t):
    t = unicodedata.normalize("NFKC", t or "")
    t = URL.sub(" ", t)
    t = ENT.sub(" ", t)
    t = MENTION.sub(" ", t)
    t = RT.sub(" ", t)
    t = t.replace("_", " ")
    t = TASHKEEL.sub("", t).replace("ـ", "")
    t = t.translate(CHARMAP).lower()
    t = "".join(" " if unicodedata.category(ch)[0] in "PSC" else ch for ch in t)
    t = REPEAT.sub(r"\1\1", t)
    return " ".join(t.split())


# ---------------------------------------------------------------- minhash
_rng = np.random.RandomState(SEED_LSH)
PERM_A = _rng.randint(1, PRIME, size=NUM_PERM).astype(np.int64)
PERM_B = _rng.randint(0, PRIME, size=NUM_PERM).astype(np.int64)


def shingle_hashes(n):
    """Sorted unique hashed character 5-grams of a normalised string (empty if len < 5)."""
    if len(n) < SHINGLE:
        return np.zeros(0, dtype=np.int64)
    hs = {zlib.crc32(n[i:i + SHINGLE].encode("utf-8")) % PRIME for i in range(len(n) - SHINGLE + 1)}
    return np.array(sorted(hs), dtype=np.int64)


def minhash(h):
    return ((PERM_A[:, None] * h[None, :] + PERM_B[:, None]) % PRIME).min(axis=1)


def band_keys(sig):
    return [bytes([j]) + sig[j * ROWS:(j + 1) * ROWS].tobytes() for j in range(BANDS)]


def jaccard(a, b):
    inter = np.intersect1d(a, b, assume_unique=True).size
    union = a.size + b.size - inter
    return inter / union if union else 0.0


class NearIndex:
    """LSH index over unique normalised training strings."""

    def __init__(self, uniques):
        self.uniques = uniques
        self.sh = []
        self.buckets = {}
        for k, u in enumerate(uniques):
            h = shingle_hashes(u)
            self.sh.append(h)
            if h.size == 0:
                continue
            for key in band_keys(minhash(h)):
                self.buckets.setdefault(key, []).append(k)

    def query(self, n):
        """Indices (into uniques) of strings with Jaccard >= JACCARD to n."""
        h = shingle_hashes(n)
        if h.size == 0:
            return []
        cand = set()
        for key in band_keys(minhash(h)):
            cand.update(self.buckets.get(key, ()))
        return sorted(k for k in cand if jaccard(h, self.sh[k]) >= JACCARD)


# ---------------------------------------------------------------- stats
def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5
    return [(c - m) / d, (c + m) / d]


def ceiling(f, a_clean):
    return 100.0 * f * (1.0 - a_clean)


# ---------------------------------------------------------------- leakage
def leak_flags(train_txt, train_y, test_txt, test_y):
    """Per-test-item leakage against a training set (all inputs are lists)."""
    tr_norm = [normalize(t) for t in train_txt]
    te_norm = [normalize(t) for t in test_txt]
    by_norm = {}
    for n, y in zip(tr_norm, train_y):
        if n:
            by_norm.setdefault(n, set()).add(y)
    uniques = sorted(by_norm)
    idx = NearIndex(uniques)
    raw_set = set(train_txt)
    cache = {}
    rows = []
    for t, n, y in zip(test_txt, te_norm, test_y):
        exact = bool(n) and n in by_norm
        if n and n not in cache:
            cache[n] = [uniques[k] for k in idx.query(n)]
        near_strs = cache.get(n, []) if n else []
        labels = set()
        if exact:
            labels |= by_norm[n]
        for s in near_strs:
            labels |= by_norm[s]
        leaked = exact or bool(near_strs)
        rows.append({
            "norm_len": len(n),
            "n_words": len(n.split()),
            "raw_exact": t in raw_set,
            "exact": exact,
            "near": bool(near_strs) and not exact,
            "leaked": leaked,
            "contra_any": leaked and any(l != y for l in labels),
            "contra_all": leaked and (y not in labels),
        })
    return rows, tr_norm, te_norm


def corpus_dup_rate(texts):
    ns = [normalize(t) for t in texts]
    cnt = {}
    for n in ns:
        if n:
            cnt[n] = cnt.get(n, 0) + 1
    dup = sum(1 for n in ns if n and cnt[n] >= 2)
    return dup / len(ns) if ns else None


# ---------------------------------------------------------------- model
def svm_eval(tr_norm, ytr, te_norm, yte, leaked):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import f1_score
    from sklearn.svm import LinearSVC

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                          sublinear_tf=True, max_features=500000, dtype=np.float32)
    xtr = vec.fit_transform(tr_norm)
    clf = LinearSVC(C=1.0, random_state=0, max_iter=5000).fit(xtr, ytr)
    pred = clf.predict(vec.transform(te_norm))
    yte = np.asarray(yte)
    ok = pred == yte
    lk = np.asarray(leaked, dtype=bool)

    def acc(mask):
        return float(ok[mask].mean()) if mask.any() else None

    return {
        "a_all": acc(np.ones_like(lk)),
        "a_leak": acc(lk),
        "a_clean": acc(~lk),
        "macro_f1_all": float(f1_score(yte, pred, average="macro")),
        "macro_f1_clean": float(f1_score(yte[~lk], pred[~lk], average="macro")) if (~lk).any() else None,
        "n_features": int(xtr.shape[1]),
    }, pred


# ---------------------------------------------------------------- loaders
def read_index_file(b):
    return [int(x.strip()) for x in b.decode("utf-8").splitlines() if x.strip()]


def load_labr(files):
    lines = files["labr/reviews.tsv"].decode("utf-8").splitlines()
    lines = [r.strip() for r in lines if r and r[0] != "#"]
    rating, user, book, body = [], [], [], []
    for r in lines:
        p = r.split("\t")
        rating.append(int(p[0]))
        user.append(p[2])
        book.append(p[3])
        body.append(p[4] if len(p) > 4 else "")
    return {"rating": rating, "user": user, "book": book, "text": body}


def load_astd(files):
    lines = files["astd/Tweets.txt"].decode("utf-8").splitlines()
    lines = [re.sub(r"\s+$", "", re.sub(r"^\s+", "", r)) for r in lines]
    text, lab = [], []
    for r in lines:
        p = r.split("\t")
        text.append(p[0])
        lab.append(p[-1] if len(p) > 1 else "")
    return {"text": text, "label": lab}


def load_hard(files):
    import pandas as pd

    z = zipfile.ZipFile(io.BytesIO(files["hard/balanced-reviews.zip"]))
    names = [n for n in z.namelist() if not n.endswith("/") and "__MACOSX" not in n]
    target = [n for n in names if n.lower().endswith(".txt") or n.lower().endswith(".tsv")]
    if not target:
        raise RuntimeError("HARD zip has no .txt/.tsv: %r" % names)
    raw = z.read(target[0])
    last = None
    for enc in ("utf-16", "utf-8-sig", "utf-8"):
        try:
            df = pd.read_csv(io.BytesIO(raw), sep="\t", encoding=enc, dtype=str, quoting=3)
            cols = {c.strip().lower(): c for c in df.columns}
            if "rating" in cols and "review" in cols:
                return {
                    "file": target[0], "encoding": enc, "columns": list(df.columns),
                    "rating": df[cols["rating"]].astype(int).tolist(),
                    "text": df[cols["review"]].fillna("").tolist(),
                }
            last = "columns %r" % (list(df.columns),)
        except Exception as e:  # noqa: BLE001
            last = repr(e)
    raise RuntimeError("HARD unreadable (%s); first bytes %r" % (last, raw[:200]))


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    manifest = {"protocol": "protocole_G0.md v1", "python": sys.version, "platform": platform.platform(),
                "started": time.strftime("%Y-%m-%d %H:%M:%S"), "files": {}, "repo_heads": {}}
    try:
        import sklearn
        import pandas
        manifest["versions"] = {"numpy": np.__version__, "sklearn": sklearn.__version__, "pandas": pandas.__version__}
    except Exception as e:  # noqa: BLE001
        manifest["versions"] = repr(e)

    urls = {"labr/reviews.tsv": "%s/%s/master/data/reviews.tsv" % (RAW, REPOS["LABR"])}
    for s in LABR_SPLITS:
        for part in ("train", "test"):
            urls["labr/%s-%s.txt" % (s, part)] = "%s/%s/master/data/%s-%s.txt" % (RAW, REPOS["LABR"], s, part)
    urls["astd/Tweets.txt"] = "%s/%s/master/data/Tweets.txt" % (RAW, REPOS["ASTD"])
    for s in ASTD_SPLITS:
        for part in ("train", "validation", "test"):
            urls["astd/%s-%s.txt" % (s, part)] = "%s/%s/master/data/%s-%s.txt" % (RAW, REPOS["ASTD"], s, part)
    urls["hard/balanced-reviews.zip"] = "%s/%s/master/data/balanced-reviews.zip" % (RAW, REPOS["HARD"])

    files = {}
    for k, u in urls.items():
        b = fetch(u)
        files[k] = b
        manifest["files"][k] = {"url": u, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
        log("fetched", k, len(b))
    for name, repo in REPOS.items():
        manifest["repo_heads"][name] = repo_head(repo)

    for k in ("labr/reviews.tsv", "astd/Tweets.txt"):
        d = files[k].decode("utf-8")
        manifest.setdefault("line_diagnostics", {})[k] = {
            "splitlines": len(d.splitlines()), "newline_split": len(d.rstrip("\n").split("\n")),
            "empty_lines": sum(1 for r in d.splitlines() if not r.strip())}
    labr = load_labr(files)
    astd = load_astd(files)
    hard = load_hard(files)
    manifest["sizes"] = {"LABR": len(labr["text"]), "ASTD": len(astd["text"]), "HARD": len(hard["text"])}
    manifest["hard_read"] = {"file": hard["file"], "encoding": hard["encoding"], "columns": hard["columns"]}
    log("sizes", manifest["sizes"])

    # HARD split (frozen)
    from sklearn.model_selection import train_test_split
    keep = [i for i, r in enumerate(hard["rating"]) if r != 3]
    hy = np.array([0 if hard["rating"][i] <= 2 else 1 for i in keep])
    hidx = np.array(keep)
    trva, hte = train_test_split(hidx, test_size=0.10, stratify=hy, random_state=HARD_SEED)
    yv = np.array([0 if hard["rating"][i] <= 2 else 1 for i in trva])
    htr, hva = train_test_split(trva, test_size=1.0 / 9.0, stratify=yv, random_state=HARD_SEED)
    manifest["hard_split"] = {"n_kept": len(keep), "n_rating3_dropped": len(hard["rating"]) - len(keep),
                              "train": int(len(htr)), "validation": int(len(hva)), "test": int(len(hte))}

    corpus_dup = {"LABR": corpus_dup_rate(labr["text"]), "ASTD": corpus_dup_rate(astd["text"]),
                  "HARD": corpus_dup_rate([hard["text"][i] for i in keep])}

    results = {"tasks": {}, "corpus_dup_rate": corpus_dup}
    items_out = open(os.path.join(OUT, "g0_items.jsonl"), "w", encoding="utf-8")

    for code, bench, split in TASKS:
        ts = time.time()
        extra = {}
        if bench == "LABR":
            tr = read_index_file(files["labr/%s-train.txt" % split])
            te = read_index_file(files["labr/%s-test.txt" % split])
            va = []
            rat = labr["rating"]
            if split.startswith("2class"):
                bad = [i for i in tr + te if rat[i] == 3]
                assert not bad, "rating 3 in a 2-class split"
                lab = lambda i: 0 if rat[i] <= 2 else 1  # noqa: E731
            else:
                lab = lambda i: rat[i]  # noqa: E731
            txt = labr["text"]
            tr_users = {labr["user"][i] for i in tr}
            tr_pairs = {(labr["user"][i], labr["book"][i]) for i in tr}
            extra["labr_user_overlap"] = sum(labr["user"][i] in tr_users for i in te) / len(te)
            extra["labr_user_book_overlap"] = sum((labr["user"][i], labr["book"][i]) in tr_pairs for i in te) / len(te)
        elif bench == "ASTD":
            tr = read_index_file(files["astd/%s-train.txt" % split])
            te = read_index_file(files["astd/%s-test.txt" % split])
            va = read_index_file(files["astd/%s-validation.txt" % split])
            lab = lambda i: astd["label"][i]  # noqa: E731
            txt = astd["text"]
            bad = [i for i in tr + te + va if astd["label"][i] not in ("POS", "NEG", "NEUTRAL", "OBJ")]
            assert not bad, "unexpected ASTD labels (index shift?): %d" % len(bad)
        else:
            tr, te, va = [int(i) for i in htr], [int(i) for i in hte], [int(i) for i in hva]
            lab = lambda i: 0 if hard["rating"][i] <= 2 else 1  # noqa: E731
            txt = hard["text"]

        n_all = len(txt)
        assert max(tr + te + va) < n_all, "index out of range"
        assert not (set(tr) & set(te)), "train/test indices overlap"

        ytr = [lab(i) for i in tr]
        yte = [lab(i) for i in te]
        rows, tr_norm, te_norm = leak_flags([txt[i] for i in tr], ytr, [txt[i] for i in te], yte)
        leaked = [r["leaked"] for r in rows]
        n = len(rows)
        k = sum(leaked)
        f = k / n
        long_mask = [r["n_words"] >= 5 for r in rows]
        n_long = sum(long_mask)
        k_long = sum(1 for r, m in zip(rows, long_mask) if m and r["leaked"])

        model, pred = svm_eval(tr_norm, ytr, te_norm, yte, leaked)

        task = {
            "bench": bench, "split": split, "n_train": len(tr), "n_test": n, "n_validation": len(va),
            "label_counts_test": {str(c): int(sum(1 for y in yte if y == c)) for c in sorted(set(yte), key=str)},
            "k_leaked": k, "f": f, "f_wilson95": wilson(k, n),
            "f_exact": sum(r["exact"] for r in rows) / n,
            "f_near_only": sum(r["near"] for r in rows) / n,
            "f_raw_exact": sum(r["raw_exact"] for r in rows) / n,
            "n_test_5words": n_long, "f_5words": (k_long / n_long) if n_long else None,
            "n_empty_norm_test": sum(1 for r in rows if r["norm_len"] == 0),
            "contra_any_among_leaked": (sum(r["contra_any"] for r in rows) / k) if k else None,
            "contra_all_among_leaked": (sum(r["contra_all"] for r in rows) / k) if k else None,
            "model": model,
            "ceiling_points": ceiling(f, model["a_clean"]) if model["a_clean"] is not None else None,
            "gap_all_minus_clean_points": (100.0 * (model["a_all"] - model["a_clean"])) if model["a_clean"] is not None else None,
        }
        if va:
            vrows, _, _ = leak_flags([txt[i] for i in tr + va], ytr + [lab(i) for i in va], [txt[i] for i in te], yte)
            task["f_test_vs_train_plus_validation"] = sum(r["leaked"] for r in vrows) / n
        task.update(extra)
        task["seconds"] = round(time.time() - ts, 1)
        results["tasks"][code] = task
        for i, r, p in zip(te, rows, pred):
            out = {"task": code, "index": i, "label": str(lab(i)), "pred": str(p)}
            out.update({kk: r[kk] for kk in ("exact", "near", "leaked", "raw_exact", "n_words", "contra_any", "contra_all")})
            items_out.write(json.dumps(out, ensure_ascii=False) + "\n")
        log(code, "n_test", n, "f", round(f, 4), "a_clean", model["a_clean"], "C", task["ceiling_points"], task["seconds"], "s")

    items_out.close()
    manifest["seconds_total"] = round(time.time() - t0, 1)
    manifest["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(OUT, "g0_results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "g0_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)
    log("done", manifest["seconds_total"], "s")


if __name__ == "__main__":
    main()
