# ================================================================ kernel A
# Implements protocole_principal.md v1, sections 3, 4, 9, 10 and 11 (no model is trained here).
# Everything above this line is copied verbatim from kaggle/k_g0/run.py (G0 definitions).
import collections
import csv
import itertools

THR_MAIN = 0.80
THR_SENS = 0.60
THR_LOW = 0.50
SEED_DRAW = 20261218
SEED_SHEET = 20261220
R_MAIN = 99
R_SENS = 39
N_EXACT_PAIRS = 20
N_DECOYS = 30
SHEET_TASKS = ["L5u", "A4u"]
PRIMARY = ["L5u", "L5b", "L2b", "A4u"]
TASKS_A = [
    ("L5u", "LABR", "5class-unbalanced"),
    ("L2u", "LABR", "2class-unbalanced"),
    ("L5b", "LABR", "5class-balanced"),
    ("L2b", "LABR", "2class-balanced"),
    ("A4u", "ASTD", "4class-unbalanced"),
    ("A4b", "ASTD", "4class-balanced"),
    ("Hb", "HARD", "random-80-10-10-seed42"),
]


# ---------------------------------------------------------------- union-find
class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        p = self.p
        p.setdefault(x, x)
        root = x
        while p[root] != root:
            root = p[root]
        while p[x] != root:
            p[x], x = root, p[x]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.p[rb] = ra
            else:
                self.p[ra] = rb


# ---------------------------------------------------------------- corpus-level near edges
def all_pairs_edges(uniques, thr=THR_LOW):
    """Edges (a, b, J), a < b, between unique normalised strings with Jaccard >= thr (MinHash LSH + exact check)."""
    sh = [shingle_hashes(u) for u in uniques]
    keys = [band_keys(minhash(h)) if h.size else [] for h in sh]
    buckets = {}
    for k, ks in enumerate(keys):
        for key in ks:
            buckets.setdefault(key, []).append(k)
    edges, checks = [], 0
    for a, ks in enumerate(keys):
        cand = set()
        for key in ks:
            for b in buckets[key]:
                if b > a:
                    cand.add(b)
        for b in cand:
            checks += 1
            j = jaccard(sh[a], sh[b])
            if j >= thr:
                edges.append((a, b, j))
    diag = {"n_uniques": len(uniques), "n_with_shingles": sum(1 for h in sh if h.size),
            "max_bucket": max((len(v) for v in buckets.values()), default=0),
            "jaccard_checks": checks, "edges_ge_low": len(edges)}
    return edges, diag


class Corpus:
    """Normalised texts, unique ids and near-duplicate adjacency for one corpus."""

    def __init__(self, texts):
        self.texts = texts
        self.norm = [normalize(t) for t in texts]
        self.wc = np.array([len(n.split()) for n in self.norm])
        self.uniques = sorted({n for n in self.norm if n})
        pos = {u: k for k, u in enumerate(self.uniques)}
        self.uid = np.array([pos[n] if n else -1 for n in self.norm])
        edges, self.edge_diag = all_pairs_edges(self.uniques)
        self.adj = collections.defaultdict(list)
        for a, b, j in edges:
            self.adj[a].append((b, j))
            self.adj[b].append((a, j))


# ---------------------------------------------------------------- task structure
def matched_uids(corpus, u, train_uids, thr, exact_only):
    """Training uids that are doubles of unique u (u itself if present, plus near neighbours >= thr)."""
    out = set()
    if u < 0:
        return out
    if u in train_uids:
        out.add(u)
    if not exact_only:
        for v, j in corpus.adj.get(u, ()):
            if j >= thr and v in train_uids:
                out.add(v)
    return out


def build_task(corpus, tr, te, ytr, yte, users=None):
    """All per-task leakage structures of sections 3, 4 and 6."""
    uid = corpus.uid
    tr_by_uid = collections.defaultdict(list)
    for i, y in zip(tr, ytr):
        if uid[i] >= 0:
            tr_by_uid[int(uid[i])].append(i)
    train_uids = set(tr_by_uid)
    lab = dict(zip(tr, ytr))
    lab.update(dict(zip(te, yte)))
    out = {"variants": {}}
    for name, thr, exact_only in (("q80", THR_MAIN, False), ("e", THR_MAIN, True), ("q60", THR_SENS, False)):
        leaked = np.zeros(len(te), dtype=bool)
        concord = np.zeros(len(te), dtype=np.int8)  # 0 clean, 1 concordant, 2 mixed, 3 discordant
        d_uids = set()
        for k, (i, y) in enumerate(zip(te, yte)):
            m = matched_uids(corpus, int(uid[i]), train_uids, thr, exact_only)
            if not m:
                continue
            leaked[k] = True
            d_uids |= m
            labs = [lab[t] for v in m for t in tr_by_uid[v]]
            same = sum(1 for l in labs if l == y)
            concord[k] = 1 if same == len(labs) else (3 if same == 0 else 2)
        d_tr = sorted(t for v in d_uids for t in tr_by_uid[v])
        out["variants"][name] = {"leaked": leaked, "concord": concord, "d_uids": d_uids, "d_tr": d_tr}
    # exact-only leaked test items (for the near-only list)
    out["exact_leaked"] = out["variants"]["e"]["leaked"]
    # strict-clean flag: a training neighbour with J in [0.50, 0.80)
    strict = np.zeros(len(te), dtype=bool)
    for k, i in enumerate(te):
        u = int(uid[i])
        if u >= 0 and any(THR_LOW <= j < THR_MAIN and v in train_uids for v, j in corpus.adj.get(u, ())):
            strict[k] = True
    out["strict_neighbour"] = strict
    # components over train + test at 0.80 (quasi) and exact-only
    task_uids = {int(uid[i]) for i in list(tr) + list(te) if uid[i] >= 0}
    uf = UF()
    for u in task_uids:
        uf.find(u)
        for v, j in corpus.adj.get(u, ()):
            if j >= THR_MAIN and v in task_uids:
                uf.union(u, v)
    n_uniq = len(corpus.uniques)

    def comp_of(i, exact):
        u = int(uid[i])
        if u < 0:
            return n_uniq + int(i)  # empty text: own singleton
        return u if exact else uf.find(u)

    out["clu_q"] = np.array([comp_of(i, False) for i in te], dtype=np.int64)
    out["clu_e"] = np.array([comp_of(i, True) for i in te], dtype=np.int64)
    test_comps = set(out["clu_q"].tolist())
    train_comp = np.array([comp_of(i, False) for i in tr], dtype=np.int64)
    closed = sorted(int(i) for i, c in zip(tr, train_comp) if c in test_comps)
    out["variants"]["closed"] = {"d_tr": closed, "d_uids": {int(uid[i]) for i in closed if uid[i] >= 0}}
    cnt = collections.Counter(out["clu_q"].tolist())
    train_comps = set(train_comp.tolist())
    out["cluster_stats"] = {
        "n_test_clusters": len(cnt),
        "n_leaked_clusters": sum(1 for c in cnt if c in train_comps),
        "largest_cluster_test_share": max(cnt.values()) / len(te),
    }
    # user-union clusters (LABR)
    if users is not None:
        uf2 = UF()
        first_by_comp, first_by_user = {}, {}
        for i in list(tr) + list(te):
            uf2.find(i)
            c = comp_of(i, False)
            if c in first_by_comp:
                uf2.union(i, first_by_comp[c])
            else:
                first_by_comp[c] = i
            us = users[i]
            if us in first_by_user:
                uf2.union(i, first_by_user[us])
            else:
                first_by_user[us] = i
        out["clu_user"] = np.array([uf2.find(i) for i in te], dtype=np.int64)
        out["cluster_stats"]["n_user_union_clusters"] = len(set(out["clu_user"].tolist()))
        out["cluster_stats"]["largest_user_union_test_share"] = max(collections.Counter(out["clu_user"].tolist()).values()) / len(te)
    out["tr_by_uid"] = tr_by_uid
    out["train_uids"] = train_uids
    return out


# ---------------------------------------------------------------- matched random removal (section 4)
def train_groups(corpus, tr, ytr):
    """Copy groups of the training set: key -> list of item indices; plus (label, quintile, size) per group."""
    groups = collections.defaultdict(list)
    lab = {}
    for i, y in zip(tr, ytr):
        u = int(corpus.uid[i])
        key = u if u >= 0 else -1 - int(i)
        groups[key].append(int(i))
        lab[int(i)] = y
    wc_tr = corpus.wc[np.asarray(tr)]
    edges = np.unique(np.quantile(wc_tr, [0.2, 0.4, 0.6, 0.8]))
    info = {}
    for key, items in groups.items():
        c = collections.Counter(lab[i] for i in items)
        top = max(c.values())
        maj = min(l for l, v in c.items() if v == top)
        q = int(np.searchsorted(edges, corpus.wc[items[0]], side="right"))
        info[key] = (maj, q, len(items), len(c) > 1)
    return groups, info, len(edges) + 1


def size_class(s):
    return s if s <= 3 else 4


def make_pool(s_keys, groups, info):
    """Candidate copy groups outside the removal set, by cell (label, quintile, size class)."""
    s_keys = set(s_keys)
    pool = collections.defaultdict(list)
    for key in sorted(groups):
        if key not in s_keys:
            lab, q, s, _ = info[key]
            pool[(lab, q, size_class(s))].append(key)
    return pool


def draw_matched(s_keys, groups, info, n_q, rng, pool=None):
    """One matched random draw of copy groups outside the removal set (section 4). Returns (items, diag)."""
    s_keys = set(s_keys)
    if pool is None:
        pool = make_pool(s_keys, groups, info)
    used = set()

    def take_from(cell, n):
        lst = [k for k in pool.get(cell, []) if k not in used]
        if not lst or n <= 0:
            return []
        pick = rng.choice(len(lst), size=min(n, len(lst)), replace=False)
        got = [lst[p] for p in sorted(pick)]
        used.update(got)
        return got

    def neighbours(q):
        for d in range(1, n_q):
            for qq in (q - d, q + d):
                if 0 <= qq < n_q:
                    yield qq

    need = collections.Counter()
    big = []
    for key in s_keys:
        lab, q, s, _ = info[key]
        if s <= 3:
            need[(lab, q, s)] += 1
        else:
            big.append(key)
    s_items = sum(info[k][2] for k in s_keys)
    own_items = other_items = unfilled_items = 0
    selected = []
    for cell in sorted(need, key=str):
        n = need[cell]
        got = take_from(cell, n)
        selected += got
        own_items += len(got) * cell[2]
        rest = n - len(got)
        lab, q, s = cell
        for qq in neighbours(q):
            if rest <= 0:
                break
            g2 = take_from((lab, qq, s), rest)
            selected += g2
            other_items += len(g2) * s
            rest -= len(g2)
        unfilled_items += rest * s
    for key in sorted(big, key=lambda k: (-info[k][2], str(k))):
        lab, q, s, _ = info[key]
        chosen = None
        for qq in [q] + list(neighbours(q)):
            lst = [k for k in pool.get((lab, qq, 4), []) if k not in used]
            if lst:
                dist = np.array([abs(info[k][2] - s) for k in lst])
                ties = [lst[t] for t in np.flatnonzero(dist == dist.min())]
                chosen = ties[int(rng.randint(len(ties)))]
                if qq == q:
                    own_items += s
                else:
                    other_items += s
                break
        if chosen is None:
            unfilled_items += s
        else:
            used.add(chosen)
            selected.append(chosen)
    # adjust the total with singletons (same label and quintile where possible), tolerance 1 %
    tol = int(np.floor(0.01 * s_items))
    target = collections.Counter()
    for key in s_keys:
        lab, q, s, _ = info[key]
        target[(lab, q)] += s
    cur = collections.Counter()
    for key in selected:
        lab, q, s, _ = info[key]
        cur[(lab, q)] += s
    total = sum(info[k][2] for k in selected)
    adjusted = 0
    singles_pool = {}
    for (lab, q, sc), lst in pool.items():
        if sc == 1:
            singles_pool[(lab, q)] = lst
    single_iter = {}

    def next_single(c):
        if c not in single_iter:
            lst = singles_pool.get(c, [])
            perm = rng.permutation(len(lst)) if lst else []
            single_iter[c] = iter([lst[p] for p in perm])
        for k in single_iter[c]:
            if k not in used:
                return k
        return None

    while total < s_items - tol:
        cells = sorted(target, key=lambda c: (-(target[c] - cur[c]), str(c)))
        added = False
        for c in cells + sorted(singles_pool, key=str):
            k = next_single(c)
            if k is not None:
                used.add(k)
                selected.append(k)
                cur[c] += 1
                total += 1
                adjusted += 1
                added = True
                break
        if not added:
            break
    while total > s_items + tol:
        sel_singles = [k for k in selected if info[k][2] == 1]
        if not sel_singles:
            break
        surplus = {k: cur[(info[k][0], info[k][1])] - target[(info[k][0], info[k][1])] for k in sel_singles}
        best = max(surplus.values())
        cand = [k for k in sel_singles if surplus[k] == best]
        k = cand[int(rng.randint(len(cand)))]
        selected.remove(k)
        used.discard(k)
        cur[(info[k][0], info[k][1])] -= 1
        total -= 1
        adjusted -= 1
    items = sorted(i for k in selected for i in groups[k])
    diag = {"s_items": s_items, "removed": len(items), "own_cell_items": own_items,
            "other_cell_items": other_items, "unfilled_items": unfilled_items,
            "shortfall_share": (other_items + unfilled_items) / s_items if s_items else 0.0,
            "singleton_adjust": adjusted,
            "mixed_groups": sum(1 for k in selected if info[k][3]),
            "mixed_items": sum(info[k][2] for k in selected if info[k][3])}
    return items, diag


def mean_pairwise_jaccard(sets):
    vals = []
    for a, b in itertools.combinations(sets, 2):
        u = len(a | b)
        vals.append(len(a & b) / u if u else 1.0)
    return float(np.mean(vals)) if vals else None


# ---------------------------------------------------------------- incoherence (section 9)
def tmi(keys, labels, wcs, min_words=None):
    groups = collections.defaultdict(list)
    n = 0
    for k, y, w in zip(keys, labels, wcs):
        if min_words is not None and w < min_words:
            continue
        n += 1
        if k:
            groups[k].append(y)
    dup = [g for g in groups.values() if len(g) >= 2]
    inc = [g for g in dup if len(set(g)) > 1]
    flips = sum(len(g) - max(collections.Counter(g).values()) for g in dup)
    return {"N": n, "dup_groups": len(dup), "dup_items": sum(len(g) for g in dup),
            "incoherent_groups": len(inc), "incoherent_items": sum(len(g) for g in inc),
            "min_flips": flips, "TMI": flips / n if n else None}


def tmi_block(corpus, idx, labels):
    raw = [corpus.texts[i].strip() for i in idx]
    nrm = [corpus.norm[i] for i in idx]
    wcs = [int(corpus.wc[i]) for i in idx]
    return {"raw": tmi(raw, labels, wcs), "norm": tmi(nrm, labels, wcs),
            "raw_5words": tmi(raw, labels, wcs, 5), "norm_5words": tmi(nrm, labels, wcs, 5)}


def labr_user_book(corpus, labr):
    groups = collections.defaultdict(list)
    for i, (u, b) in enumerate(zip(labr["user"], labr["book"])):
        groups[(u, b)].append(i)
    out = collections.Counter()
    items = collections.Counter()
    for key, g in groups.items():
        if len(g) < 2:
            continue
        raws = {corpus.texts[i].strip() for i in g}
        uids = {int(corpus.uid[i]) for i in g}
        if len(raws) == 1:
            rel = "identical_raw"
        elif len(uids) == 1 and -1 not in uids:
            rel = "identical_norm"
        else:
            ul = sorted(uids)
            near = all((-1 not in (a, b)) and any(v == b and j >= THR_MAIN for v, j in corpus.adj.get(a, ()))
                       for a, b in itertools.combinations(ul, 2))
            rel = "near" if near else "different"
        same = len({labr["rating"][i] for i in g}) == 1
        tag = rel + ("|same_rating" if same else "|diff_rating")
        out[tag] += 1
        items[tag] += len(g)
    return {"groups": dict(out), "items": dict(items)}


# ---------------------------------------------------------------- reading sheet (section 10)
def reading_sheet(code, corpus, te, yte, task, rng):
    uid = corpus.uid
    q = task["variants"]["q80"]
    ex = task["exact_leaked"]
    tr_by_uid, train_uids = task["tr_by_uid"], task["train_uids"]
    rows = []
    for k, i in enumerate(te):
        if q["leaked"][k] and not ex[k]:
            u = int(uid[i])
            best = sorted(((j, v) for v, j in corpus.adj.get(u, ()) if j >= THR_MAIN and v in train_uids),
                          key=lambda x: (-x[0], x[1]))[0]
            rows.append({"type": "near", "J": best[0], "test_index": int(i), "train_index": min(tr_by_uid[best[1]]),
                         "test_label": str(yte[k])})
    exact_ks = [k for k in range(len(te)) if ex[k]]
    for k in sorted(rng.choice(len(exact_ks), size=min(N_EXACT_PAIRS, len(exact_ks)), replace=False)):
        kk = exact_ks[k]
        i = te[kk]
        cands = sorted(tr_by_uid[int(uid[i])])
        rows.append({"type": "exact", "J": 1.0, "test_index": int(i), "train_index": cands[int(rng.randint(len(cands)))],
                     "test_label": str(yte[kk])})
    decoys = []
    for k, i in enumerate(te):
        if q["leaked"][k]:
            continue
        u = int(uid[i])
        if u < 0:
            continue
        for v, j in corpus.adj.get(u, ()):
            if THR_LOW <= j < THR_MAIN and v in train_uids:
                decoys.append((k, v, j))
    decoys.sort(key=lambda x: (x[0], x[1]))
    picks = sorted(rng.choice(len(decoys), size=min(N_DECOYS, len(decoys)), replace=False)) if decoys else []
    for p in picks:
        k, v, j = decoys[p]
        rows.append({"type": "decoy", "J": j, "test_index": int(te[k]), "train_index": min(tr_by_uid[v]),
                     "test_label": str(yte[k])})
    order = rng.permutation(len(rows))
    sheet, key = [], []
    for n, p in enumerate(order, 1):
        r = rows[p]
        rid = "%s-%03d" % (code, n)
        sheet.append({"id": rid, "texte_1": corpus.texts[r["test_index"]], "texte_2": corpus.texts[r["train_index"]]})
        r2 = dict(r)
        r2["id"] = rid
        key.append(r2)
    return sheet, key


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    manifest = {"protocol": "protocole_principal.md v1 (kernel A)", "python": sys.version,
                "platform": platform.platform(), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                "files": {}, "repo_heads": {}}
    import sklearn
    import pandas
    manifest["versions"] = {"numpy": np.__version__, "sklearn": sklearn.__version__, "pandas": pandas.__version__}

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
    for name, repo in REPOS.items():
        manifest["repo_heads"][name] = repo_head(repo)
    log("fetched", len(files), "files")

    labr = load_labr(files)
    astd = load_astd(files)
    hard = load_hard(files)
    from sklearn.model_selection import train_test_split
    keep = [i for i, r in enumerate(hard["rating"]) if r != 3]
    hy = np.array([0 if hard["rating"][i] <= 2 else 1 for i in keep])
    trva, hte = train_test_split(np.array(keep), test_size=0.10, stratify=hy, random_state=HARD_SEED)
    yv = np.array([0 if hard["rating"][i] <= 2 else 1 for i in trva])
    htr, hva = train_test_split(trva, test_size=1.0 / 9.0, stratify=yv, random_state=HARD_SEED)

    corpora = {}
    for name, texts in (("ASTD", astd["text"]), ("LABR", labr["text"]), ("HARD", hard["text"])):
        ts = time.time()
        corpora[name] = Corpus(texts)
        corpora[name].edge_diag["seconds"] = round(time.time() - ts, 1)
        log("corpus", name, corpora[name].edge_diag)
    summary = {"edge_diag": {k: c.edge_diag for k, c in corpora.items()}, "tasks": {}}

    # incoherence rates (section 9)
    lc = corpora["LABR"]
    all_l = list(range(len(labr["text"])))
    bin_l = [i for i in all_l if labr["rating"][i] != 3]
    summary["tmi"] = {
        "LABR_5class": tmi_block(lc, all_l, [labr["rating"][i] for i in all_l]),
        "LABR_2class": tmi_block(lc, bin_l, [0 if labr["rating"][i] <= 2 else 1 for i in bin_l]),
        "ASTD_4class": tmi_block(corpora["ASTD"], list(range(len(astd["text"]))), astd["label"]),
        "HARD_2class": tmi_block(corpora["HARD"], keep, [0 if hard["rating"][i] <= 2 else 1 for i in keep]),
    }
    summary["labr_user_book"] = labr_user_book(lc, labr)
    log("tmi and user-book done")

    sheet_rng = np.random.RandomState(SEED_SHEET)
    sheets, keys = {}, []
    for code, bench, split in TASKS_A:
        ts = time.time()
        users = None
        if bench == "LABR":
            tr = read_index_file(files["labr/%s-train.txt" % split])
            te = read_index_file(files["labr/%s-test.txt" % split])
            rat = labr["rating"]
            lab = (lambda i: 0 if rat[i] <= 2 else 1) if split.startswith("2class") else (lambda i: rat[i])
            users = labr["user"]
        elif bench == "ASTD":
            tr = read_index_file(files["astd/%s-train.txt" % split])
            te = read_index_file(files["astd/%s-test.txt" % split])
            lab = lambda i: astd["label"][i]  # noqa: E731
        else:
            tr, te = [int(i) for i in htr], [int(i) for i in hte]
            lab = lambda i: 0 if hard["rating"][i] <= 2 else 1  # noqa: E731
        corpus = corpora[bench]
        ytr = [lab(i) for i in tr]
        yte = [lab(i) for i in te]
        task = build_task(corpus, tr, te, ytr, yte, users)
        groups, info, n_q = train_groups(corpus, tr, ytr)
        rep = {"n_train": len(tr), "n_test": len(te), "n_quintile_bins": n_q, "cluster_stats": task["cluster_stats"],
               "variants": {}}
        arrays = {"tr": np.array(tr, dtype=np.int64), "te": np.array(te, dtype=np.int64),
                  "y_tr": np.array([str(y) for y in ytr]), "y_te": np.array([str(y) for y in yte]),
                  "strict_neighbour": task["strict_neighbour"], "clu_q": task["clu_q"], "clu_e": task["clu_e"]}
        if "clu_user" in task:
            arrays["clu_user"] = task["clu_user"]
        uid = corpus.uid
        for vname, R in (("q80", R_MAIN), ("e", R_MAIN), ("closed", R_SENS), ("q60", R_SENS)):
            v = task["variants"][vname]
            s_keys = set(v["d_uids"])
            d_tr = v["d_tr"]
            assert sorted(i for k in s_keys for i in groups[k]) == d_tr, "removal set is not a union of copy groups"
            vr = {"d_tr_items": len(d_tr), "d_tr_groups": len(s_keys),
                  "d_tr_mixed_groups": sum(1 for k in s_keys if info[k][3]),
                  "d_tr_mixed_items": sum(info[k][2] for k in s_keys if info[k][3])}
            if "leaked" in v:
                lk = v["leaked"]
                vr.update({"k_leaked": int(lk.sum()), "f": float(lk.mean()),
                           "distinct_leaked_texts": len({int(uid[i]) for i, l in zip(te, lk) if l}),
                           "concord_counts": {str(c): int((v["concord"] == c).sum()) for c in (1, 2, 3)}})
                arrays["leaked_" + vname] = lk
                arrays["concord_" + vname] = v["concord"]
            draws, diags = [], []
            pool = make_pool(s_keys, groups, info)
            for r in range(1, R + 1):
                items, dg = draw_matched(s_keys, groups, info, n_q, np.random.RandomState(SEED_DRAW + r), pool)
                assert not (set(items) & set(d_tr)), "draw overlaps the removal set"
                draws.append(items)
                diags.append(dg)
            vr["draw_removed_mean"] = float(np.mean([d["removed"] for d in diags]))
            vr["draw_removed_minmax"] = [min(d["removed"] for d in diags), max(d["removed"] for d in diags)]
            vr["shortfall_share_mean"] = float(np.mean([d["shortfall_share"] for d in diags]))
            vr["shortfall_share_max"] = float(max(d["shortfall_share"] for d in diags))
            vr["unfilled_items_max"] = int(max(d["unfilled_items"] for d in diags))
            vr["singleton_adjust_mean"] = float(np.mean([d["singleton_adjust"] for d in diags]))
            vr["draw_mixed_groups_mean"] = float(np.mean([d["mixed_groups"] for d in diags]))
            vr["draw_mixed_items_mean"] = float(np.mean([d["mixed_items"] for d in diags]))
            vr["draw_overlap_mean_jaccard"] = mean_pairwise_jaccard([set(d) for d in draws])
            vr["shortfall_rule_exceeded"] = vr["shortfall_share_max"] > 0.10
            rep["variants"][vname] = vr
            arrays["D_" + vname] = np.array(d_tr, dtype=np.int64)
            arrays["draws_" + vname] = np.concatenate([np.array(d, dtype=np.int64) for d in draws]) if draws else np.zeros(0, np.int64)
            arrays["draws_off_" + vname] = np.cumsum([0] + [len(d) for d in draws]).astype(np.int64)
        np.savez_compressed(os.path.join(OUT, "ka_task_%s.npz" % code), **arrays)
        if code in SHEET_TASKS:
            sheet, key = reading_sheet(code, corpus, te, yte, task, sheet_rng)
            sheets[code] = sheet
            keys += key
            rep["sheet"] = dict(collections.Counter(k["type"] for k in key))
        rep["seconds"] = round(time.time() - ts, 1)
        summary["tasks"][code] = rep
        log(code, "f_q80", rep["variants"]["q80"].get("f"), "D_q80", rep["variants"]["q80"]["d_tr_items"],
            "shortfall_max", rep["variants"]["q80"]["shortfall_share_max"], rep["seconds"], "s")

    for code, sheet in sheets.items():
        with open(os.path.join(OUT, "sheet_%s.tsv" % code), "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, delimiter="\t", quoting=csv.QUOTE_MINIMAL)
            w.writerow(["id", "texte_1", "texte_2", "reponse"])
            for r in sheet:
                w.writerow([r["id"], r["texte_1"], r["texte_2"], ""])
    with open(os.path.join(OUT, "sheet_key.json"), "w", encoding="utf-8") as fh:
        json.dump(keys, fh, ensure_ascii=False, indent=1)
    manifest["seconds_total"] = round(time.time() - t0, 1)
    manifest["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(OUT, "ka_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=str)
    with open(os.path.join(OUT, "ka_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)
    log("done", manifest["seconds_total"], "s")


if __name__ == "__main__":
    main()
