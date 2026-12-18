# -*- coding: utf-8 -*-
"""Kernel B, transformer arm (protocole_principal.md v1): CAMeLBERT fits. GPU.

G0 definitions below are copied verbatim.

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


# ================================================================ kernel B, transformer arm (GPU)
# Implements protocole_principal.md v1, section 5 (secondary model, CAMeLBERT) and the operational details
# dated in ecarts.md (deviation 2). Everything above this line is copied verbatim from kaggle/k_g0/run.py.
# The removal set and the draws are read from kernel A's frozen outputs. VARIANT is written by
# make_kernel_b.py from the reading rule of section 10 (lecture/lecture_resultats.json).
import glob
import math
import random

MODEL = "CAMeL-Lab/bert-base-arabic-camelbert-mix"
REVISION = "9be352797bdf28a9ae21e2ae582aaaca7abdb22d"
SETTINGS = {"L5u": {"bench": "LABR", "split": "5class-unbalanced", "max_len": 256, "epochs": 2},
            "A4u": {"bench": "ASTD", "split": "4class-unbalanced", "max_len": 128, "epochs": 4}}
VARIANT = {'L5u': 'q80', 'A4u': 'q80'}
LR_TF = 2e-5
BATCH = 32
WARMUP = 0.06
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0
EVAL_BATCH = 128
RUNS = [("ded", 1), ("ale", 1), ("ded", 2), ("ale", 2), ("ded", 3), ("ale", 3)]  # seed = r - 1
DEVICE = "cuda"
DEADLINE_S = 11 * 3600
KA_DIR = None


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
    return lambda i: data["label"][i]


def train_eval(ids_tr, y_tr, ids_te, n_labels, epochs, seed, pad_id, device):
    import torch
    from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION, num_labels=n_labels).to(device)
    no_decay = ("bias", "LayerNorm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": WEIGHT_DECAY},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=LR_TF, betas=(0.9, 0.999), eps=1e-8)
    total = math.ceil(len(ids_tr) / BATCH) * epochs
    sched = get_linear_schedule_with_warmup(opt, math.ceil(WARMUP * total), total)
    amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    gen = torch.Generator().manual_seed(seed)
    y = torch.tensor(y_tr, dtype=torch.long)

    def batchify(seqs):
        n = max(len(s) for s in seqs)
        inp = torch.full((len(seqs), n), pad_id, dtype=torch.long)
        att = torch.zeros((len(seqs), n), dtype=torch.long)
        for k, s in enumerate(seqs):
            inp[k, :len(s)] = torch.tensor(s, dtype=torch.long)
            att[k, :len(s)] = 1
        return inp.to(device), att.to(device)

    model.train()
    losses = []
    step = 0
    for _ in range(epochs):
        perm = torch.randperm(len(ids_tr), generator=gen).tolist()
        for s in range(0, len(perm), BATCH):
            idx = perm[s:s + BATCH]
            inp, att = batchify([ids_tr[i] for i in idx])
            with torch.autocast(device_type="cuda" if amp else "cpu", dtype=torch.float16, enabled=amp):
                out = model(input_ids=inp, attention_mask=att, labels=y[idx].to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(out.loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % 50 == 0 or step == total:
                losses.append(float(out.loss.detach()))
    model.eval()
    order = np.argsort([len(s) for s in ids_te], kind="stable")
    pred = np.empty(len(ids_te), dtype=np.int16)
    with torch.no_grad():
        for s in range(0, len(order), EVAL_BATCH):
            idx = order[s:s + EVAL_BATCH]
            inp, att = batchify([ids_te[i] for i in idx])
            with torch.autocast(device_type="cuda" if amp else "cpu", dtype=torch.float16, enabled=amp):
                logits = model(input_ids=inp, attention_mask=att).logits
            pred[idx] = logits.argmax(-1).cpu().numpy().astype(np.int16)
    del model, opt
    torch.cuda.empty_cache()
    return pred, {"steps": total, "warmup_steps": math.ceil(WARMUP * total),
                  "loss_first": losses[:3], "loss_last": losses[-3:]}


def main_g():
    t0 = time.time()
    import torch
    import transformers
    from transformers import AutoTokenizer

    assert isinstance(VARIANT, dict), "VARIANT must be written by make_kernel_b.py after the reading"
    ka_dir = find_ka_dir()
    with open(os.path.join(ka_dir, "ka_manifest.json"), encoding="utf-8") as fh:
        ka_man = json.load(fh)
    device = DEVICE
    assert device != "cuda" or torch.cuda.is_available(), "no GPU in this session"
    manifest = {"protocol": "protocole_principal.md v1 (kernel B, transformer arm), ecart 2", "variant": VARIANT,
                "model": MODEL, "revision": REVISION, "python": sys.version, "platform": platform.platform(),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none", "versions": {"torch": torch.__version__,
                                                                   "transformers": transformers.__version__,
                                                                   "numpy": np.__version__},
                "started": time.strftime("%Y-%m-%d %H:%M:%S"), "files": {}}
    files = {}
    for k, meta in ka_man["files"].items():
        if not (k.startswith("labr/") or k.startswith("astd/")):
            continue
        b = fetch(meta["url"])
        assert hashlib.sha256(b).hexdigest() == meta["sha256"], "source file changed since kernel A: %s" % k
        files[k] = b
        manifest["files"][k] = meta["sha256"]
    data = {"LABR": load_labr(files), "ASTD": load_astd(files)}
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    for code in ("L5u", "A4u"):
        st = SETTINGS[code]
        v = VARIANT[code]
        z = np.load(os.path.join(ka_dir, "ka_task_%s.npz" % code))
        tr = [int(i) for i in z["tr"]]
        te = [int(i) for i in z["te"]]
        labf = task_labels(st["bench"], st["split"], data[st["bench"]])
        ytr = [str(labf(i)) for i in tr]
        yte = [str(labf(i)) for i in te]
        assert ytr == z["y_tr"].tolist() and yte == z["y_te"].tolist()
        classes = sorted(set(ytr) | set(yte))
        cidx = {c: k for k, c in enumerate(classes)}
        texts = data[st["bench"]]["text"]
        ids_tr_all = tok([texts[i] for i in tr], truncation=True, max_length=st["max_len"])["input_ids"]
        ids_te = tok([texts[i] for i in te], truncation=True, max_length=st["max_len"])["input_ids"]
        off = z["draws_off_" + v]
        dr = z["draws_" + v]
        removal = {"ded": set(z["D_" + v].tolist())}
        preds = {"ded": np.full((3, len(te)), -1, dtype=np.int16), "ale": np.full((3, len(te)), -1, dtype=np.int16)}
        rep = {"code": code, "variant": v, "runs": [], "not_run": [],
               "truncated_train_share": float(np.mean([len(s) >= st["max_len"] for s in ids_tr_all])),
               "truncated_test_share": float(np.mean([len(s) >= st["max_len"] for s in ids_te]))}
        for cond, r in RUNS:
            if time.time() - t0 > DEADLINE_S:
                rep["not_run"].append([cond, r])
                continue
            rm = removal["ded"] if cond == "ded" else set(dr[off[r - 1]:off[r]].tolist())
            keep = [k for k, i in enumerate(tr) if i not in rm]
            ts = time.time()
            pred, info = train_eval([ids_tr_all[k] for k in keep], [cidx[ytr[k]] for k in keep], ids_te,
                                    len(classes), st["epochs"], r - 1, tok.pad_token_id, device)
            preds[cond][r - 1] = pred
            info.update({"condition": cond, "r": r, "seed": r - 1, "n_train": len(keep),
                         "seconds": round(time.time() - ts, 1)})
            rep["runs"].append(info)
            np.savez_compressed(os.path.join(OUT, "kbg_pred_%s.npz" % code), classes=np.array(classes),
                                te=np.array(te, dtype=np.int64), ded=preds["ded"], ale=preds["ale"])
            with open(os.path.join(OUT, "kbg_task_%s.json" % code), "w", encoding="utf-8") as fh:
                json.dump(rep, fh, ensure_ascii=False, indent=1)
            log(code, cond, r, "n_train", len(keep), info["seconds"], "s")
    manifest["seconds_total"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT, "kbg_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)
    log("done", manifest["seconds_total"], "s")


if __name__ == "__main__":
    main_g()
