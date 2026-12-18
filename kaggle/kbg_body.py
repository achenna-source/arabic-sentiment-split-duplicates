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
VARIANT = "__VARIANT__"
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
