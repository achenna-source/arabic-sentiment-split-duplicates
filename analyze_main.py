# -*- coding: utf-8 -*-
"""Main analysis of protocole_principal.md v1 (sections 6 to 10), with the operational details of ecarts.md.

Committed before kernel B is launched. Two steps:

  python analyze_main.py lecture
      reads the author's filled sheet (lecture/feuille_lecture.xlsx) and the key (results/ka/sheet_key.json),
      applies the rule of section 10 and writes lecture/lecture_resultats.json.

  python analyze_main.py principal
      reads kernel A (results/ka), kernel B (results/kb), the transformer arm if present (results/kbg) and the
      reading decision, and writes results/analyse/analyse_principale.json and rapport_principal.md.
"""
import argparse
import collections
import glob
import json
import os
import sys

import numpy as np

PRIMARY = ["L5u", "L5b", "L2b", "A4u"]
SECONDARY = ["L2u", "A4b", "Hb"]
BENCH = {"L5u": "LABR", "L2u": "LABR", "L5b": "LABR", "L2b": "LABR", "A4u": "ASTD", "A4b": "ASTD", "Hb": "HARD"}
SHEET_BENCH = {"L5u": "LABR", "A4u": "ASTD"}
B = 2000
SEED_BOOT = 20261219
ALPHA = 0.05
NOTABLE = 0.5
EQ_MARGIN = 0.5
PRECISION_MIN = 0.80
ANSWERS = {"oui": "oui", "non": "non", "douteux": "douteux"}


def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


# ---------------------------------------------------------------- step 1: reading
def read_sheet(path):
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True, data_only=True)
    out, problems = {}, []
    for ws in wb.worksheets:
        if ws.title == "Consignes":
            continue
        for row in list(ws.iter_rows(values_only=True))[1:]:
            if not row or row[0] is None:
                continue
            rid = str(row[0]).strip()
            ans = (str(row[3]).strip().lower() if len(row) > 3 and row[3] is not None else "")
            if ans not in ANSWERS:
                problems.append((rid, ans))
                continue
            out[rid] = ANSWERS[ans]
    return out, problems


def lecture(args):
    answers, problems = read_sheet(args.sheet)
    if problems:
        sys.exit("unanswered or invalid rows (%d), e.g. %r" % (len(problems), problems[:5]))
    with open(args.key, encoding="utf-8") as fh:
        key = json.load(fh)
    assert set(answers) == {k["id"] for k in key}, "sheet ids and key ids differ"
    res = {"sheet": os.path.basename(args.sheet), "n_rows": len(answers), "benches": {}}
    for code, bench in SHEET_BENCH.items():
        rows = [k for k in key if k["id"].startswith(code + "-")]
        block = {}
        for typ in ("near", "exact", "decoy"):
            rr = [k for k in rows if k["type"] == typ]
            c = collections.Counter(answers[k["id"]] for k in rr)
            n, yes = len(rr), c.get("oui", 0)
            block[typ] = {"n": n, "oui": yes, "non": c.get("non", 0), "douteux": c.get("douteux", 0),
                          "rate_oui": yes / n if n else None, "wilson95": wilson(yes, n)}
        prec = block["near"]["rate_oui"]
        main = "q80" if (prec is not None and prec >= PRECISION_MIN) else "e"
        block["precision_near"] = prec
        block["main_variant"] = main
        block["non_testable"] = bool(bench == "ASTD" and main == "e")
        res["benches"][bench] = block
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    for bench, b in res["benches"].items():
        print(bench, "precision near %.3f" % b["precision_near"], b["near"]["wilson95"], "decoys oui",
              b["decoy"]["oui"], "/", b["decoy"]["n"], "exact oui", b["exact"]["oui"], "/", b["exact"]["n"],
              "->", b["main_variant"], "(non testable)" if b["non_testable"] else "")
    print("written", args.out)


# ---------------------------------------------------------------- bootstrap machinery
_BOOT = {}


def boot_weights(clusters, R):
    """Two-level bootstrap weights: test clusters with replacement, then the R draws with replacement.

    The random sequence is fixed: for b in 0..B-1, first the G cluster indices, then the R draw indices."""
    key = (clusters.tobytes(), R)
    if key not in _BOOT:
        uniq, inv = np.unique(clusters, return_inverse=True)
        g = len(uniq)
        rng = np.random.RandomState(SEED_BOOT)
        w = np.empty((B, g), dtype=np.float32)
        m = np.empty((B, R), dtype=np.float32)
        for b in range(B):
            w[b] = np.bincount(rng.randint(0, g, g), minlength=g)
            m[b] = np.bincount(rng.randint(0, R, R), minlength=R)
        _BOOT[key] = (inv, g, w, m)
    return _BOOT[key]


def cluster_sums(values, mask, inv, g):
    """values: (C, n) -> (C, g) sums over masked items of each cluster; also the masked cluster sizes."""
    v = values[:, mask].astype(np.float64)
    idx = inv[mask]
    s = np.zeros((values.shape[0], g))
    for c in range(values.shape[0]):
        s[c] = np.bincount(idx, weights=v[c], minlength=g)
    return s, np.bincount(idx, minlength=g).astype(np.float64)


def acc_star(ok, mask, inv, g, w):
    s, n = cluster_sums(ok, mask, inv, g)
    den = w @ n
    with np.errstate(invalid="ignore", divide="ignore"):
        return (w @ s.T) / den[:, None]


def e_star(ok, mask, inv, g, w, m):
    a = acc_star(ok, mask, inv, g, w)
    return 100.0 * ((a[:, 1:] * m).sum(1) / m.shape[1] - a[:, 0])


def pct(x, q):
    x = x[np.isfinite(x)]
    return [float(v) for v in np.percentile(x, q)] if len(x) else [None] * len(q)


def point_e(ok, mask):
    if not mask.any():
        return None
    a = ok[:, mask].mean(1)
    return float(100.0 * (a[1:].mean() - a[0]))


def macro_f1(y, p, labels):
    f = []
    for k in labels:
        tp = np.sum((p == k) & (y == k))
        den = np.sum(p == k) + np.sum(y == k)
        if den > 0:
            f.append(2.0 * tp / den)
    return float(np.mean(f)) if f else None


def f1_star(y, preds, inv, g, w, m, labels):
    """Bootstrap of E on macro F1 (points), same weights as accuracy."""
    allm = np.ones(len(y), dtype=bool)
    tp, pp = [], []
    for k in labels:
        tp.append(cluster_sums((preds == k) & (y == k)[None, :], allm, inv, g)[0])
        pp.append(cluster_sums(preds == k, allm, inv, g)[0])
    tt = [cluster_sums((y == k)[None, :], allm, inv, g)[0][0] for k in labels]
    f = []
    for k in range(len(labels)):
        num = 2.0 * (w @ tp[k].T)
        den = (w @ pp[k].T) + (w @ tt[k])[:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            f.append(np.where(den > 0, num / den, np.nan))
    fm = np.nanmean(np.stack(f), axis=0)
    return 100.0 * ((fm[:, 1:] * m).sum(1) / m.shape[1] - fm[:, 0])


def analyse_block(y, preds, masks, clusters, with_f1=True):
    """preds: (R+1, n) with row 0 = dedup, rows 1..R = matched random draws."""
    complete = (preds >= 0).all(1)
    assert complete[0], "dedup fit missing"
    preds = preds[complete]
    r = preds.shape[0] - 1
    ok = (preds == y[None, :]).astype(np.float64)
    inv, g, w, m = boot_weights(clusters, r)
    full = np.ones(len(y), dtype=bool)
    es = e_star(ok, full, inv, g, w, m)
    corr = ok.sum(1)
    out = {"R_used": int(r), "R_missing": int((~complete).sum()),
           "a_ded": float(ok[0].mean()), "a_ale_mean": float(ok[1:].mean()),
           "a_ale_minmax": [float(ok[1:].mean(1).min()), float(ok[1:].mean(1).max())],
           "E": point_e(ok, full), "E_ci95": pct(es, [2.5, 97.5]),
           "p_boot": float((1 + np.sum(es <= 0)) / (B + 1)),
           "p_rank": float((1 + np.sum(corr[1:] <= corr[0])) / (r + 1)),
           "n_ale_at_or_below_ded": int(np.sum(corr[1:] <= corr[0]))}
    out["p"] = max(out["p_boot"], out["p_rank"])
    stars = {}
    for name, mk in masks.items():
        if mk is None or not mk.any():
            out[name] = {"n": 0, "E": None}
            continue
        st = e_star(ok, mk, inv, g, w, m)
        stars[name] = st
        out[name] = {"n": int(mk.sum()), "E": point_e(ok, mk), "ci95": pct(st, [2.5, 97.5]),
                     "ci90": pct(st, [5, 95])}
    if "leak" in stars and "clean" in stars:
        d = stars["leak"] - stars["clean"]
        out["leak_minus_clean"] = {"E": None if out["leak"]["E"] is None else out["leak"]["E"] - out["clean"]["E"],
                                   "ci95": pct(d, [2.5, 97.5]),
                                   "p_boot": float((1 + np.sum(d[np.isfinite(d)] <= 0)) / (B + 1))}
    if with_f1:
        labels = sorted(set(y.tolist()))
        f = [macro_f1(y, p, labels) for p in preds]
        fs = f1_star(y, preds, inv, g, w, m, labels)
        out["macro_f1_ded"] = f[0]
        out["macro_f1_ale_mean"] = float(np.mean(f[1:]))
        out["E_f1"] = float(100.0 * (np.mean(f[1:]) - f[0]))
        out["E_f1_ci95"] = pct(fs, [2.5, 97.5])
    return out


def holm(pvals):
    """pvals: {task: p}. Returns {task: (rejected, step, threshold)} with Holm's step-down at ALPHA."""
    order = sorted(pvals, key=lambda t: (pvals[t], t))
    m = len(order)
    out, stop = {}, False
    for k, t in enumerate(order, 1):
        thr = ALPHA / (m - k + 1)
        rej = (not stop) and pvals[t] <= thr
        if not rej:
            stop = True
        out[t] = {"rejected": bool(rej), "step": k, "threshold": thr}
    return out


# ---------------------------------------------------------------- step 2: main analysis
def fmt(x, d=2):
    if x is None:
        return "n.d."
    return ("%.*f" % (d, x)).replace(".", ",")


def ci(c, d=2):
    return "[%s ; %s]" % (fmt(c[0], d), fmt(c[1], d)) if c and c[0] is not None else "n.d."


def load_task(code, ka, kb):
    za = np.load(os.path.join(ka, "ka_task_%s.npz" % code))
    pb = os.path.join(kb, "kb_pred_%s.npz" % code)
    if not os.path.exists(pb):
        return None
    zb = np.load(pb)
    assert np.array_equal(za["te"], zb["te"]), "test order differs between kernels A and B"
    classes = zb["classes"].tolist()
    cidx = {c: k for k, c in enumerate(classes)}
    y = np.array([cidx[s] for s in za["y_te"].tolist()], dtype=np.int16)
    with open(os.path.join(kb, "kb_task_%s.json" % code), encoding="utf-8") as fh:
        rep = json.load(fh)
    return za, zb, y, rep


def principal(args):
    with open(args.lecture, encoding="utf-8") as fh:
        lec = json.load(fh)
    main_var = {"LABR": lec["benches"]["LABR"]["main_variant"], "ASTD": lec["benches"]["ASTD"]["main_variant"],
                "HARD": "q80"}
    a4u_nt = lec["benches"]["ASTD"]["non_testable"]
    with open(os.path.join(args.ka, "ka_summary.json"), encoding="utf-8") as fh:
        ka_sum = json.load(fh)
    g0 = None
    if os.path.exists(args.g0):
        with open(args.g0, encoding="utf-8") as fh:
            g0 = json.load(fh)["tasks"]
    res = {"reading": lec, "main_variant": main_var, "tasks": {}, "missing_tasks": []}
    for code in PRIMARY + SECONDARY:
        t = load_task(code, args.ka, args.kb)
        if t is None:
            res["missing_tasks"].append(code)
            continue
        za, zb, y, rep = t
        bench = BENCH[code]
        mv = main_var[bench]
        tr = {"bench": bench, "main_variant": mv, "n_test": int(len(y)), "kernel_b": {
            "checks": rep["checks"], "not_run": rep["not_run"], "fits": rep["fits"]},
            "descriptives": rep["descriptives"], "models": {}}
        clu = za["clu_q"]
        strict = za["strict_neighbour"]
        for kind in ("svm", "lr"):
            for v in ("q80", "e", "closed", "q60"):
                name = "%s_%s" % (kind, v)
                if name not in zb.files:
                    continue
                lk = za["leaked_" + ("q80" if v == "closed" else v)]
                conc = za["concord_" + ("q80" if v == "closed" else v)]
                strict_clean = ~lk & ~strict & ~za["leaked_q80"] & ~za["leaked_q60"] if v != "q60" else ~lk & ~strict
                masks = {"leak": lk, "clean": ~lk, "clean_strict": strict_clean,
                         "concordant": conc == 1, "mixed": conc == 2, "discordant": conc == 3}
                blk = analyse_block(y, zb[name], masks, clu)
                blk["f"] = float(lk.mean())
                tr["models"][name] = blk
                if kind == "svm" and v == mv and "clu_user" in za.files:
                    tr["models"][name]["user_bootstrap"] = {
                        k: analyse_block(y, zb[name], {}, za["clu_user"], with_f1=False)[k]
                        for k in ("E_ci95", "p_boot")}
            cname = "%s_complet" % kind
            if cname in zb.files:
                p = zb[cname][0]
                ok = p == y
                comp = {}
                for v in ("q80", "e"):
                    lk = za["leaked_" + v]
                    a_all, a_clean = float(ok.mean()), float(ok[~lk].mean())
                    comp[v] = {"a_all": a_all, "a_clean": a_clean, "a_leak": float(ok[lk].mean()) if lk.any() else None,
                               "test_only_gap": 100.0 * (a_all - a_clean),
                               "ceiling_C": 100.0 * float(lk.mean()) * (1 - a_clean)}
                    main_name = "%s_%s" % (kind, v)
                    if main_name in tr["models"]:
                        e = tr["models"][main_name]["E"]
                        comp[v]["training_size_effect"] = 100.0 * (a_all - tr["models"][main_name]["a_ale_mean"])
                        comp[v]["E_over_C"] = e / comp[v]["ceiling_C"] if comp[v]["ceiling_C"] > 0 else None
                comp["macro_f1"] = macro_f1(y, p, sorted(set(y.tolist())))
                tr["models"][cname] = comp
        if g0 and "svm_complet" in tr["models"]:
            g0k = g0.get("H2" if code == "Hb" else code, {})
            if "a_clean" in g0k:
                tr["g0_check_a_clean_diff_points"] = 100.0 * (tr["models"]["svm_complet"]["q80"]["a_clean"] - g0k["a_clean"])
        prof = rep["descriptives"].get("removal_" + mv, {})
        if "distinct_texts_random_minus_dedup" in prof:
            tr["deviation1_conservative_holds"] = bool(prof["distinct_texts_random_minus_dedup"] > 0)
        res["tasks"][code] = tr

    # transformer arm
    res["transformer"] = {}
    for code in ("L5u", "A4u"):
        pg = os.path.join(args.kbg, "kbg_pred_%s.npz" % code)
        if not os.path.exists(pg) or code not in res["tasks"]:
            continue
        zg = np.load(pg)
        za = np.load(os.path.join(args.ka, "ka_task_%s.npz" % code))
        cidx = {c: k for k, c in enumerate(zg["classes"].tolist())}
        y = np.array([cidx[s] for s in za["y_te"].tolist()], dtype=np.int16)
        v = main_var[BENCH[code]]
        lk = za["leaked_" + v]
        ded = [p for p in zg["ded"] if (p >= 0).all()]
        ale = [p for p in zg["ale"] if (p >= 0).all()]
        if not ded or not ale:
            continue
        a_d = [float(np.mean(p == y)) for p in ded]
        a_a = [float(np.mean(p == y)) for p in ale]
        e = 100.0 * (np.mean(a_a) - np.mean(a_d))
        rng = 100.0 * (max(a_d) - min(a_d))
        res["transformer"][code] = {
            "variant": v, "a_ded_seeds": a_d, "a_ale": a_a, "E": float(e), "ded_seed_range": float(rng),
            "robust_to_model": bool(e > rng and len(a_d) == 3), "sign_agrees_with_svm":
                bool(np.sign(e) == np.sign(res["tasks"][code]["models"]["svm_%s" % v]["E"])),
            "E_leak": float(100.0 * (np.mean([np.mean(p[lk] == y[lk]) for p in ale]) - np.mean([np.mean(p[lk] == y[lk]) for p in ded]))) if lk.any() else None,
            "E_clean": float(100.0 * (np.mean([np.mean(p[~lk] == y[~lk]) for p in ale]) - np.mean([np.mean(p[~lk] == y[~lk]) for p in ded]))),
        }

    # H1 with Holm over the primary tasks (LinearSVC, main variant)
    pv = {}
    for code in PRIMARY:
        if code not in res["tasks"]:
            pv[code] = 1.0
            continue
        if code == "A4u" and a4u_nt:
            pv[code] = 1.0
            continue
        pv[code] = res["tasks"][code]["models"]["svm_%s" % res["tasks"][code]["main_variant"]]["p"]
    hl = holm(pv)
    h1 = {}
    for code in PRIMARY:
        blk = res["tasks"].get(code, {}).get("models", {}).get("svm_%s" % main_var[BENCH[code]], {})
        e = blk.get("E")
        h1[code] = {"p": pv[code], "holm": hl[code], "supported": hl[code]["rejected"],
                    "non_testable": bool(code == "A4u" and a4u_nt), "missing": code not in res["tasks"],
                    "E": e, "E_ci95": blk.get("E_ci95"),
                    "notable": bool(e is not None and e >= NOTABLE and not (code == "A4u" and a4u_nt))}
    res["H1"] = h1
    s = {c for c in PRIMARY if h1[c]["supported"]}
    if "L5u" in s and "A4u" in s:
        outcome = "L5u et A4u soutenues : gonflement dans les deux découpages officiels"
    elif "L5u" in s:
        outcome = "L5u seule : gonflement établi pour LABR ; ASTD non concluant (borne haute U de A4u)"
    elif "A4u" in s:
        outcome = "A4u seule : gonflement établi pour ASTD ; LABR non concluant (issue inattendue, à examiner)"
    elif s & {"L5b", "L2b"}:
        outcome = "L5b ou L2b soutenue sans L5u : effet rapporté pour cette tâche seulement, signalé comme inattendu"
    else:
        outcome = "Aucune : l'intervalle à 95 % exclut un gonflement supérieur à U points, tâche par tâche"
    res["outcome"] = outcome
    res["bench_conclusions"] = {
        "LABR": {"inflates": "L5u" in s, "scope": sorted(c for c in s if BENCH[c] == "LABR")},
        "ASTD": {"inflates": "A4u" in s, "non_testable": a4u_nt},
    }
    # H2 (decisive on L5u only) and H3 (descriptive)
    res["H2"], res["H3"] = {}, {}
    for code, tr in res["tasks"].items():
        blk = tr["models"].get("svm_%s" % tr["main_variant"])
        if not blk:
            continue
        lmc = blk.get("leak_minus_clean", {})
        c90 = blk["clean"].get("ci90") if blk["clean"].get("n") else None
        eq = bool(c90 and c90[0] is not None and c90[0] >= -EQ_MARGIN and c90[1] <= EQ_MARGIN)
        res["H2"][code] = {"decisive": code == "L5u", "leak_minus_clean": lmc, "E_clean": blk["clean"].get("E"),
                           "E_clean_ci90": c90, "E_clean_equivalent_to_0": eq,
                           "supported": bool(lmc.get("p_boot", 1) <= ALPHA and eq)}
        ec, ed = blk["concordant"].get("E"), blk["discordant"].get("E")
        res["H3"][code] = {"E_concordant": ec, "E_mixed": blk["mixed"].get("E"), "E_discordant": ed,
                           "n": [blk["concordant"]["n"], blk["mixed"]["n"], blk["discordant"]["n"]],
                           "pattern_as_expected": bool(ec is not None and ec > 0 and (ed is None or ed <= 0))}
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "analyse_principale.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    write_report(res, ka_sum, os.path.join(args.out, "rapport_principal.md"))
    print(outcome)
    print("written", args.out)


def write_report(res, ka_sum, path):
    L = ["# Analyse principale (produite par analyze_main.py)", ""]
    L.append("Variante principale par banc après la lecture : LABR %s, ASTD %s%s, HARD q80." % (
        res["main_variant"]["LABR"], res["main_variant"]["ASTD"],
        " (A4u non testable)" if res["bench_conclusions"]["ASTD"]["non_testable"] else ""))
    L += ["", "## H1, LinearSVC, variante principale", "",
          "| Tâche | f | E (points) | IC 95 % | p_boot | p_rang | p | Holm (étape, seuil) | Soutenue | Notable |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for code in PRIMARY:
        h = res["H1"][code]
        tr = res["tasks"].get(code)
        blk = tr["models"]["svm_%s" % tr["main_variant"]] if tr else {}
        L.append("| %s | %s | %s | %s | %s | %s | %s | %d, %s | %s | %s |" % (
            code, fmt(blk.get("f"), 4), fmt(h["E"]), ci(h["E_ci95"]), fmt(blk.get("p_boot"), 4),
            fmt(blk.get("p_rank"), 4), fmt(h["p"], 4), h["holm"]["step"], fmt(h["holm"]["threshold"], 4),
            "non testable" if h["non_testable"] else ("oui" if h["supported"] else "non"),
            "sans objet" if h["non_testable"] else ("oui" if h["notable"] else "non")))
    L += ["", "Issue : " + res["outcome"], "", "## Toutes les tâches et variantes", "",
          "| Tâche | Modèle | R | E | IC 95 % | E_leak | E_clean | E_clean strict | E (F1 macro) | p |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for code, tr in res["tasks"].items():
        for name, blk in tr["models"].items():
            if name.endswith("complet"):
                continue
            L.append("| %s | %s | %d | %s | %s | %s | %s | %s | %s | %s |" % (
                code, name, blk["R_used"], fmt(blk["E"]), ci(blk["E_ci95"]), fmt(blk["leak"].get("E")),
                fmt(blk["clean"].get("E")), fmt(blk["clean_strict"].get("E")), fmt(blk.get("E_f1")), fmt(blk["p"], 4)))
    L += ["", "## Descriptifs sous COMPLET (LinearSVC, q80)", "",
          "| Tâche | a_all | a_clean | écart test seul | plafond C | effet de taille | E / C |", "|---|---|---|---|---|---|---|"]
    for code, tr in res["tasks"].items():
        c = tr["models"].get("svm_complet", {}).get("q80")
        if c:
            L.append("| %s | %s | %s | %s | %s | %s | %s |" % (
                code, fmt(c["a_all"], 4), fmt(c["a_clean"], 4), fmt(c["test_only_gap"]), fmt(c["ceiling_C"]),
                fmt(c.get("training_size_effect")), fmt(c.get("E_over_C"))))
    L += ["", "## H2 et H3", ""]
    for code, h in res["H2"].items():
        L.append("- %s : E_leak - E_clean = %s %s ; E_clean IC 90 %% %s ; H2 %s%s. H3 : concordants %s, mixtes %s, discordants %s (n = %s)." % (
            code, fmt(h["leak_minus_clean"].get("E")), ci(h["leak_minus_clean"].get("ci95")), ci(h["E_clean_ci90"]),
            "soutenue" if h["supported"] else "non soutenue", " (décisive)" if h["decisive"] else " (descriptive)",
            fmt(res["H3"][code]["E_concordant"]), fmt(res["H3"][code]["E_mixed"]), fmt(res["H3"][code]["E_discordant"]),
            res["H3"][code]["n"]))
    if res["transformer"]:
        L += ["", "## Transformeur", ""]
        for code, t in res["transformer"].items():
            L.append("- %s (%s) : E = %s points, étendue des graines DÉD = %s, robuste au modèle : %s, même signe que le SVM : %s." % (
                code, t["variant"], fmt(t["E"]), fmt(t["ded_seed_range"]), "oui" if t["robust_to_model"] else "non",
                "oui" if t["sign_agrees_with_svm"] else "non"))
    L += ["", "## Contrôles", ""]
    for code, tr in res["tasks"].items():
        ch = tr["kernel_b"]["checks"]
        L.append("- %s : structures du noyau A recalculées à l'identique : %s ; voie rapide SVM %s, LR %s ; écart à G0 sur a_clean : %s point ; argument de l'écart 1 tenu : %s ; non lancés : %s." % (
            code, ch.get("kernel_a_recomputed"),
            all(c["same_matrices"] for c in ch.get("fast_path_svm", [])),
            all(c["same_matrices"] for c in ch.get("fast_path_lr", [])),
            fmt(tr.get("g0_check_a_clean_diff_points")), tr.get("deviation1_conservative_holds"), tr["kernel_b"]["not_run"] or "aucun"))
    if res["missing_tasks"]:
        L.append("- Tâches sans sortie du noyau B : %s." % ", ".join(res["missing_tasks"]))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("lecture")
    a.add_argument("--sheet", default=os.path.join("lecture", "feuille_lecture.xlsx"))
    a.add_argument("--key", default=os.path.join("results", "ka", "sheet_key.json"))
    a.add_argument("--out", default=os.path.join("lecture", "lecture_resultats.json"))
    p = sub.add_parser("principal")
    p.add_argument("--ka", default=os.path.join("results", "ka"))
    p.add_argument("--kb", default=os.path.join("results", "kb"))
    p.add_argument("--kbg", default=os.path.join("results", "kbg"))
    p.add_argument("--g0", default=os.path.join("results", "g0", "g0_results.json"))
    p.add_argument("--lecture", default=os.path.join("lecture", "lecture_resultats.json"))
    p.add_argument("--out", default=os.path.join("results", "analyse"))
    args = ap.parse_args()
    lecture(args) if args.cmd == "lecture" else principal(args)


if __name__ == "__main__":
    main()
