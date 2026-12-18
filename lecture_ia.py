# -*- coding: utf-8 -*-
"""Blind reading by two independent AI readers (deviation 3, ecarts.md).

export : writes one plain-text file per bench and per reader, with only the pair id and the two texts.
         Reader A: the sheet order. Reader B: another order (seed 20261221) and the two texts swapped.
         The key (results/ka/sheet_key.json) is never read here.
merge  : checks the answer files (every id once, oui/non/douteux), copies them to lecture/lecteurs/,
         and writes the answers of reader A into the "reponse" column of lecture/feuille_lecture.xlsx.
accord : after the 0.80 rule has been applied to reader A, joins both readers with the key and reports
         agreement, Cohen's kappa (oui against non or douteux) and the precision under reader B and under
         the conservative combination (oui only if both readers say oui). Descriptive only.

Usage:
  python lecture_ia.py export OUT_DIR
  python lecture_ia.py merge ANSWER_DIR
  python lecture_ia.py accord
"""
import collections
import csv
import json
import os
import random
import shutil
import sys

SHEETS = {"LABR": "L5u", "ASTD": "A4u"}
KIND = {"LABR": "critiques de livres en arabe (site Goodreads)", "ASTD": "tweets en arabe"}
SEED_B = 20261221
VALID = ("oui", "non", "douteux")
SHEET_XLSX = os.path.join("lecture", "feuille_lecture.xlsx")
READERS_DIR = os.path.join("lecture", "lecteurs")

CONSIGNES = [
    "Lecture en aveugle des paires de textes.",
    "",
    "Pour chaque paire, une seule question : les deux textes sont-ils le même texte, à des retouches près ?",
    "Répondre par : oui, non ou douteux.",
    "",
    "« À des retouches près » : mêmes phrases, avec au plus des ajouts, suppressions ou changements mineurs",
    "(ponctuation, émojis, un mot ajouté ou retiré, une faute corrigée, un hashtag ou une mention en plus).",
    "Deux textes différents qui disent la même chose avec d'autres mots : non.",
    "En cas d'hésitation réelle : douteux (compté comme « non » dans l'analyse).",
    "",
    "Ne pas chercher à deviner l'étiquette ni la source : elles sont masquées exprès.",
]


def sheet_rows(code):
    path = os.path.join("results", "ka", "sheet_%s.tsv" % code)
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh, delimiter="\t"))
    assert rows[0][:3] == ["id", "texte_1", "texte_2"], rows[0]
    return [(r[0], r[1], r[2]) for r in rows[1:]]


def write_reader_file(path, bench, pairs):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("BANC %s : %s. %d paires.\n\n" % (bench, KIND[bench], len(pairs)))
        fh.write("\n".join(CONSIGNES) + "\n\n")
        for pid, t1, t2 in pairs:
            fh.write("===== PAIRE %s =====\n" % pid)
            fh.write("[texte 1]\n%s\n" % t1.strip())
            fh.write("[texte 2]\n%s\n\n" % t2.strip())
        fh.write("===== FIN =====\n")


def export(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(SEED_B)
    for bench, code in SHEETS.items():
        rows = sheet_rows(code)
        write_reader_file(os.path.join(out_dir, "%s_A.txt" % bench), bench, rows)
        b = [(pid, t2, t1) for pid, t1, t2 in rows]
        rng.shuffle(b)
        write_reader_file(os.path.join(out_dir, "%s_B.txt" % bench), bench, b)
        print(bench, len(rows), "pairs, files A and B written")


def read_answers(path, ids):
    got = {}
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.lower().startswith("id"):
                continue
            parts = line.replace(";", "\t").replace(",", "\t").split("\t")
            pid, ans = parts[0].strip(), parts[1].strip().lower() if len(parts) > 1 else ""
            assert pid in ids, "%s: unknown id %r" % (path, pid)
            assert pid not in got, "%s: id %s answered twice" % (path, pid)
            assert ans in VALID, "%s: invalid answer %r for %s" % (path, ans, pid)
            got[pid] = ans
    missing = sorted(set(ids) - set(got))
    assert not missing, "%s: %d ids unanswered, e.g. %s" % (path, len(missing), missing[:5])
    return got


def merge(ans_dir):
    from openpyxl import load_workbook
    os.makedirs(READERS_DIR, exist_ok=True)
    answers = {}
    for bench, code in SHEETS.items():
        ids = [r[0] for r in sheet_rows(code)]
        for reader in ("A", "B"):
            src = os.path.join(ans_dir, "%s_%s_reponses.tsv" % (bench, reader))
            got = read_answers(src, set(ids))
            dst = os.path.join(READERS_DIR, "%s_%s_reponses.tsv" % (bench, reader))
            with open(dst, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("id\treponse\n")
                for pid in ids:
                    fh.write("%s\t%s\n" % (pid, got[pid]))
            answers[(bench, reader)] = got
            c = collections.Counter(got.values())
            print(bench, reader, dict(c))
    wb = load_workbook(SHEET_XLSX)
    for bench in SHEETS:
        ws = wb["Banc %s" % bench]
        a = answers[(bench, "A")]
        n = 0
        for row in ws.iter_rows(min_row=2):
            pid = row[0].value
            if pid is None:
                continue
            row[3].value = a[str(pid).strip()]
            n += 1
        assert n == len(a), (bench, n, len(a))
    ws0 = wb["Consignes"]
    ws0.cell(row=ws0.max_row + 2, column=1,
             value="Réponses du lecteur A (lecture par IA en aveugle, écart 3 dans ecarts.md), copiées le 2026-12-18.")
    wb.save(SHEET_XLSX)
    print("filled", SHEET_XLSX)


def kappa(x, y):
    n = len(x)
    po = sum(a == b for a, b in zip(x, y)) / n
    px, py = sum(x) / n, sum(y) / n
    pe = px * py + (1 - px) * (1 - py)
    return None if pe == 1 else (po - pe) / (1 - pe)


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return [c - h, c + h]


def accord():
    with open(os.path.join("results", "ka", "sheet_key.json"), encoding="utf-8") as fh:
        key = {k["id"]: k["type"] for k in json.load(fh)}
    res = {}
    lines = ["# Accord des deux lecteurs IA (écart 3)", ""]
    for bench, code in SHEETS.items():
        ids = [r[0] for r in sheet_rows(code)]
        a = read_answers(os.path.join(READERS_DIR, "%s_A_reponses.tsv" % bench), set(ids))
        b = read_answers(os.path.join(READERS_DIR, "%s_B_reponses.tsv" % bench), set(ids))
        blk = {}
        for typ in ("near", "exact", "decoy", "all"):
            sel = [i for i in ids if typ == "all" or key[i] == typ]
            xa = [a[i] == "oui" for i in sel]
            xb = [b[i] == "oui" for i in sel]
            both = [p and q for p, q in zip(xa, xb)]
            n = len(sel)
            blk[typ] = {
                "n": n,
                "agree_3cat": sum(a[i] == b[i] for i in sel) / n,
                "agree_oui": sum(p == q for p, q in zip(xa, xb)) / n,
                "kappa_oui": kappa(xa, xb),
                "oui_A": sum(xa), "oui_B": sum(xb), "oui_both": sum(both),
                "rate_A": sum(xa) / n, "rate_B": sum(xb) / n, "rate_both": sum(both) / n,
                "wilson_B": wilson(sum(xb), n), "wilson_both": wilson(sum(both), n),
                "table_A_by_B": {"%s|%s" % (u, v): sum(a[i] == u and b[i] == v for i in sel)
                                 for u in VALID for v in VALID},
            }
        rule = {r: ("q80" if blk["near"]["rate_" + r] >= 0.80 else "e") for r in ("A", "B", "both")}
        blk["rule_by_reading"] = rule
        res[bench] = blk
        nb = blk["near"]
        lines += ["## %s" % bench, "",
                  "- Précision des quasi-doublons : lecteur A %d/%d (%.3f), lecteur B %d/%d (%.3f), "
                  "les deux %d/%d (%.3f)." % (nb["oui_A"], nb["n"], nb["rate_A"], nb["oui_B"], nb["n"],
                                              nb["rate_B"], nb["oui_both"], nb["n"], nb["rate_both"]),
                  "- Variante retenue par la règle de 0,80 : A %s, B %s, les deux %s (seule A décide)."
                  % (rule["A"], rule["B"], rule["both"]),
                  "- Accord sur toutes les paires : %.3f en trois catégories, %.3f en oui contre le reste, "
                  "kappa %s." % (blk["all"]["agree_3cat"], blk["all"]["agree_oui"],
                                 "n.d." if blk["all"]["kappa_oui"] is None else "%.3f" % blk["all"]["kappa_oui"]),
                  "- Oui sur les exactes : A %d/%d, B %d/%d. Oui sur les leurres : A %d/%d, B %d/%d."
                  % (blk["exact"]["oui_A"], blk["exact"]["n"], blk["exact"]["oui_B"], blk["exact"]["n"],
                     blk["decoy"]["oui_A"], blk["decoy"]["n"], blk["decoy"]["oui_B"], blk["decoy"]["n"]),
                  ""]
    out = os.path.join("lecture", "accord_lecteurs")
    with open(out + ".json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    text = "\n".join(lines)
    with open(out + ".md", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print(text)


def _ws(s):
    import re
    return re.sub(r"\s+", " ", s).strip()


def is_truncation(t1, t2):
    """One text is a cut-off start of the other (whitespace collapsed, trailing dots and the last 3 chars ignored)."""
    a, b = _ws(t1), _ws(t2)
    s, l = (a, b) if len(a) <= len(b) else (b, a)
    s2 = s.rstrip(" .…")
    return len(s2) < len(l.rstrip(" .…")) and l.startswith(s2[:max(1, len(s2) - 3)])


def troncatures():
    """Post hoc, descriptive (added after the reading): truncated copies by pair type, reader A answers."""
    with open(os.path.join("results", "ka", "sheet_key.json"), encoding="utf-8") as fh:
        key = {k["id"]: k["type"] for k in json.load(fh)}
    res = {}
    for bench, code in SHEETS.items():
        rows = sheet_rows(code)
        a = read_answers(os.path.join(READERS_DIR, "%s_A_reponses.tsv" % bench), {r[0] for r in rows})
        res[bench] = {}
        for typ in ("near", "exact", "decoy"):
            sel = [r for r in rows if key[r[0]] == typ]
            tr = [r for r in sel if is_truncation(r[1], r[2])]
            rat = sorted(min(len(r[1]), len(r[2])) / max(len(r[1]), len(r[2])) for r in tr)
            res[bench][typ] = {"n": len(sel), "truncations": len(tr),
                               "oui_A_among_truncations": sum(a[r[0]] == "oui" for r in tr),
                               "length_ratio_median": rat[len(rat) // 2] if rat else None,
                               "length_ratio_min": rat[0] if rat else None,
                               "ratio_below_075": sum(x < 0.75 for x in rat)}
    with open(os.path.join("lecture", "troncatures.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1]
    if cmd == "troncatures":
        troncatures()
        sys.exit(0)
    if cmd == "export":
        export(sys.argv[2])
    elif cmd == "merge":
        merge(sys.argv[2])
    elif cmd == "accord":
        accord()
    else:
        sys.exit(__doc__)
