# -*- coding: utf-8 -*-
"""Rebuild the two blind reading sheets (sheet_L5u.tsv, sheet_A4u.tsv) from the original LABR and ASTD files.

This repository holds no benchmark text. The script downloads data/reviews.tsv (LABR) and data/Tweets.txt (ASTD)
from the dataset authors' GitHub repositories, at the commits recorded by kernel A in results/ka/ka_manifest.json,
checks their SHA-256 against that manifest, and writes the sheets with the layout of kernel A: id, texte_1 (the test
text), texte_2 (the training text), reponse (empty). Each sheet is then checked against the SHA-256 of the sheet
that was read (results/ka/sheet_sha256.json). The texts are read with the loaders of kernel A (kaggle/k_a/run.py).

Usage:
  python -I rebuild_reading_texts.py [OUT_DIR]          (default: rebuilt)
  python make_reading_xlsx.py OUT_DIR lecture/feuille_lecture.xlsx    (the workbook given to the readers)
"""
import csv
import hashlib
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SHEETS = {"L5u": "LABR", "A4u": "ASTD"}
SOURCES = {"LABR": ("labr/reviews.tsv", "reviews.tsv"), "ASTD": ("astd/Tweets.txt", "Tweets.txt")}


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def load_kernel_a():
    spec = importlib.util.spec_from_file_location("kernel_a", os.path.join(HERE, "kaggle", "k_a", "run.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def download(ka, manifest):
    """The two source files, fetched at the recorded commits."""
    files = {}
    for bench, (key, name) in SOURCES.items():
        commit = manifest["repo_heads"][bench]
        url = "https://raw.githubusercontent.com/%s/%s/data/%s" % (ka.REPOS[bench], commit, name)
        print("downloading", url, flush=True)
        files[key] = ka.fetch(url)
    return files


def rebuild(ka, files, manifest, keys, out_dir, expected=None):
    """Write the sheets from the source files; returns {code: sha256}. Raises on any hash mismatch."""
    for key, b in files.items():
        want = manifest["files"][key]["sha256"]
        if sha256(b) != want:
            raise SystemExit("%s: SHA-256 %s differs from the file read by kernel A (%s)" % (key, sha256(b), want))
    texts = {"LABR": ka.load_labr(files)["text"], "ASTD": ka.load_astd(files)["text"]}
    os.makedirs(out_dir, exist_ok=True)
    got = {}
    for code, bench in SHEETS.items():
        rows = sorted((k for k in keys if k["id"].startswith(code + "-")), key=lambda k: k["id"])
        path = os.path.join(out_dir, "sheet_%s.tsv" % code)
        with open(path, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, delimiter="\t", quoting=csv.QUOTE_MINIMAL)
            w.writerow(["id", "texte_1", "texte_2", "reponse"])
            for r in rows:
                w.writerow([r["id"], texts[bench][r["test_index"]], texts[bench][r["train_index"]], ""])
        with open(path, "rb") as fh:
            got[code] = sha256(fh.read())
        if expected is not None and got[code] != expected[code]:
            raise SystemExit("%s: rebuilt sheet differs from the sheet that was read" % path)
        print("written", path, len(rows), "pairs", "(identical to the sheet that was read)" if expected else "")
    return got


def main(out_dir):
    with open(os.path.join(HERE, "results", "ka", "ka_manifest.json"), encoding="utf-8") as fh:
        manifest = json.load(fh)
    with open(os.path.join(HERE, "results", "ka", "sheet_key.json"), encoding="utf-8") as fh:
        keys = json.load(fh)
    with open(os.path.join(HERE, "results", "ka", "sheet_sha256.json"), encoding="utf-8") as fh:
        expected = json.load(fh)
    ka = load_kernel_a()
    rebuild(ka, download(ka, manifest), manifest, keys, out_dir, expected)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "rebuilt"))
