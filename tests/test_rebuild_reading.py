# -*- coding: utf-8 -*-
"""Offline check of rebuild_reading_texts.py: kernel A runs on synthetic corpora in the real formats, then the
reading sheets are rebuilt from the sheet key and the source files only, and must be byte-identical.

Usage: python -I tests/test_rebuild_reading.py
"""
import hashlib
import importlib.util
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import synth_sources as S  # noqa: E402
import rebuild_reading_texts as R  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    work = tempfile.mkdtemp(prefix="rebuild_")
    ka_dir = os.path.join(work, "ka")
    os.makedirs(ka_dir)
    ka = load("run_a_rebuild", os.path.join(ROOT, "kaggle", "k_a", "run.py"))
    src = S.sources(ka)
    ka.fetch, ka.repo_head, ka.OUT = (lambda url, tries=4: src[url]), (lambda repo: "synthetic"), ka_dir
    ka.main()

    with open(os.path.join(ka_dir, "ka_manifest.json"), encoding="utf-8") as fh:
        manifest = json.load(fh)
    with open(os.path.join(ka_dir, "sheet_key.json"), encoding="utf-8") as fh:
        keys = json.load(fh)
    expected = {}
    for code in R.SHEETS:
        with open(os.path.join(ka_dir, "sheet_%s.tsv" % code), "rb") as fh:
            expected[code] = hashlib.sha256(fh.read()).hexdigest()
    files = {key: src[manifest["files"][key]["url"]] for key, _ in R.SOURCES.values()}
    got = R.rebuild(ka, files, manifest, keys, os.path.join(work, "rebuilt"), expected)
    assert got == expected
    assert all(sum(k["id"].startswith(c + "-") for k in keys) > 0 for c in R.SHEETS)

    bad = dict(files)
    bad["astd/Tweets.txt"] = bad["astd/Tweets.txt"] + b"\n"
    try:
        R.rebuild(ka, bad, manifest, keys, os.path.join(work, "bad"), expected)
    except SystemExit as e:
        assert "SHA-256" in str(e)
    else:
        raise AssertionError("a modified source file was accepted")
    print("rebuild of the reading sheets: identical on synthetic data; modified source rejected")


if __name__ == "__main__":
    main()
