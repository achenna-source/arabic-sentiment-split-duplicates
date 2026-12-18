# -*- coding: utf-8 -*-
"""Offline smoke test of the transformer arm on CPU: synthetic kernel A outputs, a fake tokenizer and a tiny
randomly initialised BERT built locally (nothing is downloaded)."""
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "kaggle"))
import synth_sources as S  # noqa: E402
import make_kernel_b as MK  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class FakeTok:
    pad_token_id = 0

    def __call__(self, texts, truncation=True, max_length=512):
        ids = [[2] + [5 + (sum(map(ord, w)) % 400) for w in t.split()][: max_length - 2] + [3] for t in texts]
        return {"input_ids": ids}


def main():
    import transformers
    from transformers import BertConfig, BertForSequenceClassification

    work = tempfile.mkdtemp(prefix="kbg_")
    try:
        ka = load("run_a_bg", os.path.join(ROOT, "kaggle", "k_a", "run.py"))
        src = S.sources(ka)
        fake = lambda url, tries=4: src[url]  # noqa: E731
        ka.fetch, ka.repo_head, ka.OUT = fake, (lambda r: "synthetic"), work
        ka.main()
        code = MK.g0_head("Kernel B, transformer arm (test).") + MK.read("kbg_body.py").replace(
            'VARIANT = "__VARIANT__"', "VARIANT = {'L5u': 'q80', 'A4u': 'e'}")
        mod = types.ModuleType("run_bg_test")
        exec(compile(code, "k_bg/run.py", "exec"), mod.__dict__)
        out = os.path.join(work, "bg")
        os.makedirs(out)
        mod.fetch, mod.OUT, mod.KA_DIR, mod.DEVICE = fake, out, work, "cpu"
        transformers.AutoTokenizer.from_pretrained = staticmethod(lambda *a, **k: FakeTok())

        def tiny(*a, num_labels=2, **k):
            cfg = BertConfig(vocab_size=420, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                             intermediate_size=32, max_position_embeddings=300, num_labels=num_labels)
            return BertForSequenceClassification(cfg)

        transformers.AutoModelForSequenceClassification.from_pretrained = staticmethod(tiny)
        mod.main_g()
        for code_t, n_cls in (("L5u", 5), ("A4u", 4)):
            z = np.load(os.path.join(out, "kbg_pred_%s.npz" % code_t))
            assert z["ded"].shape[0] == 3 and z["ale"].shape[0] == 3
            assert (z["ded"] >= 0).all() and (z["ale"] >= 0).all() and z["ded"].max() < n_cls
            with open(os.path.join(out, "kbg_task_%s.json" % code_t), encoding="utf-8") as fh:
                rep = json.load(fh)
            assert [(r["condition"], r["seed"]) for r in rep["runs"]] == [
                ("ded", 0), ("ale", 0), ("ded", 1), ("ale", 1), ("ded", 2), ("ale", 2)]
            za = np.load(os.path.join(work, "ka_task_%s.npz" % code_t))
            v = "q80" if code_t == "L5u" else "e"
            n_tr = len(za["tr"])
            assert rep["runs"][0]["n_train"] == n_tr - len(za["D_" + v])
            off = za["draws_off_" + v]
            assert rep["runs"][1]["n_train"] == n_tr - (off[1] - off[0])
        print("transformer arm smoke test passed")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
