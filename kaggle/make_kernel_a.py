# -*- coding: utf-8 -*-
"""Build kaggle/k_a/run.py = G0 definitions (verbatim, without G0 main) + kernel A body."""
import io
import os

here = os.path.dirname(os.path.abspath(__file__))
g0 = io.open(os.path.join(here, "k_g0", "run.py"), encoding="utf-8").read()
marker = "# ---------------------------------------------------------------- main"
assert g0.count(marker) == 1
head = g0.split(marker)[0]
head = head.replace('"""G0 kernel: cross-split leakage ceiling in Arabic sentiment benchmarks.',
                    '"""Kernel A (protocole_principal.md v1): leakage structures, matched draws, reading sheet. No model.\n\nG0 definitions below are copied verbatim from kaggle/k_g0/run.py.', 1)
body = io.open(os.path.join(here, "ka_body.py"), encoding="utf-8").read()
os.makedirs(os.path.join(here, "k_a"), exist_ok=True)
io.open(os.path.join(here, "k_a", "run.py"), "w", encoding="utf-8", newline="\n").write(head + body)
print("written", len(head + body), "chars")
