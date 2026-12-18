# -*- coding: utf-8 -*-
"""Build the kernel B scripts.

CPU (always): kaggle/k_b1, k_b2, k_b3 = G0 definitions + kernel A definitions (verbatim, without their main)
+ kb_body.py, with GROUP set to b1, b2 or b3.
GPU (only with --gpu): kaggle/k_bg = G0 definitions + kbg_body.py, with VARIANT read from
lecture/lecture_resultats.json (rule of section 10), which must exist.
"""
import io
import json
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.dirname(here)
MARK = "# ---------------------------------------------------------------- main"
OWNER = "abdelbassetchenna"


def read(*p):
    return io.open(os.path.join(here, *p), encoding="utf-8").read()


def g0_head(doc):
    g0 = read("k_g0", "run.py")
    assert g0.count(MARK) == 1
    head = g0.split(MARK)[0]
    return head.replace('"""G0 kernel: cross-split leakage ceiling in Arabic sentiment benchmarks.', '"""' + doc, 1)


def ka_defs():
    ka = read("ka_body.py")
    tail = '\n\nif __name__ == "__main__":\n    main()\n'
    assert ka.endswith(tail)
    return ka[: -len(tail)] + "\n\n"


def write(folder, code, slug, title, gpu):
    os.makedirs(os.path.join(here, folder), exist_ok=True)
    io.open(os.path.join(here, folder, "run.py"), "w", encoding="utf-8", newline="\n").write(code)
    meta = {"id": "%s/%s" % (OWNER, slug), "title": title, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [],
            "kernel_sources": ["%s/jjcit-c1-kernel-a" % OWNER], "model_sources": []}
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"  # ecart 4
    io.open(os.path.join(here, folder, "kernel-metadata.json"), "w", encoding="utf-8", newline="\n").write(
        json.dumps(meta, indent=1) + "\n")
    compile(code, folder + "/run.py", "exec")
    print("written", folder, len(code), "chars")


def main():
    kb = read("kb_body.py")
    assert kb.count('GROUP = "__GROUP__"') == 1
    for g in ("b1", "b2", "b3"):
        head = g0_head("Kernel B, group %s (protocole_principal.md v1): LinearSVC and LogisticRegression fits. CPU.\n\n"
                       "G0 and kernel A definitions below are copied verbatim." % g)
        code = head + ka_defs() + kb.replace('GROUP = "__GROUP__"', 'GROUP = "%s"' % g)
        write("k_%s" % g, code, "jjcit-c1-kernel-%s" % g, "jjcit-c1-kernel-%s" % g, False)
    if "--gpu" in sys.argv:
        with io.open(os.path.join(root, "lecture", "lecture_resultats.json"), encoding="utf-8") as fh:
            dec = json.load(fh)
        variant = {"L5u": dec["benches"]["LABR"]["main_variant"], "A4u": dec["benches"]["ASTD"]["main_variant"]}
        kbg = read("kbg_body.py")
        assert kbg.count('VARIANT = "__VARIANT__"') == 1
        head = g0_head("Kernel B, transformer arm (protocole_principal.md v1): CAMeLBERT fits. GPU.\n\n"
                       "G0 definitions below are copied verbatim.")
        code = head + kbg.replace('VARIANT = "__VARIANT__"', "VARIANT = %r" % variant)
        write("k_bg", code, "jjcit-c1-kernel-bg", "jjcit-c1-kernel-bg", True)


if __name__ == "__main__":
    main()
