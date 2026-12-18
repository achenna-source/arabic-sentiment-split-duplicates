# -*- coding: utf-8 -*-
"""Apply the frozen G0 gate rule (protocole_G0.md v1, section 8) to the kernel output.

Written and committed before any kernel run. Usage: python analyze_g0.py results/g0
"""
import json
import os
import sys

CEIL_MIN = 1.00          # points of accuracy
MIN_BENCH_PASS = 2       # out of LABR, ASTD, HARD
BENCH_TASKS = {
    "LABR": ["L5u", "L2u", "L5b", "L2b"],
    "ASTD": ["A4u", "A4b"],
    "HARD": ["H2"],
}


def main(d):
    res = json.load(open(os.path.join(d, "g0_results.json"), encoding="utf-8"))
    tasks = res["tasks"]
    rows, bench_pass = [], {}
    for bench, codes in BENCH_TASKS.items():
        best = None
        for c in codes:
            t = tasks.get(c)
            if t is None:
                rows.append({"task": c, "missing": True})
                continue
            a_clean = t["model"]["a_clean"]
            ceil = 100.0 * t["f"] * (1.0 - a_clean) if a_clean is not None else None
            assert ceil is None or abs(ceil - t["ceiling_points"]) < 1e-9, "ceiling mismatch on " + c
            rows.append({
                "task": c, "bench": bench, "n_test": t["n_test"],
                "f": t["f"], "f_wilson95": t["f_wilson95"], "f_exact": t["f_exact"],
                "a_clean": a_clean, "a_leak": t["model"]["a_leak"], "a_all": t["model"]["a_all"],
                "ceiling_points": ceil, "task_pass": ceil is not None and ceil >= CEIL_MIN,
                "contra_any_among_leaked": t["contra_any_among_leaked"],
                "contra_all_among_leaked": t["contra_all_among_leaked"],
            })
            if ceil is not None and (best is None or ceil > best):
                best = ceil
        bench_pass[bench] = {"best_ceiling_points": best, "pass": best is not None and best >= CEIL_MIN}
    n_pass = sum(1 for b in bench_pass.values() if b["pass"])
    verdict = "PASS" if n_pass >= MIN_BENCH_PASS else "FAIL"
    report = {"rule": "bench passes if max task ceiling >= %.2f points; G0 passes if >= %d of 3 benches pass"
                      % (CEIL_MIN, MIN_BENCH_PASS),
              "tasks": rows, "benches": bench_pass, "n_bench_pass": n_pass, "verdict": verdict,
              "corpus_dup_rate": res.get("corpus_dup_rate")}
    json.dump(report, open(os.path.join(d, "g0_report.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    print("%-4s %-5s %7s %8s %8s %8s %8s %8s" % ("task", "bench", "n_test", "f", "f_exact", "a_clean", "a_leak", "C(pts)"))
    for r in rows:
        if r.get("missing"):
            print("%-4s MISSING" % r["task"])
            continue
        fmt = lambda x: "   n/a" if x is None else "%8.4f" % x  # noqa: E731
        print("%-4s %-5s %7d %s %s %s %s %s" % (r["task"], r["bench"], r["n_test"], fmt(r["f"]), fmt(r["f_exact"]),
                                                fmt(r["a_clean"]), fmt(r["a_leak"]), fmt(r["ceiling_points"])))
    for b, v in bench_pass.items():
        print(b, "best C =", v["best_ceiling_points"], "pass" if v["pass"] else "fail")
    print("G0 verdict:", verdict, "(%d/3 benches)" % n_pass)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join("results", "g0"))
