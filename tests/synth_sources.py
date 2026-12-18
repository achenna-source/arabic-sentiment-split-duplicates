# -*- coding: utf-8 -*-
"""Synthetic stand-ins for the LABR, ASTD and HARD source files (same formats, same URLs), for offline tests."""
import io
import random
import zipfile

POS = "رائع ممتاز جميل مفيد ممتع احببته مدهش".split()
NEG = "سيء ممل ضعيف مخيب رديء كرهته مزعج".split()
FILL = "الكتاب القصة الكاتب الفندق الغرفة الخدمة كان جدا في من على هذا لكن ثم بعد قبل".split()


def text(rng, polarity, n):
    out = []
    for _ in range(n):
        x = rng.random()
        if x < 0.3 and polarity > 0:
            out.append(rng.choice(POS))
        elif x < 0.3 and polarity < 0:
            out.append(rng.choice(NEG))
        elif x < 0.3:
            out.append(rng.choice(POS + NEG))
        else:
            out.append(rng.choice(FILL))
    return " ".join(out)


def pol(rating):
    return 1 if rating >= 4 else (-1 if rating <= 2 else 0)


def split(rng, idx, parts):
    idx = list(idx)
    rng.shuffle(idx)
    out, start = [], 0
    for k, p in enumerate(parts):
        end = len(idx) if k == len(parts) - 1 else start + int(round(p * len(idx)))
        out.append(sorted(idx[start:end]))
        start = end
    return out


def balanced(rng, idx, lab):
    by = {}
    for i in idx:
        by.setdefault(lab(i), []).append(i)
    m = min(len(v) for v in by.values())
    keep = []
    for v in by.values():
        keep += rng.sample(v, m)
    return keep


def labr(rng, n=700):
    rows = []
    for _ in range(n):
        x = rng.random()
        if rows and x < 0.08:
            rows.append(rows[rng.randrange(len(rows))])
        elif rows and x < 0.13:
            r = rows[rng.randrange(len(rows))]
            rows.append((r[0], r[1], r[2], r[3] + " " + rng.choice(FILL) + " " + rng.choice(POS + NEG)))
        elif x < 0.15:
            rows.append((rng.choice([4, 5]), "u%d" % rng.randrange(60), "b%d" % rng.randrange(40),
                         rng.choice(["ممتاز", "رائع جدا", "جميل"])))
        else:
            rt = rng.choices([1, 2, 3, 4, 5], [10, 10, 15, 30, 35])[0]
            rows.append((rt, "u%d" % rng.randrange(60), "b%d" % rng.randrange(40), text(rng, pol(rt), rng.randint(4, 30))))
    tsv = "#rating\treview_id\tuser_id\tbook_id\treview\n" + "".join(
        "%d\t%d\t%s\t%s\t%s\n" % (r[0], k, r[1], r[2], r[3]) for k, r in enumerate(rows))
    rating = [r[0] for r in rows]
    allidx = range(len(rows))
    bin_idx = [i for i in allidx if rating[i] != 3]
    sp = {
        "5class-unbalanced": split(rng, allidx, [0.8, 0.2]),
        "5class-balanced": split(rng, balanced(rng, allidx, lambda i: rating[i]), [0.8, 0.2]),
        "2class-unbalanced": split(rng, bin_idx, [0.8, 0.2]),
        "2class-balanced": split(rng, balanced(rng, bin_idx, lambda i: rating[i] >= 4), [0.8, 0.2]),
    }
    return tsv.encode("utf-8"), sp


def astd(rng, n=500):
    rows = []
    for _ in range(n):
        x = rng.random()
        if rows and x < 0.06:
            t, l = rows[rng.randrange(len(rows))]
            rows.append(("RT @user%d: %s" % (rng.randrange(9), t), l))
        elif rows and x < 0.10:
            t, l = rows[rng.randrange(len(rows))]
            rows.append((t + " " + rng.choice(FILL) + " #وسم", l))
        else:
            l = rng.choices(["POS", "NEG", "NEUTRAL", "OBJ"], [15, 25, 10, 50])[0]
            p = {"POS": 1, "NEG": -1}.get(l, 0)
            rows.append((text(rng, p, rng.randint(3, 18)), l))
    txt = "".join("%s\t%s\n" % r for r in rows)
    lab = [r[1] for r in rows]
    allidx = range(len(rows))
    sp = {"4class-unbalanced": split(rng, allidx, [0.6, 0.2, 0.2]),
          "4class-balanced": split(rng, balanced(rng, allidx, lambda i: lab[i]), [0.6, 0.2, 0.2])}
    return txt.encode("utf-8"), sp


def hard(rng, n=900):
    lines = ["no\tHotel name\trating\tuser type\troom type\tNights\treview"]
    prev = []
    for k in range(n):
        if prev and rng.random() < 0.05:
            rt, t = prev[rng.randrange(len(prev))]
        else:
            rt = rng.choice([1, 2, 3, 4, 5])
            t = text(rng, pol(rt), rng.randint(4, 25))
        prev.append((rt, t))
        lines.append("%d\tH%d\t%d\tfamily\tdouble\t%d\t%s" % (k, rng.randrange(30), rt, rng.randint(1, 5), t))
    raw = ("\r\n".join(lines) + "\r\n").encode("utf-16")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("balanced-reviews.txt", raw)
    return buf.getvalue()


def sources(mod, seed=5):
    """URL -> bytes, with the URLs built exactly as in kernel A."""
    rng = random.Random(seed)
    lt, lsp = labr(rng)
    at, asp = astd(rng)
    hz = hard(rng)
    raw, rep = mod.RAW, mod.REPOS
    out = {"%s/%s/master/data/reviews.tsv" % (raw, rep["LABR"]): lt,
           "%s/%s/master/data/Tweets.txt" % (raw, rep["ASTD"]): at,
           "%s/%s/master/data/balanced-reviews.zip" % (raw, rep["HARD"]): hz}
    for s, (tr, te) in lsp.items():
        out["%s/%s/master/data/%s-train.txt" % (raw, rep["LABR"], s)] = "\n".join(map(str, tr)).encode()
        out["%s/%s/master/data/%s-test.txt" % (raw, rep["LABR"], s)] = "\n".join(map(str, te)).encode()
    for s, (tr, va, te) in asp.items():
        for part, ids in (("train", tr), ("validation", va), ("test", te)):
            out["%s/%s/master/data/%s-%s.txt" % (raw, rep["ASTD"], s, part)] = "\n".join(map(str, ids)).encode()
    return out
