"""Checks that no training example overlaps the Golden Test (N09).
Usage: python check_overlap.py golden_test.jsonl train_task.jsonl [more training files...]
Training rows may be {"request": ...} or chat format {"messages": [...]} (user turns are checked).
Writes overlap_report.csv; exits with code 1 if any exact or near duplicate is found."""
import csv, json, re, sys

DIAC = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")  # harakat + tatweel
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
THRESHOLD = 0.8

def normalise(t):
    t = DIAC.sub("", t).translate(DIGITS)
    t = re.sub("[إأآٱ]", "ا", t).replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    t = re.sub(r"\{IMG_[A-Z_]+\}", "<img>", t)
    t = re.sub(r"[^\w\s<>]", " ", t)
    return re.sub(r"\s+", " ", t).strip().lower()

def grams(t, n=3):
    t = f" {t} "
    return {t[i:i+n] for i in range(len(t) - n + 1)}

def jaccard(a, b): return len(a & b) / len(a | b) if a | b else 0.0

def train_texts(path):
    for k, line in enumerate(open(path, encoding="utf-8"), 1):
        x = json.loads(line)
        if "request" in x: yield f"{path}:{k}", x["request"]
        for m in x.get("messages", []):
            if m.get("role") == "user": yield f"{path}:{k}", m["content"]

def main(golden_p, *train_ps, out="overlap_report.csv"):
    G = [(x["id"], x["request"]) for x in map(json.loads, open(golden_p, encoding="utf-8"))]
    Gn = [(i, r, normalise(r), grams(normalise(r))) for i, r in G]
    hits, n_train = [], 0
    for p in train_ps:
        for where, t in train_texts(p):
            n_train += 1
            tn = normalise(t); tg = grams(tn)
            for gid, gr, gn, gg in Gn:
                if tn == gn: hits.append((gid, where, "exact", 1.0, gr, t))
                else:
                    s = jaccard(gg, tg)
                    if s >= THRESHOLD: hits.append((gid, where, "near", round(s, 3), gr, t))
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["golden_id", "train_row", "type", "jaccard_3gram", "golden_request", "train_text", "reviewed_by", "action"])
        for h in hits: w.writerow([*h, "", ""])
    ex = sum(h[2] == "exact" for h in hits)
    print(f"golden items: {len(G)}, training texts checked: {n_train}")
    print(f"exact duplicates: {ex}, near duplicates (3-gram Jaccard >= {THRESHOLD}): {len(hits) - ex}")
    print(f"report: {out}")
    sys.exit(1 if hits else 0)

if __name__ == "__main__":
    main(sys.argv[1], *sys.argv[2:])
