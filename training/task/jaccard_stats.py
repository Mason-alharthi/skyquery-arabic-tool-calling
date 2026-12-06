"""Summary of the closest-Golden similarity for N09 (Results row 24).
For each training row: the highest character 3-gram Jaccard to any Golden request,
computed exactly as in check_golden_forms.py (same normalise / grams / jaccard).
Prints median, p95 and max over all rows of the given training files.
Method (fixed 5 Dec, before the first run): median = statistics.median; p95 = numpy.percentile(values, 95)
with the default linear interpolation; max = max(values). All three rounded to 2 decimals for printing.
Usage: python training/task/jaccard_stats.py golden/golden_test.jsonl training/task/train_task.jsonl training/task/val_task.jsonl"""
import json, statistics, sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_overlap import normalise, grams, jaccard

def main(gp, *tps):
    G = [grams(normalise(x["request"])) for x in map(json.loads, open(gp, encoding="utf-8"))]
    best = []
    for tp in tps:
        for x in map(json.loads, open(tp, encoding="utf-8")):
            u = normalise(next(m["content"] for m in x["messages"] if m["role"] == "user"))
            g = grams(u)
            best.append(max(jaccard(g, gg) for gg in G))
    p95 = float(np.percentile(best, 95))  # default method="linear"
    print(f"rows: {len(best)}")
    print(f"max 3-gram Jaccard to nearest Golden item: median {statistics.median(best):.2f} / p95 {p95:.2f} / max {max(best):.2f}")
    print("p95 method: numpy.percentile(values, 95), default linear")

if __name__ == "__main__":
    main(sys.argv[1], *sys.argv[2:])
