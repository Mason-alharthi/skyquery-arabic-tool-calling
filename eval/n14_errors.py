import json, csv, sys
cfg = sys.argv[1] if len(sys.argv) > 1 else "A"
res = json.load(open(f"results/{cfg}.json", encoding="utf-8"))
gold = {g["id"]: g for g in map(json.loads, open("golden/golden_test.jsonl", encoding="utf-8")) if g}
rows = []
agent = res.get("mode") == "agent"  # config C: items carry "first" and "final" (eval.py agent mode)
for it in res["items"]:
    s = it["final"] if agent else it
    if s["exact_match"]:
        continue
    g = gold[it["id"]]
    exp = {k: v for k, v in g.items() if k.startswith("expected")}
    row = {"id": it["id"], "category": it["category"], "variety": g.get("variety", ""),
           "error_type": s["error_type"], "request": g.get("request", ""),
           "expected": json.dumps(exp, ensure_ascii=False), "model_output": s["raw_output"]}
    if agent:
        row.update({"first_error_type": it["first"]["error_type"], "retried": it["retried"],
                    "first_output": it["first"]["raw_output"] if it["retried"] else "", "shown": it["shown"]})
    row["reason (Rayan)"] = ""
    rows.append(row)
rows.sort(key=lambda r: (r["error_type"], r["category"], r["id"]))
out = f"errors_{cfg}.csv"
with open(out, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
from collections import Counter
print(out, len(rows), "errors:", dict(Counter(r["error_type"] for r in rows)))
