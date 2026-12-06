"""Draws the N09 leader review sample: 24 rows of train_task.jsonl,
6 per category (3 MSA + 3 Gulf), fixed seed. Writes N09_review_sample.csv
with empty ok / issue / note columns for the reviewer.
Usage: python training/task/sample_for_review.py [train_task.jsonl] [out.csv]"""
import csv, json, random, sys
SEED = 20261205
CATS = ["valid_call", "no_tool", "clarification", "invalid_value"]

def main(src="training/task/train_task.jsonl", out="N09_review_sample.csv"):
    rows = [json.loads(l) for l in open(src, encoding="utf-8")]
    rng = random.Random(SEED)
    pick = []
    for cat in CATS:
        for var in ("msa", "gulf"):
            pool = sorted((r for r in rows if r["category"] == cat and r["variety"] == var), key=lambda r: r["id"])
            pick += rng.sample(pool, 3)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "category", "subtype", "variety", "user", "assistant_output", "ok (y/n)", "issue", "note"])
        for r in pick:
            a = r["messages"][-1]
            if a.get("tool_calls"):
                fn = a["tool_calls"][0]["function"]
                outp = json.dumps({"name": fn["name"], "arguments": fn["arguments"]}, ensure_ascii=False)
            else:
                outp = a["content"]
            user = next(m["content"] for m in r["messages"] if m["role"] == "user")
            w.writerow([r["id"], r["category"], r["subtype"], r["variety"], user, outp, "", "", ""])
    print(f"seed {SEED}: {len(pick)} rows -> {out}")

if __name__ == "__main__":
    main(*sys.argv[1:])
