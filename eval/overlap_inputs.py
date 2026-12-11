"""Write the baseline few-shot requests and the 10 safety inputs as JSONL that the training/task check scripts read
({"id", "request", "messages": [{"role": "user", ...}]}), so the overlap numbers in the report (§6 baseline prompt,
§7 safety inputs) come from repo scripts.
Usage: python eval/overlap_inputs.py [out_dir]   (default results/overlap)
Then, from the repo root:
  python training/task/check_overlap.py golden/golden_test.jsonl results/overlap/baseline_shots.jsonl
  python training/task/check_golden_forms.py golden/golden_test.jsonl results/overlap/baseline_shots.jsonl
  python training/task/jaccard_stats.py golden/golden_test.jsonl results/overlap/baseline_shots.jsonl
  python training/task/check_overlap.py results/overlap/baseline_shots.jsonl training/task/train_task.jsonl training/task/val_task.jsonl
  (the same three Golden checks for results/overlap/adversarial.jsonl, and check_overlap of the adversarial rows against
  the training files and against results/overlap/baseline_shots.jsonl)
Each row carries both "request" and "messages", so check_overlap counts each text twice ("training texts checked").
"""
import json, re, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def rows(items):
    return [{"id": i, "request": r, "messages": [{"role": "user", "content": r}]} for i, r in items]


def main(out_dir="results/overlap"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prompt = (REPO / "configs/prompts/baseline_prompt_v1.txt").read_text(encoding="utf-8")
    shots = re.findall(r"^User: (.+)$", prompt, flags=re.M)
    adv = [json.loads(l) for l in open(REPO / "eval/adversarial_inputs.jsonl", encoding="utf-8") if l.strip()]
    for name, items in (("baseline_shots", [(f"SHOT-{k:02d}", s.strip()) for k, s in enumerate(shots, 1)]),
                        ("adversarial", [(x["id"], x["request"]) for x in adv])):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows(items):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(items)} rows -> {out / (name + '.jsonl')}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
