"""N05: compares the author's Golden Test labels with the blind second labels.
Usage: python compare_labels.py golden_test.jsonl labels_blind_abdulelah.csv [adjudication_log.csv] [--subset] [--exclude GT-001,GT-002]
The blind file is the filled blind-labelling sheet exported as CSV. With --subset, only the items present
in the blind file are compared (e.g. the stratified 50-item subset); without it, all Golden items must be labelled.
Prints agreement on category (with Cohen's kappa), on tool, on arguments and on target_arg,
and writes adjudication_log.csv with the disagreements only (decision columns for the adjudicator, Ziyad).
--exclude drops the listed items from the comparison (e.g. items that appeared as examples in the labelling
instructions). With --exclude, adjudication_log.csv is written only if its path is given, so the full log is never overwritten."""
import csv, json, sys

CAT_MAP = {"call": "valid_call", "valid_call": "valid_call", "no_tool": "no_tool",
           "clarification": "clarification", "invalid_value": "invalid_value"}
TOOLS = {"count_detections", "class_distribution", "compare_environments", "list_detections", "get_image_detections"}

def parse_args(s):
    s = (s or "").strip().replace("“", '"').replace("”", '"').replace("’", "'")
    if not s: return {}
    try: a = json.loads(s)
    except json.JSONDecodeError: a = json.loads(s.replace("'", '"'))
    out = {}
    for k, v in a.items():
        if k == "min_confidence": v = round(float(v), 6)
        elif k == "limit": v = int(v)
        out[k] = v
    return out

def norm_expected(e):
    if not e: return None, {}
    return e["name"], {k: (round(float(v), 6) if k == "min_confidence" else v) for k, v in e["arguments"].items()}

def kappa(pairs):
    n = len(pairs); cats = sorted({c for p in pairs for c in p})
    po = sum(a == b for a, b in pairs) / n
    pe = sum((sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")

def main(gold_p, blind_p, out_p=None, subset=False, exclude=()):
    if out_p is None and not exclude: out_p = "adjudication_log.csv"
    G = {x["id"]: x for x in map(json.loads, open(gold_p, encoding="utf-8"))}
    B, problems = {}, []
    for r in csv.DictReader(open(blind_p, encoding="utf-8-sig")):
        i = (r.get("id") or "").strip()
        if not i.startswith("GT-"): continue                      # skips the example row
        cat = CAT_MAP.get((r.get("category") or "").strip().lower())
        if cat is None: problems.append(f"{i}: category '{r.get('category')}' not recognised"); continue
        tool = (r.get("tool") or "").strip() or None
        if cat == "valid_call" and tool not in TOOLS: problems.append(f"{i}: tool '{tool}' not recognised"); continue
        try: args = parse_args(r.get("arguments_json"))
        except Exception: problems.append(f"{i}: arguments_json is not valid JSON"); continue
        B[i] = {"category": cat, "tool": tool if cat == "valid_call" else None, "args": args if cat == "valid_call" else {},
                "target_arg": (r.get("target_arg") or "").strip() or None}
    if problems:
        print("Fix these rows in the blind file first:"); [print("  " + p) for p in problems]; sys.exit(1)
    unknown = sorted(set(B) - set(G))
    if unknown: sys.exit(f"ids not in the Golden Test: {unknown[:5]}")
    if exclude:
        missing_ex = [i for i in exclude if i not in G]
        if missing_ex: sys.exit(f"--exclude ids not in the Golden Test: {missing_ex}")
        B = {i: v for i, v in B.items() if i not in exclude}
        G = {i: v for i, v in G.items() if i not in exclude}
    if subset:
        G = {i: G[i] for i in B}
    else:
        missing = sorted(set(G) - set(B))
        if missing: sys.exit(f"{len(missing)} Golden items have no blind label, e.g. {missing[:5]} (use --subset for a subset)")

    rows, cat_pairs = [], []
    full = tool_ok = tool_n = args_ok = args_n = tgt_ok = tgt_n = 0
    for i in sorted(G):
        g, b = G[i], B[i]
        gtool, gargs = norm_expected(g["expected"])
        cat_pairs.append((g["category"], b["category"]))
        same = g["category"] == b["category"]
        if same and g["category"] == "valid_call":
            tool_n += 1; tool_ok += gtool == b["tool"]
            if gtool == b["tool"]: args_n += 1; args_ok += gargs == b["args"]
            same = gtool == b["tool"] and gargs == b["args"]
        elif same and g["category"] in ("clarification", "invalid_value"):
            tgt_n += 1; tgt_ok += (g.get("clarify_field") == b["target_arg"])
        full += same
        if not same:
            rows.append({"id": i, "request": g["request"],
                         "author_category": g["category"], "author_call": json.dumps(g["expected"], ensure_ascii=False) if g["expected"] else "",
                         "blind_category": b["category"], "blind_call": json.dumps({"name": b["tool"], "arguments": b["args"]}, ensure_ascii=False) if b["tool"] else "",
                         "decision (author / blind / other)": "", "final_label_if_other": "", "reason": "", "decided_by": "Ziyad"})
    if out_p:
        with open(out_p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["id"]); w.writeheader(); w.writerows(rows)
    n = len(G); cat_agree = sum(a == b for a, b in cat_pairs)
    print(f"items compared: {n}" + (" (subset)" if subset else "") + (f", excluded: {','.join(sorted(exclude))}" if exclude else ""))
    import collections as co
    print("by category:", dict(co.Counter(g["category"] for g in G.values())), "| by variety:", dict(co.Counter(g["variety"] for g in G.values())))
    print(f"full agreement (category + exact call): {full}/{n} = {full/n:.1%}")
    print(f"category agreement: {cat_agree}/{n} = {cat_agree/n:.1%}, Cohen's kappa = {kappa(cat_pairs):.3f}")
    print(f"tool agreement (both labelled a call): {tool_ok}/{tool_n}")
    print(f"argument agreement (same tool): {args_ok}/{args_n}")
    print(f"target_arg agreement (both clarification/invalid, not scored, for the record): {tgt_ok}/{tgt_n}")
    print(f"disagreements written to {out_p}: {len(rows)}" if out_p else f"disagreements (log not written): {len(rows)} {[r['id'] for r in rows]}")

if __name__ == "__main__":
    argv, exclude = sys.argv[1:], ()
    if "--exclude" in argv:
        k = argv.index("--exclude")
        exclude = tuple(x.strip() for x in argv[k + 1].split(",") if x.strip())
        argv = argv[:k] + argv[k + 2:]
    args = [a for a in argv if a != "--subset"]
    main(*args[:3], subset="--subset" in argv, exclude=exclude)
