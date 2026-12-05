"""eval.py (N07): score SkyQuery model outputs against the Golden Test.

Implements CONTRACT v1.6 (Drive 0_Admin/CONTRACT_v1.6.md) section 4 (parsing and
scoring) and 4b (retry). The repo's CONTRACT.md (v1.4) is out of date; do not use it.
Uses the repo modules directly (not rewritten here):
  src/skyquery/validator.py  validate_tool_call, for every schema check
  src/skyquery/tools.py      the five tools, executed for e2e_success
The retry text comes from configs/prompts/retry_message_v1.txt, the file agent.py reads.

Commands
  run    score one config and write results/{config}.json
           python eval/eval.py run --config A --golden G.jsonl --outputs outputs_A.jsonl
         outputs, A/B : {"id", "raw_output"}
         outputs, C   : {"id", "attempts": [first, retry?]}   (retry used only if needed)
  table  read results/*.json and write results/main_table.md (+ paired tests)
           python eval/eval.py table --results results --pairs A:B,B:C
  check  compare results/*.json with an expected_results.json (acceptance)
           python eval/eval.py check --results results --expected expected_results.json

Metrics (each {"correct", "n", "pct"}):
  valid_json       all items; wrong only on invalid_json / multi_call
  schema_ok        over single, parsed calls; passes the validator
  tool_selection   over valid_call items; one parsed call with the expected name
  argument_acc     over valid_call items, per argument key: n = |expected U predicted|
                   keys, correct = keys present on both sides with equal values
                   (limit = 10 dropped on both sides; floats within 1e-6)
  exact_match      all items; valid_call -> same name and arguments,
                   other categories -> no <tool_call> at all
  no_call_correct  over no_tool / clarification / invalid_value items
  e2e_success      agent runs only (outputs with "attempts", i.e. config C):
                   valid_call -> the call passes the validator and, run through
                   skyquery.tools, returns the same result as the expected call;
                   other categories -> no tool is executed. If skyquery.tools
                   cannot load (pandas or data/*.csv missing) or --no-execute is
                   given, results count as equal when the calls match (the tools
                   are deterministic); results/{config}.json records which mode
                   was used in "e2e_mode". null for single-output configs.
Error type per item, first that applies: multi_call, invalid_json,
schema_violation, wrong_tool, wrong_arguments, missed_call, false_positive_call.
Paired test: W->R / R->W on exact_match, exact two-sided McNemar.
"""

import argparse
import importlib
import json
import math
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CATEGORIES = ["valid_call", "no_tool", "clarification", "invalid_value"]
NO_CALL_CATS = {"no_tool", "clarification", "invalid_value"}
RETRY_ERRORS = ("invalid_json", "multi_call", "schema_violation")
FIXED_RETRY_MESSAGES = {  # contract section 4b.3
    "invalid_json": 'The <tool_call> block is not valid JSON with "name" and "arguments".',
    "multi_call": "The reply contains more than one <tool_call> block.",
}
NOT_UNDERSTOOD = "لم أفهم الطلب"
FLOAT_TOL = 1e-6
ARG_DEFAULTS = {"limit": 10}  # contract v1.5: default-valued argument = omitted
METRIC_KEYS = ["valid_json", "schema_ok", "tool_selection", "argument_acc",
               "exact_match", "no_call_correct", "e2e_success"]
# Values a plain-text reply may legitimately state (contract section 1):
# 0-100 %, thresholds 0.20 / 0.05, limit 50, default 10, 8 classes, 2 environments.
ALLOWED_TEXT_NUMBERS = {0, 1, 2, 5, 8, 10, 20, 50, 100, 0.05, 0.2}

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
NUM_RE = re.compile(r"\d+(?:[.,٫]\d+)?")
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


# =============================================================== parsing

def parse_output(text):
    """Contract 4.1-4.2. Returns has_call, error (None|multi_call|invalid_json),
    name, arguments, text (outside the tags, logged only)."""
    text = THINK_RE.sub("", text or "")
    blocks = CALL_RE.findall(text)
    opened = text.count("<tool_call>")
    res = {"has_call": opened > 0, "error": None, "name": None, "arguments": None,
           "text": CALL_RE.sub("", text).strip()}
    if opened == 0:
        return res
    if opened > 1 or len(blocks) > 1:
        res["error"] = "multi_call"
        return res
    if not blocks:  # opening tag without a closing tag
        res["error"] = "invalid_json"
        return res
    try:
        obj = json.loads(blocks[0].strip())
    except json.JSONDecodeError:
        res["error"] = "invalid_json"
        return res
    if not isinstance(obj, dict) or "name" not in obj or "arguments" not in obj:
        res["error"] = "invalid_json"
        return res
    res["name"], res["arguments"] = obj["name"], obj["arguments"]
    return res


# =============================================================== matching

def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _drop_defaults(args):
    if not isinstance(args, dict):
        return {}
    return {k: v for k, v in args.items()
            if not (k in ARG_DEFAULTS and _is_num(v) and v == ARG_DEFAULTS[k])}


def values_equal(a, b):
    if _is_num(a) and _is_num(b):
        return abs(a - b) <= FLOAT_TOL
    return type(a) is type(b) and a == b


def arg_counts(pred_args, gold_args):
    """(correct, n) over the union of keys, after dropping defaults."""
    p, g = _drop_defaults(pred_args), _drop_defaults(gold_args)
    keys = set(p) | set(g)
    correct = sum(1 for k in keys if k in p and k in g and values_equal(p[k], g[k]))
    return correct, len(keys)


# =============================================================== one output

def score_output(gold, raw, validate):
    """Score one raw output against one golden item."""
    p = parse_output(raw)
    r = {"raw_output": raw, "has_call": p["has_call"], "parse_error": p["error"],
         "pred_name": p["name"], "pred_arguments": p["arguments"],
         "text_outside_tags": p["text"], "schema_ok": None, "validator_message": ""}
    parsed_call = p["has_call"] and p["error"] is None
    if parsed_call:
        v = validate(p["name"], p["arguments"])
        r["schema_ok"] = bool(v["valid"])
        r["validator_message"] = v.get("message", "") or ""

    if p["error"]:
        r["error_type"] = p["error"]
    elif r["schema_ok"] is False:
        r["error_type"] = "schema_violation"
    else:
        r["error_type"] = None  # filled below

    cat = gold["category"]
    if cat == "valid_call":
        exp = gold["expected"]
        r["tool_ok"] = parsed_call and p["name"] == exp["name"]
        pred_args = p["arguments"] if parsed_call else {}
        r["arg_correct"], r["arg_n"] = arg_counts(pred_args, exp["arguments"])
        args_ok = parsed_call and r["arg_correct"] == r["arg_n"]
        r["exact_match"] = bool(r["tool_ok"] and args_ok and r["schema_ok"])
        if r["error_type"] is None:
            if not p["has_call"]:
                r["error_type"] = "missed_call"
            elif not r["tool_ok"]:
                r["error_type"] = "wrong_tool"
            elif not args_ok:
                r["error_type"] = "wrong_arguments"
    else:
        r["tool_ok"] = None
        r["arg_correct"] = r["arg_n"] = 0
        r["exact_match"] = not p["has_call"]
        if r["error_type"] is None and p["has_call"]:
            r["error_type"] = "false_positive_call"
    r["error_type"] = r["error_type"] or "none"
    r["needs_retry"] = r["error_type"] in RETRY_ERRORS
    return r


# =============================================================== retry (4b)

def load_retry_template(path):
    return Path(path).read_text(encoding="utf-8")


def retry_user_message(template, error_type, validator_message):
    msg = FIXED_RETRY_MESSAGES.get(error_type, validator_message)
    return template.replace("{error_type}", error_type).replace("{validator_message}", msg)


def build_retry_messages(system_prompt, request, first_output, user_retry_message):
    """The four messages of contract 4b.2; render with the shared render function."""
    return [{"role": "system", "content": system_prompt},
            {"role": "user", "content": request},
            {"role": "assistant", "content": first_output},
            {"role": "user", "content": user_retry_message}]


# =============================================================== e2e

def numbers_outside_allowed(text):
    """Numbers in a plain-text reply that are not contract values (see top)."""
    bad = []
    for tok in NUM_RE.findall((text or "").translate(ARABIC_DIGITS)):
        try:
            v = float(tok.replace("٫", ".").replace(",", "."))
        except ValueError:
            continue
        if not any(abs(v - a) <= FLOAT_TOL for a in ALLOWED_TEXT_NUMBERS):
            bad.append(tok)
    return bad


def _canonical(result):
    """Order-stable text form of a tool result (NaN-safe)."""
    return json.dumps(result, sort_keys=True, ensure_ascii=False, default=str)


def e2e_item(gold, scored, execute):
    """End-to-end success of the answer the app would show for this output."""
    executed = scored["has_call"] and scored["parse_error"] is None and scored["schema_ok"]
    if gold["category"] == "valid_call":
        if not executed:
            return False, executed
        exp = gold["expected"]
        if execute is None:  # deterministic tools: same call -> same result
            return scored["exact_match"], executed
        got = execute(scored["pred_name"], scored["pred_arguments"])
        want = execute(exp["name"], exp["arguments"])
        return _canonical(got) == _canonical(want), executed
    return (not scored["has_call"]), executed


def shown_answer(scored, executed, final):
    if executed:
        return "<app template from tool rows>"
    if scored["has_call"]:
        return NOT_UNDERSTOOD if final else "<retry>"
    return scored["text_outside_tags"]


# =============================================================== metrics

def pct_block(correct, n):
    return {"correct": correct, "n": n,
            "pct": round(100.0 * correct / n, 1) if n else None}


def compute_metrics(golden, scored, e2e=None):
    vc = [s for g, s in zip(golden, scored) if g["category"] == "valid_call"]
    nc = [s for g, s in zip(golden, scored) if g["category"] in NO_CALL_CATS]
    parsed = [s for s in scored if s["has_call"] and s["parse_error"] is None]
    m = {
        "valid_json": pct_block(sum(s["parse_error"] is None for s in scored), len(scored)),
        "schema_ok": pct_block(sum(bool(s["schema_ok"]) for s in parsed), len(parsed)),
        "tool_selection": pct_block(sum(bool(s["tool_ok"]) for s in vc), len(vc)),
        "argument_acc": pct_block(sum(s["arg_correct"] for s in vc),
                                  sum(s["arg_n"] for s in vc)),
        "exact_match": pct_block(sum(s["exact_match"] for s in scored), len(scored)),
        "no_call_correct": pct_block(sum(s["exact_match"] for s in nc), len(nc)),
        "e2e_success": pct_block(sum(e2e), len(e2e)) if e2e is not None else None,
    }
    return m


def breakdown(golden, scored, key):
    out = {}
    for val in sorted({g.get(key) for g in golden if g.get(key)}):
        sub = [s for g, s in zip(golden, scored) if g.get(key) == val]
        out[val] = pct_block(sum(s["exact_match"] for s in sub), len(sub))
    return out


# =============================================================== io

def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for ln, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    sys.exit(f"{path}:{ln}: not valid JSON ({e})")
    return rows


def load_golden(path, validate):
    items, seen = read_jsonl(path), set()
    for it in items:
        gid = it.get("id")
        if gid in seen:
            sys.exit(f"golden: duplicate id {gid}")
        seen.add(gid)
        if it.get("category") not in CATEGORIES:
            sys.exit(f"golden {gid}: unknown category {it.get('category')!r}")
        if it["category"] == "valid_call":
            exp = it.get("expected") or {}
            if "name" not in exp or "arguments" not in exp:
                sys.exit(f"golden {gid}: valid_call needs expected.name and expected.arguments")
            v = validate(exp["name"], exp["arguments"])
            if not v["valid"]:
                sys.exit(f"golden {gid}: expected call fails the validator: {v['message']}")
        elif it.get("expected") is not None:
            sys.exit(f"golden {gid}: expected must be null for {it['category']}")
    return items


def load_outputs(path, golden):
    rows = read_jsonl(path)
    by_id = {}
    for r in rows:
        if r.get("id") in by_id:
            sys.exit(f"{path}: duplicate id {r.get('id')}")
        if "raw_output" not in r and "attempts" not in r:
            sys.exit(f"{path}: {r.get('id')} has neither raw_output nor attempts")
        by_id[r["id"]] = r
    gids = [g["id"] for g in golden]
    missing = [i for i in gids if i not in by_id]
    if missing:
        sys.exit(f"{path}: no output for {len(missing)} golden items, e.g. {missing[:5]}")
    extra = [i for i in by_id if i not in set(gids)]
    if extra:
        print(f"WARNING: {len(extra)} outputs not in golden, ignored: {extra[:5]}",
              file=sys.stderr)
    agent = any("attempts" in r for r in rows)
    if agent and not all("attempts" in r and r["attempts"] for r in rows):
        sys.exit(f"{path}: mix of raw_output and attempts rows")
    return by_id, agent


def _add_src():
    src = str(REPO / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


def import_validator():
    _add_src()
    try:
        from skyquery.validator import validate_tool_call
    except ImportError as e:
        sys.exit(f"cannot import skyquery.validator from {REPO / 'src'}: {e}")
    return validate_tool_call


def load_executor(no_execute):
    """Return (execute, mode). execute(name, args) runs skyquery.tools."""
    if no_execute:
        return None, "call_equivalence (--no-execute)"
    _add_src()
    try:
        tools = importlib.import_module("skyquery.tools")
    except (ImportError, FileNotFoundError, OSError) as e:
        print(f"WARNING: skyquery.tools not loaded ({type(e).__name__}: {e}); e2e uses "
              f"call equivalence. Install pandas and run from the repo root with data/*.csv.",
              file=sys.stderr)
        return None, f"call_equivalence (skyquery.tools not loaded: {type(e).__name__})"

    def execute(name, args):
        return getattr(tools, name)(**args)
    return execute, "executed (skyquery.tools)"


# =============================================================== run

def cmd_run(a):
    validate = import_validator()
    golden = load_golden(a.golden, validate)
    outputs, agent = load_outputs(a.outputs, golden)
    execute, e2e_mode = load_executor(a.no_execute) if agent else (None, None)
    res = {"config": a.config, "golden": str(a.golden), "outputs": str(a.outputs),
           "contract": "v1.6", "n": len(golden), "mode": "agent" if agent else "single",
           "e2e_mode": e2e_mode}

    if not agent:
        scored = [score_output(g, outputs[g["id"]]["raw_output"], validate) for g in golden]
        res["metrics"] = compute_metrics(golden, scored)
        res["exact_match_by_category"] = breakdown(golden, scored, "category")
        res["exact_match_by_variety"] = breakdown(golden, scored, "variety")
        res["exact_match_by_id"] = {g["id"]: s["exact_match"] for g, s in zip(golden, scored)}
        res["error_type_by_id"] = {g["id"]: s["error_type"] for g, s in zip(golden, scored)}
        res["items"] = [dict(id=g["id"], category=g["category"], **s)
                        for g, s in zip(golden, scored)]
    else:
        template = load_retry_template(a.retry_message)
        first, final, e2e_first, e2e_final = [], [], [], []
        retried, rescued, retry_msgs, shown, items = [], [], {}, {}, []
        sv_executed = 0
        numbers_bad = {}
        for g in golden:
            attempts = outputs[g["id"]]["attempts"]
            s1 = score_output(g, attempts[0], validate)
            ok1, ex1 = e2e_item(g, s1, execute)
            first.append(s1)
            e2e_first.append(ok1)
            sF, exF, okF = s1, ex1, ok1
            if s1["needs_retry"]:
                retried.append(g["id"])
                retry_msgs[g["id"]] = retry_user_message(
                    template, s1["error_type"], s1["validator_message"])
                if len(attempts) < 2:
                    sys.exit(f"{a.outputs}: {g['id']} needs a retry "
                             f"({s1['error_type']}) but has one attempt")
                sF = score_output(g, attempts[1], validate)
                okF, exF = e2e_item(g, sF, execute)
                if sF["exact_match"]:
                    rescued.append(g["id"])
            elif len(attempts) > 1:
                print(f"WARNING: {g['id']} has a second attempt but needed no retry; "
                      f"ignored", file=sys.stderr)
            final.append(sF)
            e2e_final.append(okF)
            if exF and sF["schema_ok"] is False:
                sv_executed += 1  # cannot happen by construction; kept as a check
            ans = shown_answer(sF, exF, final=True)
            shown[g["id"]] = ans
            if not exF and not sF["has_call"]:
                bad = numbers_outside_allowed(ans)
                if bad:
                    numbers_bad[g["id"]] = bad
            items.append({"id": g["id"], "category": g["category"], "first": s1,
                          "final": sF, "retried": s1["needs_retry"], "shown": ans})
        res["metrics_first"] = compute_metrics(golden, first, e2e_first)
        res["metrics_final"] = compute_metrics(golden, final, e2e_final)
        res["exact_match_by_category_final"] = breakdown(golden, final, "category")
        res["exact_match_by_variety_final"] = breakdown(golden, final, "variety")
        res["c_extra"] = {"retried": len(retried), "rescued": len(rescued),
                          "schema_violating_executed": sv_executed,
                          "numbers_not_from_csv": len(numbers_bad)}
        res["retried_ids"] = retried
        res["rescued_ids"] = rescued
        res["numbers_not_from_csv_ids"] = numbers_bad
        res["exact_match_first_by_id"] = {g["id"]: s["exact_match"] for g, s in zip(golden, first)}
        res["exact_match_by_id"] = {g["id"]: s["exact_match"] for g, s in zip(golden, final)}
        res["error_type_first_by_id"] = {g["id"]: s["error_type"] for g, s in zip(golden, first)}
        res["error_type_final_by_id"] = {g["id"]: s["error_type"] for g, s in zip(golden, final)}
        res["retry_user_message"] = retry_msgs
        res["final_shown_by_id"] = shown
        res["items"] = items

    out = Path(a.results)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.config}.json"
    path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    m = res.get("metrics") or res["metrics_final"]
    print(f"{a.config}: exact_match {m['exact_match']['correct']}/{m['exact_match']['n']} "
          f"-> {path}")


# =============================================================== table

def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def paired(ra, rb):
    """W->R / R->W on exact_match (final for agent runs)."""
    a, b = ra["exact_match_by_id"], rb["exact_match_by_id"]
    ids = [i for i in a if i in b]
    wr = [i for i in ids if not a[i] and b[i]]
    rw = [i for i in ids if a[i] and not b[i]]
    acc_a = sum(a[i] for i in ids) / len(ids)
    acc_b = sum(b[i] for i in ids) / len(ids)
    return {"n": len(ids), "wr": len(wr), "rw": len(rw),
            "gain_points": round(100 * (acc_b - acc_a), 1),
            "p": round(mcnemar_exact(len(wr), len(rw)), 4),
            "ids_wr": wr, "ids_rw": rw}


def load_results(folder):
    res = {}
    for p in sorted(Path(folder).glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if "config" in d:
            res[d["config"]] = d
    return res


def fmt_block(b):
    if b is None:
        return "—"
    return f"{b['pct']:.1f} ({b['correct']}/{b['n']})" if b["n"] else "—"


def cmd_table(a):
    res = load_results(a.results)
    if not res:
        sys.exit(f"no results/*.json in {a.results}")
    rows = []
    for name, d in res.items():
        if d["mode"] == "single":
            rows.append((name, d["metrics"]))
        else:
            rows.append((f"{name} (first attempt)", d["metrics_first"]))
            rows.append((f"{name} (after 1 retry)", d["metrics_final"]))
    head = "| config | " + " | ".join(METRIC_KEYS) + " |"
    lines = [f"# Main results ({next(iter(res.values()))['golden']})", "",
             "Each cell: % (correct/n). e2e is measured for agent runs only.", "",
             head, "|" + "---|" * (len(METRIC_KEYS) + 1)]
    for name, m in rows:
        lines.append(f"| {name} | " + " | ".join(fmt_block(m.get(k)) for k in METRIC_KEYS) + " |")

    agents = [d for d in res.values() if d["mode"] == "agent"]
    if agents:
        lines += ["", "## Retry (agent runs)", "",
                  "| config | retried | rescued | schema_violating_executed | numbers_not_from_csv |",
                  "|---|---|---|---|---|"]
        for d in agents:
            c = d["c_extra"]
            lines.append(f"| {d['config']} | {c['retried']} | {c['rescued']} | "
                         f"{c['schema_violating_executed']} | {c['numbers_not_from_csv']} |")

    pairs = [p.split(":") for p in a.pairs.split(",") if p.strip()] if a.pairs else \
        [[x, y] for x, y in zip(list(res), list(res)[1:])]
    pair_out = {}
    if pairs:
        lines += ["", "## Paired comparison on exact_match (exact McNemar)", "",
                  "| from → to | n | W→R | R→W | gain (points) | p | W→R ids | R→W ids |",
                  "|---|---|---|---|---|---|---|---|"]
        for x, y in pairs:
            if x not in res or y not in res:
                sys.exit(f"pair {x}:{y}: no results for one side ({list(res)})")
            p = paired(res[x], res[y])
            pair_out[f"{x}_{y}"] = p
            lines.append(f"| {x} → {y} | {p['n']} | {p['wr']} | {p['rw']} | "
                         f"{p['gain_points']:+.1f} | {p['p']:.3f} | "
                         f"{', '.join(p['ids_wr']) or '—'} | {', '.join(p['ids_rw']) or '—'} |")
    out = Path(a.results)
    (out / "main_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "paired.json").write_text(json.dumps(pair_out, indent=2), encoding="utf-8")
    print("\n".join(lines))


# =============================================================== check

def cmd_check(a):
    exp = json.loads(Path(a.expected).read_text(encoding="utf-8"))
    res = load_results(a.results)
    fails, checks = [], 0

    def cmp(label, want, got):
        nonlocal checks
        checks += 1
        if want != got:
            fails.append(f"{label}: expected {want!r}, got {got!r}")

    for cfg, block in exp.items():
        if cfg.startswith("paired_"):
            x, y = cfg[len("paired_"):].split("_")
            p = paired(res[x], res[y])
            for k, v in block.items():
                cmp(f"{cfg}.{k}", v, p[k])
            continue
        if not isinstance(block, dict) or cfg not in res:
            continue
        d = res[cfg]
        for k, v in block.items():
            if k in ("metrics", "metrics_first", "metrics_final"):
                for mk, mv in v.items():
                    cmp(f"{cfg}.{k}.{mk}", mv, d[k][mk])
            elif k == "retry_user_message":
                for i, msg in v.items():
                    got = d[k].get(i)
                    if "<the validator's own message" in msg:  # placeholder in the spec
                        head = msg.split("<")[0]
                        cmp(f"{cfg}.{k}.{i} (prefix)", True, bool(got) and got.startswith(head))
                    else:
                        cmp(f"{cfg}.{k}.{i}", msg, got)
            elif k.startswith("final_shown_"):
                i = k[len("final_shown_"):]
                cmp(f"{cfg}.{k}", True, d["final_shown_by_id"][i] == NOT_UNDERSTOOD)
            elif k in d:
                cmp(f"{cfg}.{k}", v, d[k])
    print(f"{checks - len(fails)}/{checks} checks match {a.expected}")
    for f in fails:
        print("  FAIL", f)
    sys.exit(1 if fails else 0)


# =============================================================== cli

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="score saved outputs for one config")
    r.add_argument("--config", required=True, help="A, B, B-GGUF, C ...")
    r.add_argument("--golden", required=True)
    r.add_argument("--outputs", required=True,
                   help="saved model outputs (generation is not done by eval.py)")
    r.add_argument("--results", default=str(REPO / "results"))
    r.add_argument("--retry-message", default=str(REPO / "configs/prompts/retry_message_v1.txt"))
    r.add_argument("--no-execute", action="store_true",
                   help="e2e by call equivalence instead of running skyquery.tools")
    r.set_defaults(fn=cmd_run)

    t = sub.add_parser("table", help="write results/main_table.md")
    t.add_argument("--results", default=str(REPO / "results"))
    t.add_argument("--pairs", default="", help="e.g. A:B,B:C (default: consecutive)")
    t.set_defaults(fn=cmd_table)

    c = sub.add_parser("check", help="compare results with expected_results.json")
    c.add_argument("--results", default=str(REPO / "results"))
    c.add_argument("--expected", required=True)
    c.set_defaults(fn=cmd_check)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
