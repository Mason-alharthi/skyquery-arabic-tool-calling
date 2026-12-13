"""check_C.py: check a config C run (outputs_C.jsonl + run_info) before it is used in the report.

Usage (from anywhere; the repo is a clean clone at the app commit or later):
    python -I check_C.py --repo path/to/repo --outputs outputs_C.jsonl \
        [--run-info outputs_C.run_info.json] [--results C.json]

Checks (each line prints PASS / FAIL / INFO):
  1. outputs: 100 lines, the Golden ids in order, 1 or 2 attempts per item, app_answer present
  2. run_info: model sha256 and size, settings (8 threads, n_ctx 4096, n_gpu_layers 0), decoding,
     n_items, n_retried
  3. file hashes in run_info = the same files in the repo: golden, system prompt, tools, retry message,
     agent.py, model.py; tokenizer.json = the Hugging Face file at revision 70d244cc
  4. system prompt sent = 831 characters. generate_outputs_C.py does not write this number, so it is
     derived: model.py in the run = model.py in the repo (sha256), and that file strips the final newline
  5. replay without the model: every attempt goes through the repo's own parse, validator, tools and
     answer templates (app/agent.py); the retry decision and the final answer must equal app_answer.
     This is the check for answer_templates_v1.json, whose hash run_info does not record
  6. eval.py run --config C on these outputs (in a temporary folder); if --results is given, its
     metrics must equal it (only the "outputs" path may differ)
  7. distributions: attempts, first-attempt agent status, eval error_type first and final
Nothing is written into the repo.
"""
import argparse, collections, hashlib, json, subprocess, sys, tempfile, types
from pathlib import Path

MODEL_SHA = "c59f50a8c07987f7df5c84a5624041bf86ccad05d703680ae2be374cabf33fec"
MODEL_BYTES = 1107408736
TOKENIZER_JSON_SHA = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"  # HF page, revision 70d244cc
SYSTEM_CHARS = 831
fails = []


def say(ok, msg):
    tag = {True: "PASS", False: "FAIL", None: "INFO"}[ok]
    if ok is False:
        fails.append(msg)
    print(f"[{tag}] {msg}")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--outputs", required=True)
ap.add_argument("--run-info")
ap.add_argument("--results", help="C.json made by the person who ran C (optional)")
a = ap.parse_args()
R = Path(a.repo).resolve()
OUT = Path(a.outputs).resolve()
RI = Path(a.run_info).resolve() if a.run_info else OUT.with_suffix(".run_info.json")

# ---------------------------------------------------------------- 1. outputs
golden = [json.loads(l) for l in open(R / "golden/golden_test.jsonl", encoding="utf-8") if l.strip()]
rows = [json.loads(l) for l in open(OUT, encoding="utf-8") if l.strip()]
say(len(rows) == 100, f"outputs: {len(rows)} lines (100 expected)")
say([r.get("id") for r in rows] == [g["id"] for g in golden], "outputs: ids = Golden ids, same order")
bad = [r.get("id") for r in rows if not isinstance(r.get("attempts"), list) or len(r["attempts"]) not in (1, 2)]
say(not bad, f"outputs: 1 or 2 attempts per item (bad: {bad[:10]})")
say(all("app_answer" in r for r in rows), "outputs: app_answer present on every line")
say(all(isinstance(x, str) for r in rows for x in r.get("attempts") or []), "outputs: every attempt is a string")

# ---------------------------------------------------------------- 2-4. run_info
info = json.loads(RI.read_text(encoding="utf-8")) if RI.exists() else None
say(info is not None, f"run_info found: {RI.name}")
info = info or {}
say(info.get("config") == "C", f"run_info config = {info.get('config')}")
say(info.get("model_sha256") == MODEL_SHA, f"model_sha256 = {info.get('model_sha256')} ({MODEL_SHA} expected)")
say(info.get("model_bytes") == MODEL_BYTES, f"model_bytes = {info.get('model_bytes')} ({MODEL_BYTES} expected)")
say((info.get("n_threads"), info.get("n_ctx"), info.get("n_gpu_layers")) == (8, 4096, 0),
    f"settings: n_threads {info.get('n_threads')}, n_ctx {info.get('n_ctx')}, n_gpu_layers {info.get('n_gpu_layers')}")
dec = info.get("decoding") or {}
say((dec.get("temperature"), dec.get("seed"), dec.get("max_new_tokens"), dec.get("enable_thinking")) == (0, 0, 256, False),
    f"decoding: {dec}")
say(info.get("n_items") == 100, f"n_items = {info.get('n_items')}")
n2 = sum(len(r.get("attempts") or []) == 2 for r in rows)
say(info.get("n_retried") == n2, f"n_retried = {info.get('n_retried')} (lines with 2 attempts: {n2})")
for key, rel in [("golden_sha256", "golden/golden_test.jsonl"), ("system_prompt_sha256", "configs/prompts/system_v1.txt"),
                 ("tools_sha256", "configs/tools_v1.2.json"), ("retry_message_sha256", "configs/prompts/retry_message_v1.txt"),
                 ("agent_sha256", "app/agent.py"), ("model_py_sha256", "app/model.py")]:
    want = sha(R / rel)
    say(info.get(key) == want, f"{key} = repo {rel} ({want[:8]}…, run {str(info.get(key))[:8]}…)")
say(info.get("tokenizer_json_sha256") == TOKENIZER_JSON_SHA,
    f"tokenizer_json_sha256 = HF tokenizer.json at 70d244cc (aeb13307…; run {str(info.get('tokenizer_json_sha256'))[:8]}…)")
say(None, f"tokenizer_config_sha256 = {str(info.get('tokenizer_config_sha256'))[:16]}… (not an LFS file on HF; printed only)")
sysraw = (R / "configs/prompts/system_v1.txt").read_text(encoding="utf-8")
strips = 'read_text(\n            encoding="utf-8"\n        ).rstrip("\\n")' in (R / "app/model.py").read_text(encoding="utf-8")
sent = len(sysraw.rstrip("\n")) if strips else len(sysraw)
say(sent == SYSTEM_CHARS and info.get("model_py_sha256") == sha(R / "app/model.py"),
    f"system prompt sent = {sent} characters (derived from repo model.py + system_v1; run_info has no such field)")
for k in ("python", "llama_cpp_python", "transformers", "platform", "load_seconds", "seconds"):
    say(None, f"{k} = {info.get(k)}")

# ---------------------------------------------------------------- 5. replay without the model
for m in ("llama_cpp", "transformers"):  # agent.py imports model.py, which imports these; not used here
    if m not in sys.modules:
        stub = types.ModuleType(m); stub.Llama = stub.AutoTokenizer = object; sys.modules[m] = stub
sys.path[:0] = [str(R / "src"), str(R / "app")]
import agent as AG  # noqa: E402

ag = object.__new__(AG.SkyQueryAgent)
status_first, final_kind, replay_bad = collections.Counter(), collections.Counter(), []
for r in rows:
    att = r.get("attempts") or []
    if not att:
        continue
    r1 = ag._handle_raw_output(att[0])
    status_first[r1.get("mode") if r1["ok"] else r1["error_type"]] += 1
    if r1["ok"]:
        want_n, fin = 1, r1
    elif r1["error_type"] in AG.RETRY_ERRORS:
        want_n = 2
        fin = ag._handle_raw_output(att[1]) if len(att) > 1 else {"ok": False}
    else:
        want_n, fin = 1, {"ok": False}
    ans = fin["answer"] if fin["ok"] else AG.NOT_UNDERSTOOD
    final_kind[(fin.get("mode") if fin["ok"] else "not_understood")] += 1
    if len(att) != want_n:
        replay_bad.append((r["id"], f"{len(att)} attempts, agent logic gives {want_n}"))
    elif ans != r.get("app_answer"):
        replay_bad.append((r["id"], "app_answer differs from the repo's answer for these attempts"))
say(not replay_bad, f"replay (repo parse + validator + tools + answer templates): {len(rows) - len(replay_bad)}/{len(rows)} items match"
    + (f"; first differences: {replay_bad[:5]}" if replay_bad else ""))
say(None, f"answer_templates_v1.json in repo: {sha(R / 'configs/answer_templates_v1.json')[:8]}…")
say(None, f"attempts: {dict(sorted(collections.Counter(len(r.get('attempts') or []) for r in rows).items()))}")
say(None, f"first attempt, agent status: {dict(status_first)}")
say(None, f"final, app shows: {dict(final_kind)}")

# ---------------------------------------------------------------- 6-7. eval.py
with tempfile.TemporaryDirectory() as td:
    p = subprocess.run([sys.executable, str(R / "eval/eval.py"), "run", "--config", "C",
                        "--golden", str(R / "golden/golden_test.jsonl"), "--outputs", str(OUT), "--results", td],
                       capture_output=True, text=True, cwd=td)
    say(p.returncode == 0, f"eval.py run --config C: {p.stdout.strip().splitlines()[-1] if p.stdout.strip() else p.stderr.strip()[-300:]}")
    res = json.loads((Path(td) / "C.json").read_text(encoding="utf-8")) if p.returncode == 0 else {}
if res:
    agent_retry = sorted(r["id"] for r in rows if len(r["attempts"]) == 2)
    say(sorted(res["retried_ids"]) == agent_retry, f"eval retried ids = lines with 2 attempts ({len(agent_retry)})")
    for lab in ("first", "final"):
        m = res[f"metrics_{lab}"]
        say(None, f"{lab}: " + ", ".join(f"{k} {v['correct']}/{v['n']}" for k, v in m.items() if v))
    say(None, f"c_extra: {res['c_extra']}; rescued: {res['rescued_ids']}")
    say(res["c_extra"]["schema_violating_executed"] == 0, "no schema-violating call executed")
    say(None, f"numbers_not_from_csv_ids: {res['numbers_not_from_csv_ids']}")
    say(None, f"error_type first: {dict(collections.Counter(res['error_type_first_by_id'].values()))}")
    say(None, f"error_type final: {dict(collections.Counter(res['error_type_final_by_id'].values()))}")
    say(None, f"exact match final by variety: { {k: f'{v['correct']}/{v['n']}' for k, v in res['exact_match_by_variety_final'].items()} }")
    say(None, f"exact match final by category: { {k: f'{v['correct']}/{v['n']}' for k, v in res['exact_match_by_category_final'].items()} }")
    g2 = next((i for i in res["items"] if i["id"] == "GT-002"), None)
    if g2:
        say(None, f"GT-002 final call: {g2['final'].get('pred_name')} {json.dumps(g2['final'].get('pred_arguments'), ensure_ascii=False)}; "
                  f"exact match {g2['final'].get('exact_match')}; attempts {len(next(r for r in rows if r['id'] == 'GT-002')['attempts'])}")
        say(None, f"GT-002 app_answer (for §1/§2): {next(r for r in rows if r['id'] == 'GT-002').get('app_answer')}")
    if a.results:
        theirs = json.loads(Path(a.results).read_text(encoding="utf-8"))
        diff = sorted(k for k in set(res) | set(theirs) if k not in ("outputs", "golden") and res.get(k) != theirs.get(k))
        say(not diff, f"--results {Path(a.results).name} = re-scored C.json (except the outputs and golden paths; the golden file is checked by sha256 above); keys that differ: {diff}")

print()
print("RESULT:", "PASS" if not fails else f"FAIL ({len(fails)})")
for f in fails:
    print("  -", f)
sys.exit(1 if fails else 0)
