"""Generate config C outputs for the Golden Test (N13): the full system, as the app runs it.

Each Golden request goes through the app's agent (validator + one retry, contract v1.6 §4b) with the
fine-tuned GGUF on CPU (llama-cpp-python, contract v1.6 §2). One line per item:
    {"id": ..., "attempts": [first raw output, retry raw output if any]}
which is the input format of eval/eval.py run --config C (first attempt and after 1 retry are scored there).
A run-info JSON (model, hashes, versions, settings, time) is written next to it.
Generation only: scoring is done by eval/eval.py.

Run from the repo root, on the demo machine, with the internet off:
    python eval/generate_outputs_C.py --model models/SkyQuery-Qwen3-1.7B-Q4_K_M.gguf --out results/outputs_C.jsonl

Settings come from app/model.py (the same as app/bench_local.py): local tokenizer (models/tokenizer),
n_threads 8, n_ctx 4096, n_gpu_layers 0, temperature 0, seed 0, max 256 new tokens, stop at <|im_end|>.

The agent is app/agent.py, SkyQueryAgent(model_path).ask(request), with its own ModelRunner (app/model.py),
so C runs the prompt, parsing, validator and retry exactly as the app does. ask() returns "raw_outputs" (every
raw model output, in order), written here as "attempts", and "attempts" (their number). The answer the app
would show is kept as "app_answer" for the error analysis (eval.py ignores it).
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SYSTEM = "configs/prompts/system_v1.txt"
TOOLS = "configs/tools_v1.2.json"
TOKENIZER = "models/tokenizer"


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/SkyQuery-Qwen3-1.7B-Q4_K_M.gguf",
                    help="fine-tuned GGUF Q4_K_M (app/model.py's own default is the base model)")
    ap.add_argument("--golden", default="golden/golden_test.jsonl")
    ap.add_argument("--out", default="results/outputs_C.jsonl")
    a = ap.parse_args()
    if not Path(a.model).exists():
        sys.exit(f"model not found: {a.model}")

    import llama_cpp
    import transformers

    sys.path.insert(0, str(REPO / "src"))
    sys.path.insert(0, str(REPO / "app"))
    from agent import SkyQueryAgent

    items = [json.loads(l) for l in open(a.golden, encoding="utf-8") if l.strip()]
    t_load = time.perf_counter()
    agent = SkyQueryAgent(model_path=a.model)
    load_s = time.perf_counter() - t_load
    if (agent.model.n_threads, agent.model.n_ctx, agent.model.n_gpu_layers) != (8, 4096, 0):
        sys.exit("app/model.py settings differ from app/bench_local.py (8 threads, n_ctx 4096, n_gpu_layers 0)")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    n_retried = 0
    t0 = time.perf_counter()
    with open(a.out, "w", encoding="utf-8") as f:
        for i, it in enumerate(items, 1):
            res = agent.ask(it["request"])
            attempts = list(res["raw_outputs"])
            # attempts == 0 only when the app refuses the input before the model (over 500 characters, §1b)
            if len(attempts) != res["attempts"] or (not attempts and res.get("error_type") != "input_too_long"):
                sys.exit(f"{it['id']}: raw_outputs {len(attempts)} vs attempts {res.get('attempts')}"
                         f" ({res.get('error_type')})")
            n_retried += len(attempts) > 1
            f.write(json.dumps({"id": it["id"], "attempts": attempts, "app_answer": res.get("answer")},
                               ensure_ascii=False) + "\n")
            print(f"{i:3d}/{len(items)} {it['id']} attempts={len(attempts)}")

    info = {"config": "C", "model": a.model, "model_sha256": sha256_of(a.model),
            "model_bytes": Path(a.model).stat().st_size,
            "agent_sha256": sha256_of(REPO / "app/agent.py"), "model_py_sha256": sha256_of(REPO / "app/model.py"),
            "golden": a.golden, "golden_sha256": sha256_of(a.golden),
            "system_prompt": SYSTEM, "system_prompt_sha256": sha256_of(REPO / SYSTEM),
            "tools": TOOLS, "tools_sha256": sha256_of(REPO / TOOLS),
            "tokenizer_json_sha256": sha256_of(REPO / TOKENIZER / "tokenizer.json"),
            "tokenizer_config_sha256": sha256_of(REPO / TOKENIZER / "tokenizer_config.json"),
            "retry_message_sha256": sha256_of(REPO / "configs/prompts/retry_message_v1.txt"),
            "n_items": len(items), "n_retried": n_retried,
            "decoding": {"temperature": 0, "seed": 0, "max_new_tokens": 256,
                         "enable_thinking": False, "stop": ["<|im_end|>"]},
            "n_threads": agent.model.n_threads, "n_ctx": agent.model.n_ctx, "n_gpu_layers": agent.model.n_gpu_layers,
            "python": platform.python_version(), "llama_cpp_python": llama_cpp.__version__,
            "transformers": transformers.__version__, "platform": platform.platform(),
            "load_seconds": round(load_s, 3), "seconds": round(time.perf_counter() - t0, 1)}
    Path(a.out).with_suffix(".run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2),
                                                         encoding="utf-8")
    print(f"wrote {a.out} ({len(items)} lines, {n_retried} retried) and its run_info.json")


if __name__ == "__main__":
    main()
