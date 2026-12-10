"""Generate model outputs for the Golden Test (N08 baseline A; later B with --adapter).
Renders every request with apply_chat_template (tools = configs/tools_v1.2.json,
add_generation_prompt=True, enable_thinking=False; contract v1.6 §2), decodes greedily
and writes one line per item: {"id", "raw_output"}, the input format of eval.py run.
A run-info JSON (model, revision, versions, file hashes, settings) is written next to it.
Generation only: scoring is done by eval/eval.py.

  python eval/generate_outputs.py --config A --golden golden/golden_test.jsonl --out results/outputs_A.jsonl
"""
import argparse, hashlib, json, platform, sys, time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM = {"A": "configs/prompts/baseline_prompt_v1.txt",   # system_v1 + class names + 8 dev-set shots
          "B": "configs/prompts/system_v1.txt"}
TOOLS = "configs/tools_v1.2.json"


def sha256_of(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=sorted(SYSTEM))
    ap.add_argument("--golden", default="golden/golden_test.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--adapter", default=None, help="LoRA adapter path or Hub id (config B)")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    a = ap.parse_args()
    if a.config == "B" and not a.adapter:
        sys.exit("config B needs --adapter")

    system = Path(SYSTEM[a.config]).read_text(encoding="utf-8")
    if a.config == "B":
        # the training rows carry system_v1 without its final newline (fixed 10 Dec, before the main B and C runs)
        system = system.rstrip("\n")
    tools = json.loads(Path(TOOLS).read_text(encoding="utf-8"))
    items = [json.loads(l) for l in open(a.golden, encoding="utf-8") if l.strip()]

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype="auto", device_map="auto")
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with open(a.out, "w", encoding="utf-8") as f:
        for i, it in enumerate(items, 1):
            messages = [{"role": "system", "content": system}, {"role": "user", "content": it["request"]}]
            text = tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                                           enable_thinking=False, tokenize=False)
            enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            raw = tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=False)
            for end in ("<|im_end|>", "<|endoftext|>"):
                raw = raw.split(end)[0]
            f.write(json.dumps({"id": it["id"], "raw_output": raw.strip()}, ensure_ascii=False) + "\n")
            print(f"{i:3d}/{len(items)} {it['id']}")

    info = {"config": a.config, "model": a.model,
            "model_revision": getattr(model.config, "_commit_hash", None) if not a.adapter else getattr(model.base_model.model.config, "_commit_hash", None),
            "adapter": a.adapter, "golden": a.golden, "golden_sha256": sha256_of(a.golden),
            "system_prompt": SYSTEM[a.config], "system_prompt_sha256": sha256_of(SYSTEM[a.config]),
            "system_prompt_sent_chars": len(system),
            "system_prompt_sent_sha256": hashlib.sha256(system.encode("utf-8")).hexdigest(),
            "tools": TOOLS, "tools_sha256": sha256_of(TOOLS), "n_items": len(items),
            "decoding": {"do_sample": False, "max_new_tokens": a.max_new_tokens, "enable_thinking": False},
            "python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
            "peft": (__import__("peft").__version__ if a.adapter else None),
            "device": str(model.device), "seconds": round(time.perf_counter() - t0, 1)}
    Path(a.out).with_suffix(".run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {a.out} ({len(items)} lines) and its run_info.json")


if __name__ == "__main__":
    main()
