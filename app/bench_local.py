"""N12 timing script (contract v1.6 §2, condition 4).
Run from the repo root. Loads the GGUF model once, checks that llama-cpp and the local
Hugging Face tokenizer give the same token IDs on the full prompt (one call request and
one no-call request), runs 20 fixed requests and saves the results as JSON.
Examples:
  python app/bench_local.py
  python app/bench_local.py --model models/<fine-tuned>.gguf --out results/local_runtime_ft.json"""
import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import llama_cpp
import transformers
from llama_cpp import Llama
from transformers import AutoTokenizer


TOKENIZER_PATH = "models/tokenizer"
TOKENIZER_JSON_PATH = "models/tokenizer/tokenizer.json"

SYSTEM_PATH = "configs/prompts/system_v1.txt"
TOOLS_PATH = "configs/tools_v1.2.json"

N_THREADS = 8
N_CTX = 4096
N_GPU_LAYERS = 0


REQUESTS = [
    "كم سباح في البحر بثقة 0.5؟",
    "احسب عدد القوارب",
    "عدد الجت سكي في البحر",
    "كم سيارة موجودة؟",
    "أعطني توزيع الفئات في المدن",
    "وش أكثر فئة موجودة؟",
    "عدد الشاحنات بثقة 0.2",
    "اعرض 5 نتائج فقط",
    "كم عدد العوامات؟",
    "أرني كشف الصورة seadronessee_c1ff4a78f7120a.jpg",
    "قارن بين البحر والمدن",
    "عدد الحافلات",
    "كم عدد سترات النجاة؟",
    "اعرض نتائج البحر فقط",
    "اعرض نتائج المدن فقط",
    "عدد السباحين",
    "عدد القوارب بثقة 0.3",
    "وش توزيع البحر؟",
    "وش توزيع المدن؟",
    "اعطني عدد السيارات",
]

# --------------------------------------------------
# arguments
# --------------------------------------------------

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="models/qwen3-1.7b-q4_k_m.gguf")
parser.add_argument("--out", default="results/local_runtime_base.json")
args = parser.parse_args()

MODEL_PATH = args.model
OUT_PATH = args.out


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def percentile_linear(values, q):
    # same as numpy.percentile(values, q) with the default linear method
    s = sorted(values)
    pos = (len(s) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


# --------------------------------------------------
# load files
# --------------------------------------------------

with open(SYSTEM_PATH, "r", encoding="utf-8") as f:
    system_prompt = f.read().rstrip("\n")  # as in the training rows (fixed 10 Dec)

with open(TOOLS_PATH, "r", encoding="utf-8") as f:
    tools = json.load(f)

file_hashes = {
    "model_sha256": sha256_of(MODEL_PATH),
    "system_prompt_sha256": sha256_of(SYSTEM_PATH),
    "tools_sha256": sha256_of(TOOLS_PATH),
    "tokenizer_json_sha256": sha256_of(TOKENIZER_JSON_PATH),
}

# --------------------------------------------------
# tokenizer (local copy only)
# --------------------------------------------------

tok = AutoTokenizer.from_pretrained(
    TOKENIZER_PATH,
    local_files_only=True,
)

# --------------------------------------------------
# load model once
# --------------------------------------------------

load_start = time.perf_counter()

llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=N_CTX,
    n_threads=N_THREADS,
    n_gpu_layers=N_GPU_LAYERS,
    seed=0,
    verbose=False,
)

load_time = time.perf_counter() - load_start

# --------------------------------------------------
# token id checks
# --------------------------------------------------

token_checks = []

token_check_requests = [
    "كم سباح في البحر بثقة 0.5؟",  # tool-call style
    "مرحبا كيف حالك؟",            # no-call style
]

for req in token_check_requests:

    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": req,
        },
    ]

    text = tok.apply_chat_template(
        messages,
        tools=tools,
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
    )

    hf_ids = tok(
        text,
        add_special_tokens=False,
    )["input_ids"]

    gguf_ids = llm.tokenize(
        text.encode(),
        special=True,
    )

    equal = hf_ids == gguf_ids

    token_checks.append(
        {
            "request": req,
            "prompt_tokens": len(hf_ids),
            "equal": equal,
        }
    )

    print(
        f"Token Check | len={len(hf_ids)} | equal={equal}"
    )

# --------------------------------------------------
# benchmark
# --------------------------------------------------

times = []
generated_tokens = []

for i, request in enumerate(REQUESTS):

    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": request,
        },
    ]

    prompt = tok.apply_chat_template(
        messages,
        tools=tools,
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
    )

    start = time.perf_counter()

    response = llm.create_completion(
        prompt=prompt,
        max_tokens=256,
        temperature=0,
        stop=["<|im_end|>"],
    )

    elapsed = time.perf_counter() - start

    times.append(elapsed)

    completion_tokens = None

    if (
        isinstance(response, dict)
        and "usage" in response
        and "completion_tokens" in response["usage"]
    ):
        completion_tokens = response["usage"]["completion_tokens"]

    generated_tokens.append(
        completion_tokens
    )

    print(
        f"{i + 1:02d}: {elapsed:.3f}s"
    )

# --------------------------------------------------
# stats
# --------------------------------------------------

first_request = times[0]

warm_requests = times[1:]

median_time = statistics.median(
    warm_requests
)

warm_sorted = sorted(
    warm_requests
)

p95_index = min(
    int(0.95 * len(warm_sorted)),
    len(warm_sorted) - 1,
)

p95_time = warm_sorted[p95_index]

p95_linear = percentile_linear(warm_requests, 95)

# --------------------------------------------------
# results
# --------------------------------------------------

results = {
    "model": MODEL_PATH,
    **file_hashes,
    "n_requests": len(REQUESTS),
    "requests": REQUESTS,
    "generated_tokens": generated_tokens,
    "temperature": 0,
    "seed": 0,
    "n_threads": N_THREADS,
    "n_ctx": N_CTX,
    "n_gpu_layers": N_GPU_LAYERS,
    "python_version": sys.version,
    "llama_cpp_python_version": llama_cpp.__version__,
    "transformers_version": transformers.__version__,
    "load_time_sec": round(load_time, 4),
    "first_request_sec": round(first_request, 4),
    "median_sec": round(median_time, 4),
    "p95_sec": round(p95_time, 4),
    "p95_method": "nearest-rank (with 19 requests = slowest)",
    "p95_linear_sec": round(p95_linear, 4),
    "token_checks": token_checks,
    "all_requests_sec": [
        round(x, 4)
        for x in times
    ],
}

# --------------------------------------------------
# save
# --------------------------------------------------

Path(OUT_PATH).parent.mkdir(
    parents=True,
    exist_ok=True,
)

with open(
    OUT_PATH,
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        results,
        f,
        ensure_ascii=False,
        indent=2,
    )

# --------------------------------------------------
# summary
# --------------------------------------------------

print("\nSaved:")
print(OUT_PATH)

print("\nSummary")
print("-" * 40)
print(f"Load Time      : {load_time:.3f}s")
print(f"First Request  : {first_request:.3f}s")
print(f"Median (2-20)  : {median_time:.3f}s")
print(f"P95 (2-20)     : {p95_time:.3f}s  (nearest-rank)")
print(f"P95 linear     : {p95_linear:.3f}s")
