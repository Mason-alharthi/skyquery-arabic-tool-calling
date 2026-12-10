# SkyQuery model I/O contract — v1.6

Decision by the team leader (Abdulmohsen), 2 Dec 2026; v1.1 and v1.2 approved 3 Dec 2026, v1.3, v1.4, v1.5 and v1.6 approved 4 Dec 2026 (changes in sections 6–11). Applies to N03, N05, N06, N07, N08, N09, N10, N12 and N13.
v1.5 revised 4 Dec (evening): added §5 Cleaning, the null-audit rule and its result (drop_free_text, 450 training rows). v1.6 (4 Dec, evening): §2 rules for GGUF runs (no chatml; N12 acceptance). 5 Dec: the tool schemas file is `tools_v1.2.json` (description text corrected to match §3; no new rule). No change to Golden or eval. 5 Dec: §5 attribution wording corrected; no rule change.
Any change needs a v2 of this file approved by the leader. A change after the Golden Test commit means relabelling it.

## 1. Output format: Qwen3's own tool-call format

The model's reply is exactly one of the following.

**Tool call**: one block, in the format the Qwen3 chat template already uses:

```
<tool_call>
{"name": "count_detections", "arguments": {"class_name": "swimmer", "environment": "sea", "min_confidence": 0.5}}
</tool_call>
```

**No call**: plain Arabic text with no `<tool_call>` tag. This covers three cases:

- `no_tool`: the reply says what the assistant can answer, or declines an action it cannot do.
- `clarify`: one question that names the missing or ambiguous argument. A confidence from 5% to below 20% with no environment is a `clarify` on `environment`.
- `invalid_value`: the reply names the value that is not allowed **and states the allowed value**, as in the proposal. Examples: confidence must be between 0% and 100%; the stored thresholds are 0.20 for sea and 0.05 for urban; the classes are the 8 listed in section 3; the environments are sea and urban; `limit` can be at most 50. The validator also rejects such a call if the model makes it anyway.

The model output does not separate these three cases. The Golden Test label (`category`) records which one was expected. `clarify_field` is kept only for error analysis and is not scored.

## 1b. One model output per request; the app writes the final answer

- **Input length (v1.4):** the app rejects any request longer than **500 characters** before it reaches the model. It shows the fixed message «الطلب أطول من المسموح، اختصره من فضلك» (`app_messages.input_too_long` in `answer_templates_v1.json`). The app never truncates a request, because truncation silently changes its meaning.
  Errata (10 Dec 2026, no rule change): the app text is `configs/answer_templates_v1.json` (with final period).
- **Image IDs (v1.4):** `get_image_detections` looks the `image_id` up in `images.csv` only, and never builds a file path from it. To show an image, the app builds the path from a fixed image folder plus a name that exists in `images.csv`. Anything else (for example `../../etc/passwd`) is reported as not found.

- The model generates **once** per request: either one tool call, or plain text (`no_tool`, `clarify`, `invalid_value`). The only exception is **one retry** after a parse or schema error (section 4b, v1.5).
- After a tool runs, the **app (N12)**, not the model, writes the final Arabic answer from the returned rows, using a fixed template (for example: «عدد {الفئة} في {البيئة} بثقة ≥ {س}: {N}»). The rows and the tool call are shown beside it as evidence.
- The tool result is never sent back to the model. Training and evaluation data therefore contain **no tool-result message and no second assistant turn**: every row is system → user → one assistant message. `validate_train.py` checks this.
- This is why the system prompt rule "never give a number that did not come from a tool result" holds by design: the model never writes the numbers.

## 2. Prompt rendering: the same for training, evaluation and the app

```python
text = tokenizer.apply_chat_template(
    messages,                 # [{"role": "system", ...}, {"role": "user", ...}]
    tools=TOOLS,              # tools_v1.2.json, OpenAI format {"type": "function", "function": {...}}
    add_generation_prompt=True,
    enable_thinking=False,    # thinking mode off everywhere
    tokenize=False)
```

- The system prompt is fixed in `configs/prompts/system_v1.txt` (kept short, because it is sent with every request on CPU) and is the same for B and C.
- Config A uses the same system prompt plus a synonym list and few-shot examples taken **only from the development set** (`configs/prompts/baseline_prompt_v1.txt`). No Golden Test item may appear in any prompt.
- The app (N12) and `eval.py` (N07) call the same render function from one shared module, so the strings cannot drift apart.
- **GGUF runs (app N12, eval B-GGUF and C) (v1.6):** the prompt is built with `apply_chat_template` (with `tools`, `add_generation_prompt=True`, `enable_thinking=False`) and passed to llama-cpp-python as raw text (`create_completion`). `chat_format="chatml"` or any other built-in chat format is not allowed, because it does not render the tools or the empty think block the model was trained with.
- **N12 acceptance adds three conditions (v1.6):**
  1. The tokenizer is loaded from a local copy (`models/tokenizer`), and the app runs with the internet switched off.
  2. `llm.tokenize(text.encode(), special=True)` gives the same token IDs as the Hugging Face tokenizer for the same rendered prompt (checked on at least one call request and one no-call request).
  3. Decoding is fixed: `temperature=0`, `seed=0`.
  4. The §8 timing comes from a script in the repo, `app/bench_local.py`: it loads the model once, runs 20 fixed requests, and prints and saves `results/local_runtime.json` (first request; median and p95 of the other 19; threads; n_ctx; Python, llama-cpp-python and model versions; the token-ID check of condition 2). Every number in the report's §8 comes from this file only.

## 3. Tools: `tools_v1.2.json`

Five tools: `count_detections`, `class_distribution`, `compare_environments`, `list_detections`, `get_image_detections` (file `tools_v1.2.json`; v1.1 until 5 Dec, see §11).

- `class_name` uses the 8 names in the CV handoff `class_map.json`: `swimmer`, `boat`, `jetski`, `life_saving_appliances`, `buoy`, `car`, `truck`, `bus`.
- `environment` uses the class-map domain names: `sea`, `urban`.
- `min_confidence` is a fraction. It must be at least 0.20 for sea and at least 0.05 for urban. Exactly 0.20 for sea and exactly 0.05 for urban are valid.
- With **no environment** given, the threshold comes from the class's environment, if a class is given (v1.3):
  - **urban class** (car, truck, bus): 0.05 or more is valid, and `environment` is **not** added. Example: `{"class_name": "truck", "min_confidence": 0.1}`. Below 0.05 is `invalid_value`.
  - **sea class** (swimmer, boat, jetski, life_saving_appliances, buoy): 0.20 or more is valid. Below 0.20 is `invalid_value`.
  - **no class**: 0.20 or more is valid. **From 0.05 up to below 0.20 is `clarification` on `environment`**, because the value is allowed for urban but not for sea. Below 0.05 is `invalid_value`.
  - The validator (N03) and `validate_golden.py` apply these rules. No training examples were added for the class-based cases.
- **Group words (v1.3):** a word that covers more than one class is `clarification` on `class_name`, even when it covers a whole environment. Examples: "وسيلة نقل بالمدن", GT-017 "المركبات". If the request names an environment, the clarifying question lists **only that environment's classes**: sea is سبّاح، قارب، جت سكي، سترة نجاة، عوّامة; urban is سيارة، شاحنة، حافلة. Otherwise it lists all 8.
- `limit` is a whole number from 1 to 50; the default is 10. **The maximum is 50**: a request for more is `invalid_value`.
- `compare_environments` takes **no arguments**. In `class_map.json` every class belongs to one environment (5 sea, 3 urban), so a request to compare one class between sea and urban is `invalid_value` on `class_name`.
- After N02, `detections.csv` must use exactly these class and environment strings. A script checks this, and any mismatch is fixed in the CSV build, not in the contract.

## 4. Parsing and scoring (eval.py)

1. Remove any `<think>…</think>` block.
2. Find every `<tool_call>…</tool_call>` block:
   - none → treated as "no call";
   - exactly one → parsed with `json.loads`; it must have the keys `name` and `arguments`;
   - more than one → error `multi_call`.
3. Error types, recorded in this order: `invalid_json` → `schema_violation` (unknown tool, unknown argument, wrong type or value outside the schema) → `wrong_tool` → `wrong_arguments`.
4. How each item is marked correct:
   - **valid_call**: one call, the same `name`, and the same `arguments` set. Floats match within 1e-6 (0.50 = 0.5); no other conversion, so a confidence written as 50 instead of 0.5 is a schema violation. A missing or extra argument counts as wrong, with one exception (v1.5): an argument equal to its schema default (only `limit` = 10) is treated as omitted on both sides.
   - **no_tool / clarification / invalid_value**: no `<tool_call>` at all. Any call counts as a false positive.
   - For `invalid_value`, whether the reply states the allowed value is not scored automatically. Rayan checks it by hand on these 12 items in the error analysis (N14) and reports the count.
5. Text outside the tags is logged and not scored. Only the first output is scored for A and B. C is scored twice: on the first attempt, and after one retry (section 4b).

## 4b. The retry (config C, agent.py and eval.py) (v1.5)

1. A retry happens only when the first output is `invalid_json`, `multi_call` or `schema_violation` (the validator rejects it). At most one retry per request.
2. The retry is a second model call with four messages, rendered with the same function (section 2): system → the user's request → the first output as the assistant turn, verbatim → a user message built from `configs/prompts/retry_message_v1.txt`.
3. The file has two fields: `{error_type}` (`invalid_json`, `multi_call` or `schema_violation`) and `{validator_message}`:
   - `invalid_json`: `The <tool_call> block is not valid JSON with "name" and "arguments".`
   - `multi_call`: `The reply contains more than one <tool_call> block.`
   - `schema_violation`: the validator's own message (N03), unchanged.
4. Decoding is the same as the first call (greedy). Repeating the same prompt would give the same output, so the retry message is what can change the result.
5. `agent.py` (N12) and `eval.py` (N07) read the same file; neither keeps its own copy of the text.
6. If the retry also fails, the app shows «لم أفهم الطلب» with no numbers.
7. The training data contains no retry turns, so the retry is a system feature, and its effect is reported separately (C first attempt vs C after 1 retry).

## 5. Converting AISA-AR-FunctionCall to the same template (N06 / N10)

What was checked on the Hub page and viewer on 2 Dec:

- licence Apache-2.0;
- `tools` and `messages` are stored as **Python-repr strings** with single quotes;
- each tool entry is `{'function': {name, description, parameters}}` with no `type` key;
- the assistant message has `tool_calls: [{'function': {'name', 'arguments'}}]`, where `arguments` is a dict and `content` is `None`;
- the first message uses the `developer` role;
- negative rows (`requires_function = False`) have a plain-text assistant reply.

The FunctionGemma tags on the card describe how the card renders the data. They are not how it is stored.

Conversion steps:

1. Parse the strings with `ast.literal_eval`. Do not use `json.loads`, because the strings use single quotes.
2. Add `"type": "function"` to each tool and to each entry in `tool_calls`.
3. Change the `developer` role to `system`. AISA rows use **their own generic system prompt**, `configs/prompts/system_aisa_v1.txt` (`You can call the provided functions. Reply in Arabic.`), followed by AISA's original date line. They do **not** use `system_v1.txt`. That prompt tells the model not to call tools for other topics, and AISA's targets are exactly such calls (weather, zakat, transfers), so using it would train the model to ignore its system prompt. SkyQuery rows keep `system_v1.txt`. (v1.3)
4. Change `content: None` to `""` on call turns. Negative rows stay as plain text, so they train the no-call behaviour.
5. Render with the code in section 2, so each target becomes `<tool_call>{"name": …, "arguments": …}</tool_call>`.
6. **Check before training** (`check_template.py`): render 5 AISA rows and 5 task rows. For each call target, the JSON parsed back must equal the source `name` and `arguments`. For each negative row, the rendered output must contain no `<tool_call>`.

**AISA training subset: 500 rows (v1.3)**, half MSA and half Gulf, keeping the call / no-call ratio and the SHA-256 ranking of the frozen N06 subset, so the first 250 of each variety are taken in hash order. Measure token lengths with `system_aisa_v1.txt` (prompt and full sequence: min, median, p95, max) before setting the maximum sequence length.

**Cleaning (v1.5):** arguments whose value is null are removed (357 of the 400 call rows had unspecified optional arguments stored as null; no required argument was null). The 4 call rows left with no arguments are dropped, because the user gave values and the stored call has none. 496 AISA rows remain after this step (249 MSA, 247 Gulf; 396 calls, 100 no-call); the null audit below decides the final count.

**Null audit (v1.5, 4 Dec; pre-registered before the sample was reviewed):** a null can also hide a value the user stated (for example gen_32581). A seeded random sample of 30 of the 357 rows (seed 20261204, `n10_out/audit_null_sample.csv`) is labelled y/n (who labelled it: see the result below): did the user state a value for a removed key? If 3 or fewer of the 30 are marked y (`keep`), the cleaning stays as it is and the rate is reported as a limitation: 496 AISA rows (396 call / 100 no-call; 249 MSA / 247 Gulf), 764 training rows. If more than 3 (`drop_free_text`), every call row is dropped where a null was removed from a free-text field (type string with no enum in the row's own schema); nulls on numeric, enum or boolean fields stay: 182 AISA rows (82 call / 100 no-call; 91 MSA / 91 Gulf), 450 training rows. `N10_template_check.ipynb` stops while `NULL_AUDIT` is "pending".

**Null audit result (4 Dec):** 6 of 30 (20%) hide a value the user stated (country 3, currency 2, category 1), so the pre-registered path is `drop_free_text`: 182 AISA rows are used (82 call / 100 no-call; 91 MSA / 91 Gulf), and the training set is 182 + 268 = 450 rows, validation 32 task rows. The training set is 254 call / 196 no-call (56.4% / 43.6%); the Golden Test is 64 / 36. Audit labels (`training/audit_null_sample.csv`): labelled by an AI assistant (review chat); the 6 y rows verified by Abdulmohsen (5 Dec); the 24 n rows not re-checked (they cannot change the decision).

The template check has not been run yet. It needs the tokenizer and the dataset files, which this workspace could not download. **Owner: Abdulelah (N06), before N10.**

Point to watch: each AISA row lists about 30 tools, so prompts are long. Record the token length distribution in N06 and decide the maximum sequence length from it.

## 6. Changes in v1.1 (3 Dec 2026)

1. `invalid_value` reply must state the allowed value, including the stored thresholds (sea 0.20, urban 0.05).
2. `limit` maximum of 50 stated explicitly, in this file and in the tool schema.
3. `compare_environments` takes no arguments (`tools_v1.2.json`): every class has one environment in the class map, so a class filter is always `invalid_value`.
4. The vehicle rule in `class_map.json` names the pickup explicitly (pickup → truck; Hiace-type minibus → bus; closed van → car); the Golden Test synonyms follow it.

## 7. Changes in v1.2 (3 Dec 2026)

1. A confidence from 0.05 up to below 0.20 with no environment is now `clarification` on `environment`. A value below 0.05 is `invalid_value`. Exactly 0.20 for sea and exactly 0.05 for urban are valid.
2. The Golden Test was checked against this rule: no item has a confidence below 0.20 without an environment, so no item changes.
3. `configs/prompts/system_v1.txt` was approved in its short form. The compare wording is now: "comparison between sea and urban takes no class; each class exists in one environment only."
4. Section 1b was added: the model generates once; the app writes the final answer from the rows with a fixed template; data rows have exactly one assistant turn.

## 8. Changes in v1.3 (4 Dec 2026)

1. A group word that covers more than one class is `clarification` on `class_name`, even when it covers a whole environment. The clarifying question lists only the classes of the environment the request names. The N09 replies follow this.
2. A class with a confidence from 0.05 up to below 0.20 and no environment takes its threshold from the class's environment: an urban class is valid with no `environment` added, and a sea class is `invalid_value`. This rule is for the validator and the contract only; no training examples were added.
3. AISA rows use the generic `system_aisa_v1.txt`, not `system_v1.txt`.
4. The AISA training subset is 500 rows (250 MSA and 250 Gulf), not 1,000.

## 9. Changes in v1.4 (4 Dec 2026)

1. The app rejects input over 500 characters with a fixed message and does not call the model; it never truncates.
2. `image_id` is only a lookup key in `images.csv`. File paths are built from a fixed folder plus a known name.
3. Both rules are tested by the safety inputs ADV-09 and ADV-07 (`eval/adversarial_inputs.jsonl`).

## 10. Changes in v1.5 (4 Dec 2026)

1. Scoring: an argument equal to its schema default (only `limit` = 10) is treated as omitted on both sides (section 4). No Golden Test label changes.
2. The retry is defined in section 4b: a fixed message from `configs/prompts/retry_message_v1.txt` with the error type and the validator message, shared by `agent.py` and `eval.py`.
3. AISA cleaning (section 5): null-valued arguments are removed and the 4 call rows left with no arguments are dropped (496 rows); the null audit (6/30 y, 20%) selects `drop_free_text`: 182 AISA rows, 450 training rows, 32 validation rows.

## 11. Changes in v1.6 (4 Dec 2026)

1. GGUF runs build the prompt with `apply_chat_template` and pass it as raw text; `chat_format="chatml"` is not allowed; N12 acceptance adds a local tokenizer with the internet off, a token-ID match with Hugging Face, `temperature=0`, `seed=0`, and the timing script `app/bench_local.py` → `results/local_runtime.json`, the only source of §8 numbers (section 2). This changes N12 (Ziyad) and the B-GGUF and C evaluation runs.
2. (5 Dec) `tools_v1.2.json` replaces `tools_v1.1.json`. Correction only, no new rule: the `min_confidence` description of `count_detections` and `list_detections` said "0.20 when no environment is given", which contradicts §3 for an urban class with no environment. It now says that with no environment the class's environment sets the threshold (0.20 sea class, 0.05 urban class), and 0.20 with no class and no environment. `class_distribution` (no class argument) keeps its text. `train_task.jsonl` and `val_task.jsonl` were rebuilt with the same script; only the tools text in each row changed, and all N09 checks were re-run with the same results. Applies to N07, N08, N10, N12 and N13: load `configs/tools_v1.2.json`.
