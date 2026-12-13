# SkyQuery Assistant: Arabic Natural-Language Querying of Aerial Detection Results

SkyQuery Assistant is an Arabic chat assistant that runs locally in Streamlit, with a right-to-left layout. It helps a drone operator review the results of our object detector after a flight: the operator asks in Modern Standard Arabic or Saudi/Gulf dialect, and the assistant answers from the stored detections, showing the matching rows, the tool call that produced them, and the image with its boxes.

It is the NLP course project (KAUST Academy AI Diploma, Topic 6, Option A) of team **SkyQuery**. It extends our AI251P Applied Computer Vision capstone, **CrossDomainAerial**, which detects people and vehicles in drone images of sea scenes (SeaDronesSee) and urban scenes (UAVDT) with a frozen YOLO11n detector.

## How it works

One request, one model call:

1. **App:** the operator types one Arabic request.
2. **Prompt:** the system prompt (`configs/prompts/system_v1.txt`, read without its final newline, as in the training rows), the five tool schemas (`configs/tools_v1.2.json`) and the request are rendered with the Qwen3 chat template (`apply_chat_template`, thinking mode off) by `app/model.py` (app and config C) and `eval/generate_outputs.py` (configs A and B). `tests/test_system_prompt.py` checks that the prompt matches the training rows.
3. **Model (the only trained part):** Qwen3-1.7B with a QLoRA adapter, run as GGUF Q4_K_M on CPU through llama-cpp-python. It outputs exactly one `<tool_call>` or a short Arabic text (no tool, a clarifying question, or a value that is not allowed).
4. **Parser and validator:** checks the JSON, the schema, the class and environment values, the stored confidence thresholds (sea 0.20, urban 0.05), and `limit ≤ 50`. It retries once after invalid JSON, more than one call, or a schema violation, with `configs/prompts/retry_message_v1.txt`; a second failure gives «لم أفهم الطلب» (contract v1.6, §4b).
5. **Tool:** filters two frozen, read-only CSV files built from the CV project's saved test predictions: `detections.csv` and `images.csv`. An earlier plan used SQLite; we switched to CSV files.
6. **Answer:** the app, not the model, writes the final Arabic answer from the returned rows with fixed templates (`configs/answer_templates_v1.json`). The model never writes a number.

The full rules are in [`CONTRACT.md`](CONTRACT.md) (v1.6).

## The five tools

| Tool | What it returns | Arguments (all optional unless marked) |
| --- | --- | --- |
| `count_detections` | Number of detection records | `class_name`, `environment`, `min_confidence` |
| `class_distribution` | Each detected class and its count | `environment`, `min_confidence` |
| `compare_environments` | Sea vs urban: images, detections, mean detections per image | none |
| `list_detections` | Detection records, highest confidence first | `class_name`, `environment`, `min_confidence`, `limit` (1–50) |
| `get_image_detections` | The detections of one image (drawn on the image in the app) | `image_id` (required) |

Allowed values:

- **Classes:** `swimmer`, `boat`, `jetski`, `life_saving_appliances`, `buoy` (sea); `car`, `truck`, `bus` (urban). These are the classes of the CV project's class map.
- **Environments:** `sea`, `urban`.

## Model

- **Base model:** `Qwen/Qwen3-1.7B`, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.
- **Adapter (QLoRA) and model card:** https://huggingface.co/abdulelah1kh/SkyQuery-Qwen3-1.7B (`adapter_model.safetensors` sha256 `d33425dfb074ee1578f29ae7e905dd393e1103e721dfc2ec72d2d590a32aeb7e`).
- **App model:** the merged model as GGUF Q4_K_M, `SkyQuery-Qwen3-1.7B-Q4_K_M.gguf`, 1,107,408,736 bytes, sha256 `c59f50a8c07987f7df5c84a5624041bf86ccad05d703680ae2be374cabf33fec`; download it from the same Hugging Face page.
- **GGUF conversion** (Abdulelah's conversion cell on Colab, after training; `llama` is a llama.cpp checkout built with CMake, `base` the Qwen3-1.7B base model at revision 70d244cc, `adapter` the trained adapter folder):
  ```python
  merged = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload(safe_merge=True)
  merged.config.use_cache = True
  merged.save_pretrained(merged_path, safe_serialization=True)
  AutoTokenizer.from_pretrained(base_id, revision=revision).save_pretrained(merged_path)
  run(sys.executable, llama / 'convert_hf_to_gguf.py', merged_path, '--outfile', f16, '--outtype', 'f16')
  run(llama / 'build/bin/llama-quantize', f16, quantized, 'Q4_K_M')
  ```
  The adapter is merged into the base, saved with the tokenizer, converted to an f16 GGUF with llama.cpp's `convert_hf_to_gguf.py`, then quantized to Q4_K_M with `llama-quantize`. This cell is not a notebook in the repository.

## Team

| Member | Role |
| --- | --- |
| Abdulmohsen Alharthi (team leader) | Rules and decisions (contract, Golden Test spec, null-audit rule); owner of the Golden Test, task-specific training data, answer templates, dataset card, README and system design; approval of AI-written work; report review and submission |
| Ziyad Almutairi | CSV data from the CV predictions; first version of the tools and validator; local GGUF run and timing; agent and Streamlit app; Golden Test adjudication; demo video |
| Rayan Alsulami | Evaluation script (owner; runs it); prompted baseline; fine-tuned and full-system evaluation; safety check; error analysis |
| Abdulelah Alkhamis | CV prediction verification; AISA data subset and conversion; manual blind labelling of the Golden Test subset; QLoRA training; GGUF conversion and Hugging Face release |

Work done by an AI assistant is listed in the AI use section and AI_Log; team members reviewed and approved it as stated there.

This table is updated at the end with what each member actually did.

## Repository layout

```
configs/        tool schemas (tools_v1.2.json), answer templates, prompts
src/skyquery/   shared code: tools.py, validator.py, answer.py
app/            Streamlit app (app.py), agent (agent.py), model runner (model.py), timing script (bench_local.py)
data/           CSV build script, checks, detections.csv, images.csv, checksums
                (raw P09 predictions stay on the team's Drive, not in this repo)
golden/         Golden Test (committed 6 Dec, 9a067e4, before training), spec, blind labels and scripts
training/       N10 notebooks (template check, QLoRA training), N11 model card
report/         final report PDF (SkyQuery_NLP_Report_final.pdf, report rev 328, approved by Abdulmohsen 13 Dec)
training/task/  task-specific training examples and overlap checks
training/aisa/  AISA-AR-FunctionCall subset IDs
eval/           eval.py, output generation for A/B (generate_outputs.py) and C (generate_outputs_C.py), safety inputs
results/        result files (every number in the report comes from here)
tests/          pytest tests
models/, images/  not in git: the GGUF files, the tokenizer and the images stay on the team's machines
```

## How to reproduce

The steps are filled in as each part is finished.

1. **Environment:** `pip install -r requirements.txt` (versions pinned, Streamlit included). Tested on Python 3.9.13 (Windows 11, CPU): `python -m pytest -q` gives 99 passed (Ziyad's run on Windows, 12 Dec). `requirements-train.txt` is the record of the Colab training environment (the pip freeze of the N10 run), not for `pip install -r`; its main versions are torch 2.14.1+cu130, transformers 4.57.6, peft 0.22.0, bitsandbytes 0.50.2, accelerate 1.16.0 and datasets 5.0.1.
2. **Data:** the CSV files are in `data/`; check them with `python data/check_csv_vs_contract.py data/detections.csv data/images.csv` and `sha256sum -c data/SHA256SUMS` (run inside `data/`). To rebuild them from the raw P09 predictions (team Drive, folder `Joint_StrongerAug` with `sea/` and `urban/`; not in this repo): `python data/build_csv.py <predictions_dir> data/`. The output must match the checksums.
3. **Golden Test:** validate `golden/golden_test.jsonl`: `python golden/validate_golden.py`. Blind-check agreement: `python golden/compare_labels.py golden/golden_test.jsonl golden/labels_blind_abdulelah.csv --subset` (48/50, κ 0.963) and the same with `--exclude GT-016,GT-079,GT-081,GT-083` (45/46, κ 1.000).
4. **Training data:** the task examples are in `training/task/` (`build_train_task.py`, seed 2026; checks `check_overlap.py`, `check_golden_forms.py`). Run `training/N10_template_check.ipynb` on Colab with the repository at commit `ca895d9`: it loads the 500 frozen AISA rows from the Hub at the pinned revision, applies the cleaning and the null-audit rule, checks the 182 kept rows against `training/aisa/aisa_used182_ids.txt`, adds the task rows and writes `n10_out.zip` (`train_combined.jsonl` 450 rows, `val_task.jsonl` 32 rows; sha256 in `training/N11_model_card.md`).
5. **Training:** run `training/N10_QLoRA_training.ipynb` on a Colab T4 GPU and upload `n10_out.zip` when asked; the notebook checks the zip's sha256 and the row counts before it trains. Merge and convert to GGUF Q4_K_M: see the conversion steps under **Model** above.
6. **Evaluation** (scores are written to `results/{config}.json`):
   ```
   python eval/generate_outputs.py --config A --out results/outputs_A.jsonl
   python eval/generate_outputs.py --config B --adapter abdulelah1kh/SkyQuery-Qwen3-1.7B --out results/outputs_B.jsonl
   python eval/generate_outputs_C.py --model models/SkyQuery-Qwen3-1.7B-Q4_K_M.gguf --out results/outputs_C.jsonl
   python eval/eval.py run --config A --golden golden/golden_test.jsonl --outputs results/outputs_A.jsonl
   python eval/eval.py run --config B --golden golden/golden_test.jsonl --outputs results/outputs_B.jsonl
   python eval/eval.py run --config C --golden golden/golden_test.jsonl --outputs results/outputs_C.jsonl
   # eval.py table reads every JSON in its folder that has a "config" key, and the run_info files have one too,
   # so copy only A.json, B.json and C.json into an empty folder first (results/main_table.md and paired.json were made this way):
   mkdir -p /tmp/abc && cp results/A.json results/B.json results/C.json /tmp/abc/
   python eval/eval.py table --results /tmp/abc --pairs A:B,B:C,A:C
   for c in A B C; do python eval/n14_errors.py $c; mv errors_$c.csv results/; done   # failed items per config
   python eval/check_C.py --repo . --outputs results/outputs_C.jsonl   # checks the C run against the repo
   # check eval.py itself on the dummy files (46/46):
   for c in A B C; do python eval/eval.py run --config $c --golden eval/dummy/dummy_golden.jsonl --outputs eval/dummy/dummy_outputs_$c.jsonl --results /tmp/dummy; done
   python eval/eval.py check --results /tmp/dummy --expected eval/dummy/expected_results.json
   python eval/generate_outputs_C.py --golden eval/adversarial_inputs.jsonl --out results/outputs_adversarial.jsonl
   python eval/overlap_inputs.py   # then the checks listed in its docstring (results/overlap/)
   ```
   A and B need a GPU (Colab T4; B loads the 16-bit base model and the adapter). C runs on CPU through the app's agent (validator and one retry). The last line runs the 10 safety inputs through the app's agent; `observed` and `safe` are filled by hand (results/adversarial_table_C.csv). The run_info files of C and of the safety inputs record the model path, the input file and the sha256 of each input, and match these commands (C and the safety inputs were run by Rayan on a Colab CPU runtime, 12 Dec; results/machine_colab.txt).
7. **App:** download the fine-tuned GGUF from the Hugging Face page and put it at `models/SkyQuery-Qwen3-1.7B-Q4_K_M.gguf`, the Qwen3-1.7B tokenizer (revision `70d244cc`) in `models/tokenizer/` and the images in `images/`, then run `streamlit run app/app.py` (CPU). Timing: `python app/bench_local.py --model models/SkyQuery-Qwen3-1.7B-Q4_K_M.gguf --out results/local_runtime_ft.json`.

Warning when re-running: `golden/compare_labels.py` writes `adjudication_log.csv` into the current folder, and `training/task/sample_for_review.py` takes one input file and an optional output file, so a second `.jsonl` given as an extra input (for example `val_task.jsonl`) is overwritten with the sample. Run `git status` afterwards: it should show no changed files.

## Data and licences

- **AISA-AR-FunctionCall**, pinned revision, Apache-2.0. We publish only the subset IDs and the conversion script.
- **CV detections** are derived from the SeaDronesSee and UAVDT test sets. data/ contains only our detector's predictions (class, confidence, box) and image identifiers; no images or original annotations are redistributed. UAVDT is for research use only; the SeaDronesSee official site states no licence.
  - SeaDronesSee: Varga, L. A., Kiefer, B., Messmer, M. and Zell, A. SeaDronesSee: A Maritime Benchmark for Detecting Humans in Open Water. WACV 2022.
  - UAVDT: Du, D., Qi, Y., Yu, H., Yang, Y., Duan, K., Li, G., Zhang, W., Huang, Q. and Tian, Q. The Unmanned Aerial Vehicle Benchmark: Object Detection and Tracking. ECCV 2018.
- **Task-specific training examples and the Golden Test** are written by an AI assistant: the Golden Test to the team's rules, every item hand-checked and approved by Abdulmohsen; the training examples generated from templates and re-checked by scripts, not reviewed by hand. Details in "Use of AI tools" below and in [`DATASET_CARD.md`](DATASET_CARD.md).

## Use of AI tools

An AI assistant did a large part of the writing and coding. "Work chat" and "review chat" are the two AI assistant conversations the team leader used. Each line says who wrote the item and what a team member checked; the full list is the AI_Log of the team tracker (report Section 10).

- **Golden Test (100 items):** written by an AI assistant (work and review chats) to the team's rules; every item hand-checked and approved by Abdulmohsen; independent check: Abdulelah's manual blind labels on a stratified 50-item subset + Ziyad's adjudication. A first blind labelling of all 100 items made with AI was rejected and not used.
- **Task-specific training examples (300):** generated from templates and re-checked by scripts by an AI assistant (work chat); not reviewed by hand. A 25-row read-through and a full grammar pass were done by an AI assistant.
- **Null audit (30 AISA rows):** labelled by an AI assistant (review chat); the 6 y rows verified by Abdulmohsen (5 Dec); the 24 n rows not re-checked (they cannot change the decision).
- **Contract and Golden Test spec:** rules and decisions by Abdulmohsen; text drafted by an AI assistant (work or review chat), approved by Abdulmohsen.
- **Prompts and safety inputs** (`system_v1.txt`, `system_aisa_v1.txt`, `baseline_prompt_v1.txt`, `adversarial_inputs.jsonl`): drafted by an AI assistant (work or review chat), approved by Abdulmohsen.
- **Answer templates** (`answer_templates_v1.json`, `src/skyquery/answer.py`): by an AI assistant (work chat), approved by Abdulmohsen.
- **Scripts** (`N10_template_check.ipynb`, eval dummy files, `build_csv.py` converted from Ziyad's notebook, `tools_v1.2.json`, Golden scripts): written by an AI assistant (work or review chat), approved by Abdulmohsen.
- **Agent and app changes of 10 Dec** (`app/agent.py` input check and `raw_outputs`, `app/app.py`, `app/model.py` reading the system prompt without its final newline), **`tests/test_retry.py`**, **`tests/test_system_prompt.py`** and **`eval/generate_outputs_C.py`**: written by an AI assistant (work chat), approved by Abdulmohsen; the agent and app are Ziyad's; approved by Abdulmohsen (pushed in 8170e98); tested by Ziyad on 11 Dec (pytest 98 + 1 skipped, app with 3 requests) and on 12 Dec (pytest 99 passed).
- **`eval/check_C.py`** and the C support in **`eval/n14_errors.py`** (A and B output unchanged): written by an AI assistant (work chat); approved by Abdulmohsen (13 Dec).
- **`training/N10_template_check.ipynb`** (tokenizer revision pinned on 10 Dec) and the reproduction section of `training/N11_model_card.md`: by an AI assistant (work chat), approved by Abdulmohsen.
- **`training/N10_QLoRA_training.ipynb`:** by Abdulelah, AI-assisted (Abdulelah's AI assistant: preparing the QLoRA training code on Colab and reviewing run outputs).
- **Tools and validator** (`src/skyquery/tools.py`, `validator.py`, `tests/`): first version by Ziyad; review, fixes and pytest tests by an AI assistant (work chat), approved by Abdulmohsen (pushed in eabf1c7); diff reviewed and accepted by Ziyad (5 Dec).
- **`eval/eval.py`:** written by an AI assistant (Rayan's); run by Rayan on the dummy files; re-run on the repo modules by an AI assistant (review chat): 46/46.
- **`app/bench_local.py`:** Ziyad's script, modified by an AI assistant (work chat) (repo paths, --model/--out, file hashes, transformers version, perf_counter, p95 label + linear); measurement logic unchanged; approved by Abdulmohsen; Ziyad runs it.
- **Check scripts added 5 Dec** (`data/cross_env_counts.py`, `training/task/jaccard_stats.py`, `training/task/sample_for_review.py`): written by an AI assistant (work chat), approved by Abdulmohsen.
- **This README, the dataset card and the report drafts:** drafted by an AI assistant (work chat); approved by Abdulmohsen; each report section is also reviewed by its owner.
