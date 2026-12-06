# SkyQuery Assistant: Arabic Natural-Language Querying of Aerial Detection Results

SkyQuery Assistant is an Arabic chat assistant that runs locally in Streamlit, with a right-to-left layout. It helps a drone operator review the results of our object detector after a flight: the operator asks in Modern Standard Arabic or Saudi/Gulf dialect, and the assistant answers from the stored detections, showing the matching rows, the tool call that produced them, and the image with its boxes.

It is the NLP course project (KAUST Academy AI Diploma, Topic 6, Option A) of team **SkyQuery**. It extends our AI251P Applied Computer Vision capstone, **CrossDomainAerial**, which detects people and vehicles in drone images of sea scenes (SeaDronesSee) and urban scenes (UAVDT) with a frozen YOLO11n detector.

## How it works

One request, one model call:

1. **App:** the operator types one Arabic request.
2. **Prompt:** one shared function (`src/skyquery/render.py`) builds the system prompt, the five tool schemas and the request with the Qwen3 chat template, with thinking mode off.
3. **Model (the only trained part):** Qwen3-1.7B with a QLoRA adapter, run as GGUF Q4_K_M on CPU through llama-cpp-python. It outputs exactly one `<tool_call>` or a short Arabic text (no tool, a clarifying question, or a value that is not allowed).
4. **Parser and validator:** checks the JSON, the schema, the class and environment values, the stored confidence thresholds (sea 0.20, urban 0.05), and `limit ≤ 50`. It retries once on invalid JSON.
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
configs/        tool schemas, answer templates, prompts
src/skyquery/   shared code: render.py, tools.py, validator.py, agent.py, answer.py
data/           CSV build script, checks, detections.csv, images.csv, checksums
                (raw P09 predictions stay on the team's Drive, not in this repo)
golden/         Golden Test spec and scripts (the test file itself is committed before training)
training/task/  task-specific training examples and overlap checks
training/aisa/  AISA-AR-FunctionCall subset IDs, revision and conversion script
eval/           evaluation, safety check and latency scripts
results/        result files (every number in the report comes from here)
app/            Streamlit app
docs/           diagram, error analysis, report
```

## How to reproduce

The steps are filled in as each part is finished.

1. **Environment:** `pip install -r requirements.txt` (versions pinned). Tested on Python 3.9.13 (Windows 11, CPU): `python -m pytest -q` gives 85 passed. Streamlit is added with the app (N12); the Colab training run has its own `requirements-train.txt`.
2. **Data:** the CSV files are in `data/`; check them with `python data/check_csv_vs_contract.py data/detections.csv data/images.csv` and `sha256sum -c data/SHA256SUMS` (run inside `data/`). To rebuild them from the raw P09 predictions (team Drive, folder `Joint_StrongerAug` with `sea/` and `urban/`; not in this repo): `python data/build_csv.py <predictions_dir> data/`. The output must match the checksums.
3. **Golden Test:** validate `golden/golden_test.jsonl`: `python golden/validate_golden.py`
4. **Training data:** rebuild and check the task examples and the AISA subset: _[to add]_
5. **Training:** QLoRA on Colab, then merge and convert to GGUF: _[to add]_
6. **Evaluation:** score configurations A, B, C and the GGUF model on the Golden Test: _[to add]_
7. **App:** run the assistant locally on CPU: _[to add]_

## Data and licences

- **AISA-AR-FunctionCall**, pinned revision, Apache-2.0. We publish only the subset IDs and the conversion script.
- **CV detections** are derived from the SeaDronesSee and UAVDT test sets. data/ contains only our detector's predictions (class, confidence, box) and image identifiers; no images or original annotations are redistributed. UAVDT is for research use only; the SeaDronesSee official site states no licence.
  - SeaDronesSee: Varga, L. A., Kiefer, B., Messmer, M. and Zell, A. SeaDronesSee: A Maritime Benchmark for Detecting Humans in Open Water. WACV 2022.
  - UAVDT: Du, D., Qi, Y., Yu, H., Yang, Y., Duan, K., Li, G., Zhang, W., Huang, Q. and Tian, Q. The Unmanned Aerial Vehicle Benchmark: Object Detection and Tracking. ECCV 2018.
- **Task-specific training examples and the Golden Test** are written by an AI assistant: the Golden Test to the team's rules, every item hand-checked and approved by Abdulmohsen; the training examples generated from templates and re-checked by scripts, not yet verified by Abdulmohsen. Details in "Use of AI tools" below and in [`DATASET_CARD.md`](DATASET_CARD.md).

## Use of AI tools

An AI assistant did a large part of the writing and coding. "Work chat" and "review chat" are the two AI assistant conversations the team leader used. Each line says who wrote the item and what a team member checked; the full list is the AI_Log of the team tracker (report Section 10).

- **Golden Test (100 items):** written by an AI assistant (work and review chats) to the team's rules; every item hand-checked and approved by Abdulmohsen; independent check: Abdulelah's manual blind labels on a stratified 50-item subset + Ziyad's adjudication. A first blind labelling of all 100 items made with AI was rejected and not used.
- **Task-specific training examples (300):** generated from templates and re-checked by scripts by an AI assistant (work chat); not yet verified by Abdulmohsen. A 25-row read-through and a full grammar pass were done by an AI assistant; not verified by Abdulmohsen.
- **Null audit (30 AISA rows):** labelled by an AI assistant (review chat); the 6 y rows verified by Abdulmohsen (5 Dec); the 24 n rows not re-checked (they cannot change the decision).
- **Contract and Golden Test spec:** rules and decisions by Abdulmohsen; text drafted by an AI assistant (work or review chat), approved by Abdulmohsen.
- **Prompts and safety inputs** (`system_v1.txt`, `system_aisa_v1.txt`, `baseline_prompt_v1.txt`, `adversarial_inputs.jsonl`): drafted by an AI assistant (work or review chat), approved by Abdulmohsen.
- **Answer templates** (`answer_templates_v1.json`, `src/skyquery/answer.py`): by an AI assistant (work chat), approved by Abdulmohsen.
- **Scripts** (`N10_template_check.ipynb`, eval dummy files, `build_csv.py` converted from Ziyad's notebook, `tools_v1.2.json`, Golden scripts): written by an AI assistant (work or review chat), approved by Abdulmohsen.
- **Tools and validator** (`src/skyquery/tools.py`, `validator.py`, `tests/`): first version by Ziyad; review, fixes and pytest tests by an AI assistant (work chat), approved by Abdulmohsen (pushed in eabf1c7); diff reviewed and accepted by Ziyad (5 Dec).
- **`eval/eval.py`:** written by an AI assistant (Rayan's); run by Rayan on the dummy files; re-run on the repo modules by an AI assistant (review chat): 46/46.
- **`app/bench_local.py`:** Ziyad's script, modified by an AI assistant (work chat) (repo paths, --model/--out, file hashes, transformers version, perf_counter, p95 label + linear); measurement logic unchanged; approved by Abdulmohsen; Ziyad runs it.
- **Check scripts added 5 Dec** (`data/cross_env_counts.py`, `training/task/jaccard_stats.py`, `training/task/sample_for_review.py`): written by an AI assistant (work chat), approved by Abdulmohsen.
- **This README, the dataset card and the report drafts:** drafted by an AI assistant (work chat); approved by Abdulmohsen; each report section is also reviewed by its owner.
