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

The full rules are in [`CONTRACT.md`](CONTRACT.md) (v1.4).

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
| Abdulmohsen Alharthi (team leader) | Golden Test; task-specific training data; answer templates; dataset card and README; system design; report review and submission |
| Ziyad Almutairi | CSV data from the CV predictions; tools and validator; local GGUF run; agent and Streamlit app; demo video |
| Rayan Alsulami | Evaluation script; prompted baseline; fine-tuned and full-system evaluation; safety check; error analysis |
| Abdulelah Alkhamis | CV prediction verification; AISA data subset and conversion; QLoRA training; GGUF conversion and Hugging Face release; Golden Test adjudication |

This table is updated at the end with what each member actually did.

## Repository layout

```
configs/        tool schemas, answer templates, prompts
src/skyquery/   shared code: render.py, tools.py, validator.py, agent.py, answer.py
data/           CSV build script, checks, detections.csv, images.csv, checksums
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

1. **Environment:** `pip install -r requirements.txt` (versions pinned): _[to add]_
2. **Data:** build and check the CSV files from the CV predictions: _[to add]_
3. **Golden Test:** validate `golden/golden_test.jsonl`: `python golden/validate_golden.py`
4. **Training data:** rebuild and check the task examples and the AISA subset: _[to add]_
5. **Training:** QLoRA on Colab, then merge and convert to GGUF: _[to add]_
6. **Evaluation:** score configurations A, B, C and the GGUF model on the Golden Test: _[to add]_
7. **App:** run the assistant locally on CPU: _[to add]_

## Data and licences

- **AISA-AR-FunctionCall**, pinned revision, Apache-2.0. We publish only the subset IDs and the conversion script.
- **CV detections** are derived from the SeaDronesSee and UAVDT test sets: _[licences to add]_. The images are not redistributed.
- **Task-specific training examples and the Golden Test** are written by the team. See [`DATASET_CARD.md`](DATASET_CARD.md) _[to add]_.

## Use of AI tools

An AI assistant was used for three things:

1. **Golden Test wording.** It drafted the item wordings to the team's rules. The team defined the categories, distribution, labelling rules and edge cases, such as dialect synonyms, collective terms and thresholds.
2. **Training examples.** It generated the task-specific training examples from the team's templates.
3. **Scripts and documents.** It helped write scripts and documents: checks, templates, this README and the report text.

The team reviewed and approved all of it:

- The team leader reviewed and edited every Golden item. A second member (Rayan) labelled all 100 blind, and Abdulelah adjudicated the disagreements.
- The team reviewed the training examples by sample and checked them automatically against the Golden Test.
- The team reviewed and tested every script and text before use.
