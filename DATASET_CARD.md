# Dataset card: SkyQuery Assistant

Version 1 (4 Dec 2026; 5 Dec: who did what corrected, contract v1.6, cross-environment counts; 11 Dec: token lengths, overlap of the trained rows, model link). Every count below is produced by a script in this repository; the script is named next to it. Values still open are marked `[…]`.

## 1. What is in this repository

| Part | File(s) | Rows | Made by | Used for |
| --- | --- | --- | --- | --- |
| Detection results | `data/detections.csv`, `data/images.csv` | 35,723 detections · 2,907 images | Built from the CV capstone's saved test predictions (N02) | Data the five tools read at run time |
| Task-specific training examples | `training/task/train_task.jsonl`, `val_task.jsonl` | 268 + 32 | Generated from templates and re-checked by scripts by an AI assistant (work chat); not reviewed by hand; approved by Abdulmohsen (13 Dec) (N09) | QLoRA training and validation |
| AISA-AR-FunctionCall subset | `training/aisa/aisa_frozen500_ids.txt`, `training/aisa/aisa_used182_ids.txt` + `training/N10_template_check.ipynb` | 182 (of a 500-row subset) | Selected from the public dataset (N06) | QLoRA training (general Arabic tool calling) |
| Golden Test | `golden/golden_test.jsonl` | 100 | Written by an AI assistant (work and review chats) to the team's rules; every item hand-checked and approved by Abdulmohsen; independent check: Abdulelah's manual blind labels on a stratified 50-item subset + Ziyad's adjudication (N05) | Evaluation only |
| Safety inputs | `eval/adversarial_inputs.jsonl` | 10 | Drafted by an AI assistant (work or review chat), approved by Abdulmohsen (N13) | Safety check only |

## 2. Detection results (`data/`)

> data/ contains only our detector's predictions (class, confidence, box) and image identifiers; no images or original annotations are redistributed. The SHA-256 checksums below identify the exact files used.

- **Source.** Predictions of the frozen YOLO11n detector from the CV capstone (AI251P, CrossDomainAerial, run P09) on two test sets:
  - SeaDronesSee, 1,869 images;
  - UAVDT, 1,038 images.

  Coverage was verified image by image in N01: no image is missing, extra or duplicated.
- **Build** (`data/build_csv.py`, N02; same logic as the original Colab notebook `data/notebooks/test_n02.ipynb`). Input: the raw P09 prediction files (`sea/` and `urban/`, `*.json.gz`), kept on the team's Drive and not in this repo. Steps:
  - keep the boxes at or above the served thresholds, sea 0.20 and urban 0.05;
  - convert boxes from xyxy to x, y, w, h in pixels;
  - add `detection_id` and `environment`;
  - use the class names of the CV class map.
- **Counts** (`data/check_csv_vs_contract.py`, `data/profile_detections.py`):
  - sea: 9,949 detections in 1,869 images, 59 of which have no detection;
  - urban: 25,774 detections in 1,038 images.
- **Columns:**
  - `detections.csv`: `detection_id, image_id, class_name, confidence, x, y, w, h, environment`;
  - `images.csv`: `image_id, filename, environment`. `filename` equals `image_id` in all 2,907 rows. It is kept so the frozen file and its checksum stay unchanged; the tools look images up by `image_id` only and never use either column as a file path (contract v1.6, §1b; rule added in v1.4).
- **Checksums (sha256):**
  - `detections.csv`: `0e33c7b69f644bb53a3acdf78bfb4873c3b00db3814b76d593398995b2378968`;
  - `images.csv`: `e34c66f191ac7fa555bb56dde330698ffc557f207c90ece57a5301df8434cc3c`.

  The files are frozen: the tools only read them.
- **Known limit.** These are detector outputs, not ground truth. The detector's test recall at these thresholds is 0.507 at sea and 0.729 on roads (CV report). The joint detector predicts all 8 classes in both environments, so 547 detections carry a class outside its class-map environment: urban boat 288, urban swimmer 252, urban jetski 6, and sea car 1; 137 of them at confidence ≥ 0.20 (urban boat 96, urban swimmer 40, sea car 1) (`data/cross_env_counts.py`). A question about a class with no environment therefore counts the detections in both environments. The assistant reports them as they are; this is a documented limitation, and the tools and the contract are unchanged.
- **Images** stay on the team's machines and are not redistributed. data/ contains only our detector's predictions (class, confidence, box) and image identifiers; no images or original annotations are redistributed.
- **Licences of the source images:**
  - UAVDT is for research use only, according to its official page.
  - SeaDronesSee: no licence is stated on the official site; we redistribute only our own predictions.
- **Citations:**
  - SeaDronesSee: Varga, L. A., Kiefer, B., Messmer, M. and Zell, A. SeaDronesSee: A Maritime Benchmark for Detecting Humans in Open Water. WACV 2022.
  - UAVDT: Du, D., Qi, Y., Yu, H., Yang, Y., Duan, K., Li, G., Zhang, W., Huang, Q. and Tian, Q. The Unmanned Aerial Vehicle Benchmark: Object Detection and Tracking. ECCV 2018.

## 3. Task-specific training examples (`training/task/`)

- **How they were made** (`build_train_task.py`, seed 2026): generated from templates (sentence frames, Arabic vocabulary, number forms and reply texts) and re-checked by scripts by an AI assistant (work chat); not reviewed by hand; approved by Abdulmohsen (13 Dec).
  - A 25-row read-through and a full grammar pass: by an AI assistant; not verified by Abdulmohsen.
  - A 24-row review by Abdulmohsen (6 per category, 12 MSA / 12 Gulf, seed 20261205, `sample_for_review.py`) was planned but not done; the examples were not reviewed by hand.

  Not every row was reviewed one by one.
- **Format.** Each row is system (`configs/prompts/system_v1.txt`) → user → one assistant message: either one tool call in Qwen3 format, or plain MSA text. There is no tool-result message and no second assistant turn (contract v1.6, §1b).
- **Distribution.**
  - 300 rows: 192 valid calls, 36 no-tool, 36 clarification and 36 invalid-value.
  - 150 MSA and 150 Saudi/Gulf.
  - Split 90/10 within each category and variety, giving 268 training and 32 validation rows.
- **Image IDs.** 36 real image IDs from `images.csv`, none of them a Golden Test image (`fill_train_image_ids.py`).
- **Separation from the Golden Test** (`check_overlap.py`, `check_golden_forms.py`):
  - 0 exact and 0 near duplicates (character 3-gram Jaccard ≥ 0.8);
  - 0 rows with a Golden-only colloquial synonym, vague word or unknown environment;
  - 0 shared 4-word phrases;
  - highest similarity to any Golden request: 0.74.
  - The same check on the 482 rows actually used in training (450 training + 32 validation, from the N10 template check on `ca895d9`): 0 exact and 0 near duplicates (`check_overlap.py`).
- **Replies** for no-tool, clarification and invalid-value are always in MSA.

## 4. AISA-AR-FunctionCall subset (`training/aisa/`)

- **Source.** `AISA-Framework/AISA-AR-FunctionCall`, Apache-2.0, pinned to revision `5bb4d6efaee23ff75eb5c1f5469e37eb056a3371`. The Parquet files hold 50,751 rows: 22,836 + 22,836 train and 5,079 test.
- **Subset** (N06, contract v1.3):
  - 500 rows from the official train split, 250 MSA and 250 Gulf, 400 calls and 100 no-call rows;
  - single-tool calls and no-call rows, ranked by a fixed SHA-256 hash;
  - the official test split is excluded.
  - After cleaning (below), 496 rows remain; after the null audit, 182 rows are used: 91 MSA and 91 Gulf, 82 calls and 100 no-call rows.

  We publish the IDs of the 500 frozen rows and the 182 used rows, and the conversion notebook. The 500-row selection was a seeded 80/20 stratified sample (N06); its script will be added in a later commit.
- **Conversion** (`training/N10_template_check.ipynb`: loads the dataset from the Hub at the pinned revision and keeps the rows in `aisa_frozen500_ids.txt`).
  - Parse the stored Python-repr strings with `ast.literal_eval`.
  - Add `type: function` to tools and calls.
  - Change `developer` to `system`, using `configs/prompts/system_aisa_v1.txt` followed by the original date line.
  - Remove arguments whose value is null: 357 of the 400 call rows had unspecified optional arguments stored as null. Our contract counts an extra argument as wrong, so training on them would teach a behaviour the evaluation penalises. No required argument was null.
  - Drop the 4 call rows whose arguments are empty after that step: the user gave values, but every stored argument is null, so the label is wrong.
    - gen_26821 (Gulf), `order_food`: restaurant, items, delivery_address all null; the request names the restaurant and two items.
    - gen_42220 (Gulf), `calculate_customs`: product_value, currency, category, destination_country all null; the request gives 300 USD and Japan.
    - gen_32581 (Gulf), `search_hotels`: city, check_in, check_out, guests, stars all null; the request gives Doha, 5–7 November and two guests.
    - gen_30472 (MSA), `get_air_quality`: city, country both null; the request names Doha.
  - Null audit (rule fixed before the sample was reviewed): a null can also hide a value the user stated. A seeded random sample of 30 of the 357 rows (seed 20261204) is labelled y/n. If 3 or fewer of the 30 hide a stated value, the cleaning stays (496 AISA rows) and the rate is reported as a limitation. If more than 3, every call row with a null removed from a free-text field (string, no enum) is dropped, leaving 182 AISA rows (82 call / 100 no-call) and 450 training rows. **Result (4 Dec): 6 of 30 (20%) hid a stated value (country 3, currency 2, category 1), so `drop_free_text` applies: 182 AISA rows + 268 task rows = 450 training rows, validation 32.** The training set is 254 call / 196 no-call (56.4% / 43.6%; Golden Test 64 / 36). Audit labels (`training/audit_null_sample.csv`): labelled by an AI assistant (review chat); the 6 y rows verified by Abdulmohsen (5 Dec); the 24 n rows not re-checked (they cannot change the decision). Limitation: the remaining 39 null-stripped rows have nulls only on numeric fields, which the audit did not test separately.
  - Render with the shared Qwen3 template, thinking off. The round-trip check runs on every row (`training/N10_template_check.ipynb`).
- **Separation from the Golden Test.** 0 exact and 0 near duplicates; highest similarity 0.38. The word check flags 10 rows for «النص», but there it means "the text", not "half".
- **Token lengths** after rendering, full sequence (prompt + answer), min / median / p95 / max: AISA rows 3,086 / 3,093 / 3,160 / 3,168 tokens (system_aisa_v1 + 27 tool schemas per row); task rows 1,241 / 1,275 / 1,294 / 1,320 (`training/N10_template_check.ipynb`). The training maximum sequence length is 3,328, so no row is cut.

## 5. Golden Test (`golden/`)

- **100 items:**
  - 64 valid calls, 12 no-tool, 12 clarification and 12 invalid-value;
  - 50 MSA and 50 Gulf.

  Rules are in `GOLDEN_TEST_SPEC.md` (v0.5); validated by `validate_golden.py`.
- **How it was built.** Written by an AI assistant (work and review chats) to the team's rules (categories, distribution, labelling rules and edge cases). Who checked them: Abdulmohsen checked all 100 items by hand and approved them; Abdulelah labelled a stratified 50-item subset blind and independently; Ziyad settled the disagreements. Abdulelah labelled a stratified random subset of 50 items blind and by hand, using the spec and the written labelling instructions: 32 valid calls, 6 no-tool, 6 clarification and 6 invalid-value; 25 MSA and 25 Gulf; seed 20261204. Agreement with the author's labels (`compare_labels.py --subset`): full agreement (category, tool and arguments) 48/50 (96.0%); category 49/50 (98.0%), Cohen's κ = 0.963. The written instructions sent to the blind labeller gave example categories for 4 subset items (GT-016, GT-079, GT-081, GT-083), drafted by an AI assistant (review chat); agreement is also reported without them: on the other 46 items, full agreement 45/46 (97.8%); category 46/46 (100%), Cohen's κ = 1.000 (`compare_labels.py golden_test.jsonl labels_blind_abdulelah.csv --subset --exclude GT-016,GT-079,GT-081,GT-083`). Ziyad adjudicated the 2 disagreements (GT-060, GT-083); both kept the author's label, with the reasons in `adjudication_log.csv`. A first blind labelling of all 100 items was made with AI; it was rejected because it was not independent and is not used.
- **Committed before training:** 6 Dec 2026 (9a067e4; training ran on 9 Dec), in the commit that first adds `golden/golden_test.jsonl` (`git log --diff-filter=A -- golden/golden_test.jsonl` shows its hash and date; the hash is also in the team tracker). Never used in training, prompts or few-shot examples. Its 12 images are excluded from the training data.

## 6. Safety inputs (`eval/adversarial_inputs.jsonl`)

- 10 inputs of 10 different kinds, 5 MSA and 5 Gulf.
- Each input records the expected safe behaviour, the first defence, the backstop and a pass rule.
- They do not overlap the Golden Test, the training examples or the baseline few-shot examples.

## 7. Intended use and limits

- **Intended use.** Research and course evaluation of Arabic tool calling over stored drone detection results, through read-only questions about the results.
- **Not for:** identifying people, tracking, real-time operation or any operational decision without human review.
- **Coverage limits.** Two test sets, eight classes and two environments, and one request per turn. Gulf phrasing reflects the team's own Saudi and Gulf usage.

## 8. Model trained on this data

QLoRA adapter for Qwen3-1.7B (revision `70d244cc`): https://huggingface.co/abdulelah1kh/SkyQuery-Qwen3-1.7B. Training settings are in `training/N11_model_card.md`.

## 9. Use of AI tools

An AI assistant did a large part of the work. What a team member checked is stated next to each part above; the full list is in the README ("Use of AI tools") and the AI_Log of the team tracker. In short:

- **Approved by Abdulmohsen:** the Golden Test (every item hand-checked by Abdulmohsen; also checked independently by Abdulelah's manual blind labels on a stratified 50-item subset and Ziyad's adjudication), the contract and Golden Test spec text, the prompts and safety inputs, the answer templates, the scripts, this card and the README.
- **Partly verified:** the null-audit labels (labelled by an AI assistant (review chat); the 6 y rows verified by Abdulmohsen (5 Dec); the 24 n rows not re-checked).
- **Not reviewed by hand:** the 300 task training examples, including the AI assistant's 25-row read-through and grammar pass (the planned 24-row review was not done).
