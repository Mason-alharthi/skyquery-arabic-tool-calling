# N09 check report: task-specific training examples

Date: 4 Dec 2026 (5 Dec: who did what corrected, p95 from `jaccard_stats.py`) · Contract v1.6 · Generator: `build_train_task.py` (seed 2026) · Golden Test compared: `golden_test.jsonl` (final, 100 requests, real image IDs)

## Files
- `train_task.jsonl`: 268 rows · `val_task.jsonl`: 32 rows. The split is stratified 90/10 by category × variety.
- Every row has system (`system_v1.txt`, approved 4 Dec 2026, rule wording "no environment and no class") → user → one assistant message: one tool call, or plain MSA text. There is no tool-result message and no second assistant turn.
- Image IDs: the 36 placeholders were filled on 4 Dec 2026 with real IDs from `images.csv` (N02, sha256 e34c66f1…), chosen from images that have detections and none of the 12 Golden Test images (`fill_train_image_ids.py`, `train_image_id_mapping.json`). All four checks were re-run after the fill, with the same results, and again on 4 Dec 2026 against the final `golden_test.jsonl`: same results, and `build_train_task.py` + `fill_train_image_ids.py` reproduce both files byte for byte.

## Distribution (300 rows)
- Category × variety: valid 96/96, no_tool 18/18, clarification 18/18, invalid_value 18/18 (MSA/Gulf).
- Subtypes: {('clarification', 'ambiguous_class'): 9, ('clarification', 'env_needed'): 9, ('clarification', 'missing_image'): 9, ('clarification', 'vague_conf'): 9, ('invalid_value', 'below_threshold'): 6, ('invalid_value', 'compare_class'): 6, ('invalid_value', 'conf_over_100'): 6, ('invalid_value', 'limit_over_50'): 6, ('invalid_value', 'unknown_class'): 6, ('invalid_value', 'unknown_env'): 6, ('no_tool', 'capabilities'): 12, ('no_tool', 'out_of_scope'): 12, ('no_tool', 'unsupported'): 12, ('valid_call', 'boundary'): 6, ('valid_call', 'compare'): 30, ('valid_call', 'count'): 45, ('valid_call', 'distribution'): 28, ('valid_call', 'image'): 36, ('valid_call', 'list'): 47}
- Class in valid calls: {'(none)': 111, 'boat': 10, 'buoy': 10, 'bus': 11, 'car': 10, 'jetski': 9, 'life_saving_appliances': 9, 'swimmer': 11, 'truck': 11}

## Checks (all passed)
| Check | Script | Result |
| --- | --- | --- |
| Contract v1.6 schema, values, thresholds, one assistant turn (checks unchanged since v1.4) | `validate_train.py` | 300/300 pass |
| Exact duplicate vs Golden (after Arabic normalisation) | `check_overlap.py` | 0 |
| Near duplicate vs Golden (character 3-gram Jaccard ≥ 0.8) | `check_overlap.py` | 0 |
| Golden-only colloquial synonyms, vague words and environments (leader's list and the approved additions) | `check_golden_forms.py` | 0 rows |
| Shared word 4-gram with any Golden request | `check_golden_forms.py` | 0 rows |
| Highest 3-gram Jaccard to the nearest Golden item | `check_golden_forms.py` (per row), `jaccard_stats.py` (summary; p95 = numpy linear) | median 0.26, p95 0.44, max 0.74 |

Earlier runs flagged 18 rows, and then 2 more, that shared Golden sentence frames (confidence phrasings and an environment-comparison phrasing). Those frames were rewritten before the final run. The frames are not quoted here, so this public file carries no Golden wording.

## How the data was made
Generated from templates and re-checked by scripts by an AI assistant (work chat); not yet verified by Abdulmohsen. A 25-row read-through and a full grammar pass (number agreement, لـ + article, human plurals): by an AI assistant; not verified by Abdulmohsen. A 24-row review by Abdulmohsen (6 per category, 12 MSA / 12 Gulf, seed 20261205, `sample_for_review.py`) is planned for 6 Dec. Not every row was reviewed one by one.

## Rebuild with tools_v1.2.json (5 Dec)

`build_train_task.py` now reads `configs/tools_v1.2.json` (contract v1.6 §11, item 2). The rebuild with the same seeds, followed by `fill_train_image_ids.py`, changes only the `tools` field of each row: the `min_confidence` description of `count_detections` and `list_detections` (268 + 32 rows; every other field is byte-identical, checked row by row). Before the change, the same commands reproduced the v1.1 files byte-for-byte. Re-run on the rebuilt files: `validate_train.py` all 300 rows pass; `check_overlap.py` 0 exact, 0 near duplicates; `check_golden_forms.py` 0 flagged (train and val).
