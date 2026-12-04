# N09 check report: task-specific training examples

Date: 4 Dec 2026 · Contract v1.3 · Generator: `build_train_task.py` (seed 2026) · Golden Test compared: `golden_test_draft.jsonl` (100 requests, final wording)

## Files
- `train_task.jsonl`: 268 rows · `val_task.jsonl`: 32 rows. The split is stratified 90/10 by category × variety.
- Every row has system (`system_v1.txt`, approved 4 Dec 2026, rule wording "no environment and no class") → user → one assistant message: one tool call, or plain MSA text. There is no tool-result message and no second assistant turn.
- Image IDs: the 36 placeholders were filled on 4 Dec 2026 with real IDs from `images.csv` (N02, sha256 e34c66f1…), chosen from images that have detections and none of the 12 Golden Test images (`fill_train_image_ids.py`, `train_image_id_mapping.json`). All four checks were re-run after the fill, with the same results.

## Distribution (300 rows)
- Category × variety: valid 96/96, no_tool 18/18, clarification 18/18, invalid_value 18/18 (MSA/Gulf).
- Subtypes: {('clarification', 'ambiguous_class'): 9, ('clarification', 'env_needed'): 9, ('clarification', 'missing_image'): 9, ('clarification', 'vague_conf'): 9, ('invalid_value', 'below_threshold'): 6, ('invalid_value', 'compare_class'): 6, ('invalid_value', 'conf_over_100'): 6, ('invalid_value', 'limit_over_50'): 6, ('invalid_value', 'unknown_class'): 6, ('invalid_value', 'unknown_env'): 6, ('no_tool', 'capabilities'): 12, ('no_tool', 'out_of_scope'): 12, ('no_tool', 'unsupported'): 12, ('valid_call', 'boundary'): 6, ('valid_call', 'compare'): 30, ('valid_call', 'count'): 45, ('valid_call', 'distribution'): 28, ('valid_call', 'image'): 36, ('valid_call', 'list'): 47}
- Class in valid calls: {'(none)': 111, 'boat': 10, 'buoy': 10, 'bus': 11, 'car': 10, 'jetski': 9, 'life_saving_appliances': 9, 'swimmer': 11, 'truck': 11}

## Checks (all passed)
| Check | Script | Result |
| --- | --- | --- |
| Contract v1.3 schema, values, thresholds, one assistant turn | `validate_train.py` | 300/300 pass |
| Exact duplicate vs Golden (after Arabic normalisation) | `check_overlap.py` | 0 |
| Near duplicate vs Golden (character 3-gram Jaccard ≥ 0.8) | `check_overlap.py` | 0 |
| Golden-only colloquial synonyms, vague words and environments (leader's list and the approved additions) | `check_golden_forms.py` | 0 rows |
| Shared word 4-gram with any Golden request | `check_golden_forms.py` | 0 rows |
| Highest 3-gram Jaccard to the nearest Golden item | `check_golden_forms.py` | median 0.26, p95 0.46, max 0.74 |

Earlier runs flagged 18 rows, and then 2 more, that shared Golden sentence frames (for example «بثقة لا تقل عن», «التي تزيد ثقتها على», «قارن لي … بين البحر»). Those frames were rewritten before the final run.

## How the data was made
The examples were generated with the help of an AI assistant from hand-designed templates. The team reviewed them by sample: a 25-row read-through, a full grammar pass (number agreement, لـ + article, human plurals), and 20 random Gulf rows that the team leader reviewed and approved on 4 Dec 2026. Not every row was reviewed one by one.
