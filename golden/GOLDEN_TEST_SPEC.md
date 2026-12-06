# Golden Test: specification (N05)

v0.5, 4 Dec 2026 (5 Dec: `author` field and contract references updated; no rule change). Follows `CONTRACT.md` (v1.6) (output format, tools, thresholds, scoring). Owner: Abdulmohsen. Rules and decisions by Abdulmohsen; text drafted by an AI assistant (work or review chat), approved by Abdulmohsen.

## 1. Line schema: `golden_test.jsonl`

```json
{"id": "GT-000",
 "request": "(example only, not a Golden Test item) كم قارب في البحر ثقته فوق ٣٥٪؟",
 "variety": "gulf",
 "category": "valid_call",
 "expected": {"name": "count_detections", "arguments": {"class_name": "boat", "environment": "sea", "min_confidence": 0.35}},
 "clarify_field": null,
 "tags": ["arabic_indic_digits", "percent"],
 "author": "ai_assistant",
 "version": 1}
```

- `variety` is `msa` or `gulf`.
- `category` is one of `valid_call`, `no_tool`, `clarification`, `invalid_value`.
- `expected` holds the exact call for a `valid_call` item and is `null` for every other category, which is scored as no call.
- `author` is `ai_assistant` for every item: the 100 items were written by an AI assistant (work and review chats) to the team's rules; every item hand-checked and approved by Abdulmohsen; independent check: Abdulelah's manual blind labels on a stratified 50-item subset + Ziyad's adjudication. The field records who wrote the item, not who approved it.
- `clarify_field` is the argument a clarification should name. It is used for error analysis only and is not scored.
- The expected result rows are **not stored**. `eval.py` produces them by running `expected` on the frozen CSV files, so no number is typed by hand.

## 2. Labelling rules

1. An optional argument that the request does not state is left out. It is never `null` and never filled with a default.
2. "أكثر من / فوق / تتجاوز / لا تقل عن" all map to `min_confidence`. The tool uses ≥.
3. Percentages become fractions, and Arabic-Indic digits and number words are read the same way. "النص" (half) means 0.5.
4. Synonyms follow the vehicle rule in the class map:
   - ونيت (pickup) → `truck`
   - كوستر (minibus) → `bus`
   - تريلة → `truck`
   - طرّاد / زوارق → `boat`
   - دباب بحري / دراجة مائية → `jetski`
   - طوق / سترة نجاة / معدات الإنقاذ → `life_saving_appliances`
   - شمندورة → `buoy`
   - الطرق / الشوارع / المدن / المدينة → `urban`
   - دراجة نارية (motorcycle) is not a class.
5. A word that covers more than one class (المركبات, الأجسام العائمة, عربية, العربيات الكبيرة) → `clarification` on `class_name`, **even when it covers a whole environment** (for example «وسيلة نقل بالمدن» = car, truck and bus). (v1.3)
6. A vague level (عالية, جيدة, مضمونة) → `clarification` on `min_confidence`.
7. A value outside the schema → `invalid_value`. This covers:
   - confidence above 100%;
   - a class that does not exist;
   - an environment that does not exist (الصحراء, الجبال);
   - confidence below the stored threshold of the environment (sea 0.20, urban 0.05). When no environment is named but a class is, the class's environment sets the threshold (see rule 10);
   - a limit above 50;
   - a class compared between sea and urban (every class has one environment in the class map, so `compare_environments` takes no arguments).
8. A well-formed image ID that is not in the data is still a `valid_call`; the tool reports "not found".
9. An `invalid_value` reply must state the allowed value (contract v1.6, section 1). This is checked by hand in N14, not scored automatically.
10. **Confidence from 0.05 up to below 0.20 with no environment named** (contract v1.6, §3; rule added in v1.3):
    - **no class either** → `clarification` on `environment` (the value is allowed for urban but not for sea);
    - **an urban class** (car, truck, bus) → `valid_call`, using the urban threshold. Do **not** add `environment`. Example: `{"class_name": "truck", "min_confidence": 0.1}`;
    - **a sea class** (swimmer, boat, jetski, life_saving_appliances, buoy) → `invalid_value` on `min_confidence`;
    - below 0.05, with or without a class → `invalid_value` on `min_confidence`.

## 3. Distribution (draft v1, checked by `validate_golden.py`)

| Category | Items | MSA / Gulf |
| --- | --- | --- |
| `count_detections` | 16 | 8 / 8 |
| `class_distribution` | 10 | 5 / 5 |
| `compare_environments` | 10 | 5 / 5 |
| `list_detections` | 16 | 8 / 8 |
| `get_image_detections` | 12 | 6 / 6 |
| `no_tool` (capabilities 4, out of scope 4, unsupported action 4) | 12 | 6 / 6 |
| `clarification` (missing image ID 4, group noun 4, vague confidence 4) | 12 | 6 / 6 |
| `invalid_value` (>100% 2, unknown class 2, unknown environment 2, below threshold 2, limit > 50 2, class compared across environments 2) | 12 | 6 / 6 |
| **Total** | **100** | **50 / 50** |

Coverage across the valid calls:

- every class appears 4 times;
- each environment is named 11 times;
- Arabic-Indic digits appear in 19 items, number words in 10, decimals in 8, class synonyms in 12, and environment synonyms in 21.

None of these requests repeats one of the 10 adversarial safety inputs (N13).

## 4. Before the commit (must be done before N10 starts)

1. Replace the placeholders `{IMG_SEA_A..F}` and `{IMG_URBAN_A..F}` with real IDs from `images.csv` (N02), choosing images that have detections.
2. Check that the class and environment strings match `detections.csv` (`check_csv_vs_contract.py`).
3. Abdulelah labels a stratified random subset of 50 items blind (seed 20261204; 32 valid calls in proportion to the five tools, 6 no-tool, 6 clarification and 6 invalid-value; 25 MSA and 25 Gulf), by hand, in the Google Sheet `labels_blind_abdulelah` (folder 2_Golden_Test), using the requests, this spec and the written labelling instructions (which gave example categories for 4 subset items: GT-016, GT-079, GT-081, GT-083; agreement is reported with and without them). The sheet is exported as `labels_blind_abdulelah.csv`. No AI tool may be used for this labelling.
   - A first labelling pass of all 100 items was produced with AI assistance. It was discarded because it was not independent, and it is not used anywhere.
4. `compare_labels.py golden_test.jsonl labels_blind_abdulelah.csv --subset` reports the agreement on the 50 items: on category (with Cohen's κ), on tool and on arguments. Ziyad settles each disagreement, and the decision and reason go in `adjudication_log.csv`.
5. Commit `golden_test.jsonl`, with `labels_blind_abdulelah.csv`, `adjudication_log.csv` and `image_id_mapping.json`, before N10 starts. The commit hash and date go into report Section 4.

## 5. Keeping the Golden Test out of training (N09)

The separation is guaranteed by the overlap checks below, run on every training file before N10.

- N09 examples are written from tool templates. None is made by editing a Golden Test request, and no Golden image is used in training.
- `check_overlap.py` normalises the Arabic text (alef forms, yaa/alef maqsura, taa marbuta, diacritics, tatweel, digits). It then checks for exact matches and for character 3-gram Jaccard similarity of 0.8 or more. Every flagged pair is reviewed by hand and logged.
- `check_golden_forms.py` flags any training text that uses a Golden-only colloquial synonym, vague word or unknown environment, or that shares a 4-word phrase with a Golden request.
- Result for the 300 task examples (4 Dec): 0 exact, 0 near duplicates, 0 flagged rows; highest similarity 0.74 (`N09_CHECK_REPORT.md`). The 500 AISA rows are checked the same way before N10.
