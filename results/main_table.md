# Main results (golden/golden_test.jsonl)

Each cell: % (correct/n). e2e is measured for agent runs only.

| config | valid_json | schema_ok | tool_selection | argument_acc | exact_match | no_call_correct | e2e_success |
|---|---|---|---|---|---|---|---|
| A | 99.0 (99/100) | 93.3 (70/75) | 78.1 (50/64) | 66.4 (75/113) | 56.0 (56/100) | 55.6 (20/36) | — |
| B | 100.0 (100/100) | 93.9 (62/66) | 81.2 (52/64) | 84.6 (77/91) | 75.0 (75/100) | 75.0 (27/36) | — |
| C (first attempt) | 100.0 (100/100) | 91.4 (64/70) | 85.9 (55/64) | 82.8 (77/93) | 73.0 (73/100) | 72.2 (26/36) | 73.0 (73/100) |
| C (after 1 retry) | 100.0 (100/100) | 98.6 (68/69) | 84.4 (54/64) | 83.5 (76/91) | 74.0 (74/100) | 72.2 (26/36) | 74.0 (74/100) |

## Retry (agent runs)

| config | retried | rescued | schema_violating_executed | numbers_not_from_csv |
|---|---|---|---|---|
| C | 6 | 1 | 0 | 2 |

## Paired comparison on exact_match (exact McNemar)

| from → to | n | W→R | R→W | gain (points) | p | W→R ids | R→W ids |
|---|---|---|---|---|---|---|---|
| A → B | 100 | 22 | 3 | +19.0 | 0.000 | GT-003, GT-004, GT-006, GT-008, GT-009, GT-016, GT-017, GT-022, GT-036, GT-049, GT-050, GT-053, GT-054, GT-056, GT-057, GT-082, GT-083, GT-085, GT-088, GT-092, GT-098, GT-099 | GT-031, GT-040, GT-095 |
| B → C | 100 | 6 | 7 | -1.0 | 1.000 | GT-001, GT-025, GT-029, GT-081, GT-094, GT-100 | GT-003, GT-053, GT-054, GT-083, GT-088, GT-089, GT-099 |
| A → C | 100 | 22 | 4 | +18.0 | 0.001 | GT-001, GT-004, GT-006, GT-008, GT-009, GT-016, GT-017, GT-022, GT-025, GT-029, GT-036, GT-049, GT-050, GT-056, GT-057, GT-081, GT-082, GT-085, GT-092, GT-094, GT-098, GT-100 | GT-031, GT-040, GT-089, GT-095 |
