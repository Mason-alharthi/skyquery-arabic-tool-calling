---
base_model: Qwen/Qwen3-1.7B
library_name: peft
pipeline_tag: text-generation
language:
- ar
tags:
- qlora
- tool-calling
- skyquery
datasets:
- AISA-Framework/AISA-AR-FunctionCall
---

# SkyQuery Qwen3-1.7B

SkyQuery is a course-project LoRA adapter for Arabic tool selection and argument generation over stored aerial detection data. It uses the Qwen3 chat template with thinking disabled. Tool execution and application-level validation are independent of the adapter.

## Base model and data

- Base: Qwen/Qwen3-1.7B at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.
- Training: 268 project-authored SkyQuery examples and 182 filtered AISA-AR-FunctionCall examples (Apache-2.0, revision `5bb4d6efaee23ff75eb5c1f5469e37eb056a3371`). The 32 validation examples are project-authored. The Golden Test is held out.
- Project training data and preprocessing references: https://github.com/Mason-alharthi/skyquery-arabic-tool-calling/tree/ca895d9d4c17172ba37318b0aeae3fa2dba75b96

## Fine-tuning

QLoRA 4-bit NF4 with double quantization, LoRA rank 16, alpha 32, dropout 0.05, learning rate 0.0002, three epochs, per-device batch size 1, gradient accumulation 8, maximum sequence length 3328 and completion-only loss. Training used a Tesla T4 on Colab and ran for 4284.7 seconds.

| Epoch | Training loss | Validation loss |
| --- | ---: | ---: |
| 1 | 0.499900 | 0.094809 |
| 2 | 0.042800 | 0.031774 |
| 3 | 0.014600 | 0.017485 |

These are training and validation losses. The adapter is intended for this project's tool schemas and data, and outputs require schema and argument validation.

## Reproducing the training

1. Run `training/N10_template_check.ipynb` on Colab (CPU is enough), using the version in the repository from commit `6bfd55f` on, which is the version that was run (it loads the tokenizer at revision `70d244cc`; the copy in `ca895d9` does not pin it). The notebook clones the repository and reads `training/aisa/`, `training/task/` and `configs/prompts/system_aisa_v1.txt`; these files are unchanged since `ca895d9`, the commit the training data was built from. It loads the 500 frozen AISA rows from the Hub at revision `5bb4d6efaee23ff75eb5c1f5469e37eb056a3371`, applies the cleaning and the null-audit rule, checks that the 182 rows it keeps equal `training/aisa/aisa_used182_ids.txt`, adds the task files from `training/task/`, and downloads `n10_out.zip`. The rows we trained on have sha256 `1c78c206f4421f01a68f023e9cc43858875c9ab8d577da78714584ee9da9f0c8` (`train_combined.jsonl`, 450 rows) and `840609ed741a43fb8beab564c6f9a51251b97874868f229f8797100352df86de` (`val_task.jsonl`, 32 rows).
2. Run `training/N10_QLoRA_training.ipynb` on a Colab T4 GPU and upload that zip when asked. The notebook checks the zip's sha256 (`9b2d039349c440e942514b30f7b5fa44d61bd41871702a902540479b165130d4`, our original zip) and the row counts before it trains. A new zip has a different hash (file times inside the zip), so for a rerun replace `expected` with the new zip's hash after checking that the two `.jsonl` files match the hashes above.
