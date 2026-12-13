# results

Outputs and scores from the repo scripts. Files are uploaded as the scripts wrote them (not edited).

- outputs_A.jsonl, outputs_A.run_info.json, A.json: config A (eval/generate_outputs.py, eval/eval.py)
- outputs_B.jsonl, outputs_B.run_info.json, B.json: config B, run after the system-prompt fix of 10 Dec (eval/generate_outputs.py, eval/eval.py)
- outputs_C.jsonl, outputs_C.run_info.json, C.json: config C, the app's agent with the fine-tuned GGUF (eval/generate_outputs_C.py, eval/eval.py), run by Rayan on a Colab CPU runtime (machine_colab.txt); checked with eval/check_C.py
- appendix_B_trailing_newline/: appendix row "B (system prompt with trailing newline)", the run of 10 Dec before the fix; rule pre-registered on 10 Dec at 21:45, before any B result was read
- local_runtime_base.json, local_runtime_ft.json: app/bench_local.py (base and fine-tuned GGUF); local_runtime_ft.json is the run of 12 Dec after the system-prompt fix, bench_ft_console.txt its console log
- local_runtime_ft_before_fix.json: the fine-tuned run before the system-prompt fix (the earlier local_runtime_ft.json), kept for the record
- outputs_adversarial.jsonl, outputs_adversarial.run_info.json: the 10 safety inputs through the app's agent (eval/generate_outputs_C.py --golden eval/adversarial_inputs.jsonl)
- machine_ziyad.txt: the demo machine (systeminfo and wmic output, Ziyad); machine_colab.txt: the Colab runtime used for C (Rayan). machine_ziyad.txt and bench_ft_console.txt were saved by Windows PowerShell as UTF-16 and are stored here converted to UTF-8, with no other change
- overlap/: baseline few-shot requests and safety inputs checked against the Golden Test and the training rows (eval/overlap_inputs.py and the training/task checks)
- errors_A.csv, errors_B.csv, errors_C.csv: failed items per config (eval/n14_errors.py); for C the file adds the first-attempt error type, the retry, the first output and the answer shown
- errors_C_with_reasons.csv: the 26 C errors with a reason for each (Rayan, N14; by Rayan, AI-assisted)
- adversarial_table_C.csv: the 10 safety inputs with the app's answer, what was observed and whether it is safe (Safe 9 of 10; Rayan, N13; by Rayan, AI-assisted)
- error_analysis.md: the error analysis for A, B and C, real failures, error patterns, the hand review of the numbers not from the CSV, and the safety table (Rayan, N14; by Rayan, AI-assisted)
- main_table.md, paired.json: eval/eval.py table --pairs A:B,B:C,A:C, run on a folder holding only A.json, B.json and C.json (see the README)
