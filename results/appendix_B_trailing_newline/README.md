# Appendix row: B (system prompt with trailing newline)

The first B run (10 Dec, about 21:30), made before the system-prompt fix (184b7fd): it sent `configs/prompts/system_v1.txt` with its final newline (832 characters), one character the training rows do not have. The files are kept as the scripts wrote them, so they still name `results/outputs_B.jsonl`.

The rule was pre-registered on 10 Dec at 21:45, before any B result was read: the main B is the run after the fix (`results/B.json`), and this run is reported only as an appendix row and is not used in comparisons.
