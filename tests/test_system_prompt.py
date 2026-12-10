"""The system prompt the app and config B send is the one the model was trained on (contract v1.6 §2).

The training rows carry configs/prompts/system_v1.txt without its final newline, so every reader
strips it: app/model.py, eval/generate_outputs.py (config B) and app/bench_local.py (fixed 10 Dec,
before the main B and C runs). The file itself is not changed, so its recorded sha256 stays valid.
"""
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SYSTEM_FILE = REPO / "configs" / "prompts" / "system_v1.txt"
TOOLS = json.loads((REPO / "configs" / "tools_v1.2.json").read_text(encoding="utf-8"))
TRAIN = REPO / "training" / "task" / "train_task.jsonl"
VAL = REPO / "training" / "task" / "val_task.jsonl"
SENT = SYSTEM_FILE.read_text(encoding="utf-8").rstrip("\n")
READERS = ["eval/generate_outputs.py", "app/bench_local.py", "app/model.py"]


def rows(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_sent_system_prompt_equals_every_training_and_validation_row():
    for r in rows(TRAIN) + rows(VAL):
        assert r["messages"][0]["role"] == "system"
        assert r["messages"][0]["content"] == SENT, r["id"]
        assert r["tools"] == TOOLS, r["id"]


@pytest.mark.parametrize("path", READERS)
def test_every_reader_strips_the_final_newline(path):
    p = REPO / path
    if not p.exists():
        pytest.skip(f"{path} not in the repo yet")
    assert 'rstrip("\\n")' in p.read_text(encoding="utf-8"), f"{path} must read system_v1.txt with .rstrip(\"\\n\")"


def test_rendered_prompt_matches_three_training_rows():
    """With the local tokenizer (models/tokenizer, not in the repo), the app's messages render to the
    same text as the training rows' own messages, character by character."""
    tok_dir = REPO / "models" / "tokenizer"
    if not (tok_dir / "tokenizer_config.json").exists():
        pytest.skip("models/tokenizer is not on this machine")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    for r in rows(TRAIN)[:3]:
        user = r["messages"][1]["content"]
        app = tok.apply_chat_template([{"role": "system", "content": SENT}, {"role": "user", "content": user}],
                                      tools=TOOLS, add_generation_prompt=True, enable_thinking=False, tokenize=False)
        train = tok.apply_chat_template(r["messages"][:2], tools=r["tools"], add_generation_prompt=True,
                                        enable_thinking=False, tokenize=False)
        assert app == train, r["id"]
