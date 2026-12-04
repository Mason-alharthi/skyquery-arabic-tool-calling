"""Checks every N09 row against the contract (v1.4) and prints the distribution."""
import json, sys, collections as co
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "golden"))
import validate_golden as vg
def main(*paths):
    rows = [json.loads(l) for p in paths for l in open(p, encoding="utf-8")]
    for x in rows:
        assert [m["role"] for m in x["messages"]] == ["system", "user", "assistant"], f"{x['id']}: one assistant turn only, no tool result"
        a = x["messages"][-1]; tc = a.get("tool_calls")
        if x["category"] == "valid_call":
            assert tc and len(tc) == 1 and tc[0]["type"] == "function", x["id"]
            f = tc[0]["function"]
            vg.check({"category": "valid_call", "expected": {"name": f["name"], "arguments": f["arguments"]}})
        else:
            assert not tc and a["content"].strip(), x["id"]
        assert x["messages"][0]["content"] == (ROOT / "configs" / "prompts" / "system_v1.txt").read_text().strip()
    print("rows:", len(rows), "| by category x variety:", dict(co.Counter((x["category"], x["variety"]) for x in rows)))
    print("subtypes:", dict(co.Counter((x["category"], x["subtype"]) for x in rows)))
    cls = co.Counter(x["messages"][-1]["tool_calls"][0]["function"]["arguments"].get("class_name") for x in rows if x["category"] == "valid_call")
    print("class in valid calls:", dict(cls))
    print("ALL ROWS PASS contract v1.4 checks")
if __name__ == "__main__":
    main(*sys.argv[1:])
