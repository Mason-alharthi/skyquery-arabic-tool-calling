"""Checks golden_test*.jsonl against contract_v1 and prints the distribution (N05)."""
import json, sys, collections as co
CLASSES = {"swimmer","boat","jetski","life_saving_appliances","buoy","car","truck","bus"}
ENVS = {"sea": 0.20, "urban": 0.05}
DOMAIN = {c: "sea" for c in ("swimmer","boat","jetski","life_saving_appliances","buoy")} | {c: "urban" for c in ("car","truck","bus")}
TOOLS = {"count_detections": {"class_name","environment","min_confidence"},
         "class_distribution": {"environment","min_confidence"},
         "compare_environments": set(),  # class filter always invalid: each class has one domain in class_map.json
         "list_detections": {"class_name","environment","min_confidence","limit"},
         "get_image_detections": {"image_id"}}
REQUIRED = {"get_image_detections": {"image_id"}}

def check(it):
    e = it["expected"]
    if it["category"] != "valid_call":
        assert e is None, "non-call item must have expected = null"
        return
    assert set(e) == {"name","arguments"}, "expected keys"
    t, a = e["name"], e["arguments"]
    assert t in TOOLS, f"unknown tool {t}"
    assert set(a) <= TOOLS[t], f"bad args {set(a)-TOOLS[t]}"
    assert REQUIRED.get(t, set()) <= set(a), "missing required arg"
    if "class_name" in a: assert a["class_name"] in CLASSES
    if "environment" in a: assert a["environment"] in ENVS
    if "min_confidence" in a:
        mc = a["min_confidence"]
        # v1.3: environment given -> its threshold; else the class's environment; else 0.20
        env = a.get("environment") or DOMAIN.get(a.get("class_name"))
        thr = ENVS.get(env, 0.20)
        assert isinstance(mc, float) and thr <= mc <= 1, f"min_confidence {mc}"
    if "limit" in a: assert isinstance(a["limit"], int) and 1 <= a["limit"] <= 50

def main(path):
    items = [json.loads(l) for l in open(path, encoding="utf-8")]
    ids = [x["id"] for x in items]; assert len(ids) == len(set(ids)), "duplicate ids"
    reqs = [x["request"] for x in items]; assert len(reqs) == len(set(reqs)), "duplicate requests"
    for x in items:
        try: check(x)
        except AssertionError as err: sys.exit(f"{x['id']}: {err}")
    row = lambda x: x["expected"]["name"] if x["expected"] else x["category"]
    print("items:", len(items))
    print("by category:", dict(co.Counter(x["category"] for x in items)))
    print("by row x variety:")
    for k, v in sorted(co.Counter((row(x), x["variety"]) for x in items).items()): print("  ", k, v)
    print("variety:", dict(co.Counter(x["variety"] for x in items)))
    tags = co.Counter(t for x in items for t in x["tags"]); print("tags:", dict(tags))
    cls = co.Counter(x["expected"]["arguments"].get("class_name") for x in items if x["expected"])
    env = co.Counter(x["expected"]["arguments"].get("environment") for x in items if x["expected"])
    print("class in valid calls:", dict(cls)); print("environment in valid calls:", dict(env))

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "golden/golden_test.jsonl")
