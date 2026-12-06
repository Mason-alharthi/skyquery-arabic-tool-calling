"""Replaces {IMG_SEA_A..F} / {IMG_URBAN_A..F} placeholders with real image IDs (N05, after N02).
Picks images that have at least one detection, with a fixed seed, and writes the mapping used.
Usage: python fill_image_ids.py golden_test_draft.jsonl data/images.csv data/detections.csv golden_test.jsonl"""
import csv, json, random, re, sys

def main(gold_p, images_p, dets_p, out_p, seed=42):
    imgs = {r["image_id"]: r["environment"] for r in csv.DictReader(open(images_p, encoding="utf-8"))}
    with_dets = {r["image_id"] for r in csv.DictReader(open(dets_p, encoding="utf-8"))}
    rng = random.Random(seed)
    items = [json.loads(l) for l in open(gold_p, encoding="utf-8")]
    ph = sorted({m for x in items for m in re.findall(r"\{IMG_(?:SEA|URBAN)_[A-Z]\}", x["request"])})
    pools = {env: sorted(i for i, e in imgs.items() if e == env and i in with_dets) for env in ("sea", "urban")}
    mapping = {}
    for env in ("sea", "urban"):
        need = [p for p in ph if f"_{env.upper()}_" in p]
        if len(pools[env]) < len(need): sys.exit(f"not enough {env} images with detections")
        mapping.update(zip(need, rng.sample(pools[env], len(need))))
    def sub(s):
        for k, v in mapping.items(): s = s.replace(k, v)
        return s
    with open(out_p, "w", encoding="utf-8") as f:
        for x in items:
            x["request"] = sub(x["request"])
            if x["expected"] and "image_id" in x["expected"]["arguments"]:
                x["expected"]["arguments"]["image_id"] = sub(x["expected"]["arguments"]["image_id"])
            assert "{IMG_" not in json.dumps(x, ensure_ascii=False), x["id"]
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    json.dump(mapping, open("image_id_mapping.json", "w"), indent=2)
    print(f"filled {len(mapping)} placeholders -> {out_p}; mapping in image_id_mapping.json")

if __name__ == "__main__":
    main(*sys.argv[1:5])
