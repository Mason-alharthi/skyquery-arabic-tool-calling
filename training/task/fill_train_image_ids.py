"""Replaces {TRAIN_IMG_SEA_nn} / {TRAIN_IMG_URBAN_nn} with real image IDs from images.csv (after N02),
never using an image that appears in the Golden Test (image_id_mapping.json from N05).
Usage: python fill_train_image_ids.py images.csv detections.csv image_id_mapping.json train_task.jsonl val_task.jsonl"""
import csv, json, random, re, sys
def main(images_p, dets_p, golden_map_p, *paths, seed=2026):
    imgs = {r["image_id"]: r["environment"] for r in csv.DictReader(open(images_p, encoding="utf-8"))}
    with_dets = {r["image_id"] for r in csv.DictReader(open(dets_p, encoding="utf-8"))}
    golden = set(json.load(open(golden_map_p)).values())
    texts = {p: open(p, encoding="utf-8").read() for p in paths}
    ph = sorted({m for t in texts.values() for m in re.findall(r"\{TRAIN_IMG_(?:SEA|URBAN)_\d+\}", t)})
    rng, mapping = random.Random(seed), {}
    for env in ("sea", "urban"):
        need = [p for p in ph if f"_{env.upper()}_" in p]
        pool = sorted(i for i, e in imgs.items() if e == env and i in with_dets and i not in golden)
        mapping.update(zip(need, rng.sample(pool, len(need))))
    assert not set(mapping.values()) & golden
    for p, t in texts.items():
        for k, v in mapping.items(): t = t.replace(k, v)
        assert "{TRAIN_IMG_" not in t; open(p, "w", encoding="utf-8").write(t)
    json.dump(mapping, open("train_image_id_mapping.json", "w"), indent=2)
    print(f"filled {len(mapping)} placeholders; none overlaps the {len(golden)} Golden Test images")
if __name__ == "__main__":
    main(*sys.argv[1:])
