"""Checks detections.csv / images.csv against CONTRACT_v1 (run right after N02).
Usage: python check_csv_vs_contract.py data/detections.csv data/images.csv"""
import csv, sys, collections as co
CLASSES = {"swimmer","boat","jetski","life_saving_appliances","buoy","car","truck","bus"}
THR = {"sea": 0.20, "urban": 0.05}
def main(dets_p, imgs_p):
    D = list(csv.DictReader(open(dets_p, encoding="utf-8"))); I = list(csv.DictReader(open(imgs_p, encoding="utf-8")))
    ok = True
    def bad(msg):
        nonlocal ok; ok = False; print("FAIL:", msg)
    cls = co.Counter(r["class_name"] for r in D); env = co.Counter(r["environment"] for r in D)
    if set(cls) - CLASSES: bad(f"unknown class strings {set(cls) - CLASSES}")
    if set(env) - set(THR): bad(f"unknown environment strings {set(env) - set(THR)}")
    for r in D:
        if float(r["confidence"]) < THR.get(r["environment"], 1) - 1e-9: bad(f"below threshold: {r['detection_id']}"); break
    img_ids = {r["image_id"] for r in I}
    if {r["image_id"] for r in D} - img_ids: bad("detections reference image_ids missing from images.csv")
    print("images per environment:", dict(co.Counter(r["environment"] for r in I)))
    print("detections per environment:", dict(env))
    by = co.defaultdict(set)
    for r in D: by[r["class_name"]].add(r["environment"])
    print("classes per environment:", {c: sorted(e) for c, e in sorted(by.items())})
    print("classes found in both environments (valid compare_environments filters):", sorted(c for c, e in by.items() if len(e) == 2))
    print("PASS" if ok else "FIX THE CSV BUILD (N02), not the contract")
if __name__ == "__main__":
    main(*sys.argv[1:3])
