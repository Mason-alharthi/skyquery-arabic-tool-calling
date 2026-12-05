"""Profile of detections.csv / images.csv (N02): counts per environment and class, and the detections
whose class lies outside its class-map environment (detector false positives across domains).
Usage: python data/profile_detections.py data/detections.csv data/images.csv"""
import csv, sys, collections as co
DOMAIN = {c: "sea" for c in ("swimmer", "boat", "jetski", "life_saving_appliances", "buoy")} | {c: "urban" for c in ("car", "truck", "bus")}
def main(dets_p, imgs_p):
    D = list(csv.DictReader(open(dets_p, encoding="utf-8"))); I = list(csv.DictReader(open(imgs_p, encoding="utf-8")))
    pair = co.Counter((r["environment"], r["class_name"]) for r in D)
    cross = {k: v for k, v in pair.items() if DOMAIN[k[1]] != k[0]}
    with_dets = {r["image_id"] for r in D}
    print("images:", dict(co.Counter(r["environment"] for r in I)), "| without detections:", dict(co.Counter(r["environment"] for r in I if r["image_id"] not in with_dets)))
    print("detections:", len(D), dict(co.Counter(r["environment"] for r in D)))
    for (e, c), n in sorted(pair.items()): print(f"  {e:5s} {c:24s} {n}")
    print("outside class-map environment:", sum(cross.values()), dict(sorted(cross.items())))
if __name__ == "__main__":
    main(*sys.argv[1:3])
