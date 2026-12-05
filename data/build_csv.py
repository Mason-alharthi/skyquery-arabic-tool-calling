"""N02: builds data/detections.csv and data/images.csv from the CV capstone's saved P09 test predictions.

Same logic as the original Colab notebook (data/notebooks/test_n02.ipynb), without Drive mounting or downloads.

Usage:
    python build_csv.py PREDICTIONS_DIR [OUT_DIR]

PREDICTIONS_DIR holds two folders, sea/ and urban/, each with the *.json.gz prediction files
(chunk_*.json.gz and safe_*.json.gz). Every file is a JSON list of records:
    {"image": str, "height": int, "width": int, "predictions": [{"cls": int, "conf": float, "box": [x1, y1, x2, y2]}]}
The raw predictions are on the team's Drive (folder Joint_StrongerAug), not in this repo.

Served thresholds: sea 0.20, urban 0.05. Boxes are converted from x1,y1,x2,y2 to x,y,w,h.
Expected output: 9,949 sea detections, 25,774 urban detections, 2,907 images, and the SHA-256
checksums in data/SHA256SUMS.
"""
import os
import sys
import gzip
import json
import hashlib
import pandas as pd

CLASS_MAP = {
    0: "swimmer",
    1: "boat",
    2: "jetski",
    3: "life_saving_appliances",
    4: "buoy",
    5: "car",
    6: "truck",
    7: "bus",
}

THRESHOLDS = {"sea": 0.20, "urban": 0.05}


def process_folder(folder_path, environment, threshold, detections, images, detection_id):
    # sorted() fixes the file order, and so the detection_id values.
    for fname in sorted(os.listdir(folder_path)):
        if not fname.endswith(".json.gz"):
            continue
        with gzip.open(os.path.join(folder_path, fname), "rt", encoding="utf-8") as f:
            records = json.load(f)
        for item in records:
            image_name = item["image"]
            # Every image is listed, including images with no detection above the threshold.
            images.append({"image_id": image_name, "filename": image_name, "environment": environment})
            for pred in item["predictions"]:
                conf = float(pred["conf"])
                if conf < threshold:
                    continue
                cls_id = int(pred["cls"])
                x1, y1, x2, y2 = pred["box"]
                detections.append({
                    "detection_id": detection_id,
                    "image_id": image_name,
                    "class_name": CLASS_MAP[cls_id],
                    "confidence": conf,
                    "x": x1,
                    "y": y1,
                    "w": x2 - x1,
                    "h": y2 - y1,
                    "environment": environment,
                })
                detection_id += 1
    return detection_id


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main(pred_dir, out_dir="."):
    detections, images = [], []
    detection_id = 1
    # Sea first, then urban: this order sets detection_id.
    for env in ("sea", "urban"):
        detection_id = process_folder(os.path.join(pred_dir, env), env, THRESHOLDS[env],
                                      detections, images, detection_id)

    detections_df = pd.DataFrame(detections)
    images_df = pd.DataFrame(images).drop_duplicates(subset=["image_id"])

    det_p = os.path.join(out_dir, "detections.csv")
    img_p = os.path.join(out_dir, "images.csv")
    detections_df.to_csv(det_p, index=False)
    images_df.to_csv(img_p, index=False)

    print("Sea detections:", (detections_df.environment == "sea").sum())
    print("Urban detections:", (detections_df.environment == "urban").sum())
    print("Images:", len(images_df))
    print("detections.csv sha256:", sha256(det_p))
    print("images.csv sha256:", sha256(img_p))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(*sys.argv[1:3])
