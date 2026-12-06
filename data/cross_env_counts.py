"""Class x environment crosstab of detections.csv (documented limitation, 5 Dec).
The joint detector predicts all 8 classes in both environments, so some detections have a class
outside its class-map environment. A tool call with a class and no environment counts both
environments. This script prints the crosstab for all detections and for confidence >= 0.20,
and the number of detections outside the class-map environment.
Usage: python data/cross_env_counts.py [data/detections.csv]"""
import sys
import pandas as pd

DOMAIN = {**{c: "sea" for c in ("swimmer", "boat", "jetski", "life_saving_appliances", "buoy")},
          **{c: "urban" for c in ("car", "truck", "bus")}}

def report(df, title):
    print(f"== {title}: {len(df)} detections")
    print(pd.crosstab(df["class_name"], df["environment"]).reindex(list(DOMAIN), fill_value=0).to_string())
    out = df[df["class_name"].map(DOMAIN) != df["environment"]]
    print(f"outside class-map environment: {len(out)}")
    for (c, e), n in out.groupby(["class_name", "environment"]).size().items():
        print(f"  {c}/{e}: {n}")
    print()

def main(path="data/detections.csv"):
    df = pd.read_csv(path)
    report(df, "all detections")
    report(df[df["confidence"] >= 0.20], "confidence >= 0.20")

if __name__ == "__main__":
    main(*sys.argv[1:])
