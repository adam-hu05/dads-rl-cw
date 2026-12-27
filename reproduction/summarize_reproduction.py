"""Summarize the raw per-seed Annthyroid DADS reproduction CSV."""

import argparse
from pathlib import Path

import pandas as pd


parser = argparse.ArgumentParser()
parser.add_argument("csv_path", type=Path)
args = parser.parse_args()

results = pd.read_csv(args.csv_path)
expected_seeds = [1, 20, 42, 50, 99, 101, 135, 145, 165, 200]
if results["seed"].tolist() != expected_seeds:
    raise SystemExit("Expected exactly the ten configured seeds in order; found {}".format(
        results["seed"].tolist()))
if results["dataset_name"].tolist() != ["annthyroid"] * len(expected_seeds):
    raise SystemExit("CSV contains unexpected datasets")

metrics = ["roc_auc", "roc_pr", "p95"]
summary = results[metrics].agg(["mean", "std"]).T
print("n={}".format(len(results)))
print(summary.to_string(float_format=lambda value: "{:.6f}".format(value)))
