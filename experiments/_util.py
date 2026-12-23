import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)

import matplotlib  # noqa: E402

matplotlib.use("Agg")


def out(name):
    return os.path.join(RESULTS, name)


def write_csv(name, rows, fields=None):
    fields = fields or list(rows[0].keys())
    with open(out(name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote results/{name}")


def fmt(x, nd=4):
    return float(f"{x:.{nd}g}")
