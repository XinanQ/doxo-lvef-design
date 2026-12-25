"""Save the weekly tables with the simulation settings and package versions."""
import csv
import platform

import numpy as np
import scipy


def save_csv(path, rows, fieldnames, header):
    with path.open("w", newline="", encoding="utf-8") as f:
        f.write(header + "\n")
        f.write(f"# env: python={platform.python_version()} numpy={np.__version__} scipy={scipy.__version__}\n")
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: text(value) for key, value in row.items()} for row in rows)


def text(value):
    if value is None:
        return ""
    return f"{value:.6g}" if isinstance(value, float) else value
