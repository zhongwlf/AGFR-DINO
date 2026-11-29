"""Write machine-readable and table-shaped evaluation artifacts."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Sequence

from .utils import save_json


def save_evaluation_report(
    metrics: dict[str, Any],
    output_dir: str | Path,
    *,
    stem: str,
    class_names: Sequence[str],
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    save_json(metrics, output / f"{stem}_metrics.json")

    per_class = metrics.get("per_class", [])
    if per_class:
        with (output / f"{stem}_per_class.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(per_class[0]))
            writer.writeheader()
            writer.writerows(per_class)

    confusion = metrics.get("confusion_matrix")
    if confusion is not None:
        with (output / f"{stem}_confusion_matrix.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(["target\\prediction", *class_names])
            for name, row in zip(class_names, confusion):
                writer.writerow([name, *row])
