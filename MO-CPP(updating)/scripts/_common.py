from __future__ import annotations

from pathlib import Path
import csv
import sys
from typing import Dict, List


RELEASE_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = RELEASE_ROOT
PAPER_ROOT = RELEASE_ROOT

if str(RELEASE_ROOT) not in sys.path:
    sys.path.insert(0, str(RELEASE_ROOT))


EXPECTED_METHODS_SCHEME_B = [
    "Zigzag Sweep Coverage",
    "Zigzag Sweep Coverage + A*",
    "BSA + A*",
    "BCD + A*",
    "STC + A*",
    "PSC + A*",
    "MO-CPP",
]


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row:
                continue
            first_value = next(iter(row.values()), "")
            if first_value is None:
                continue
            if str(first_value).strip().startswith("#"):
                continue
            if all((v is None) or (str(v).strip() == "") for v in row.values()):
                continue
            rows.append({k: ("" if v is None else str(v).strip()) for k, v in row.items()})
    return rows


def as_bool(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}
