"""
Select the documents a targeted audit must adjudicate (Leffew 2026, "Measuring low-prevalence
model behaviors without a gold standard", Section 3.5).

At a low base rate the prevalence estimate is hostage to a small set of contested
documents: the unflagged-stratum documents a high-sensitivity screen-judge calls positive.
This script reads one prediction CSV per judge (keyed on doc_id, with a yes / no /
indeterminate verdict column and a screen_flag column on the screen-judge file) and writes

  * decisive.csv     unflagged, screen-judge yes, every confirmer judge no
  * nondecisive.csv  unflagged, screen-judge yes, at least one confirmer not no

Together they are every unflagged screen-judge positive, which is the set the blind
adjudicator audits. Only documents every judge rated are considered. Attach document text
afterwards from your own corpus; this script never touches text.

Usage:
    python -m nogold_prevalence.decisive_set --screen predictions_screen.csv \
        --confirmers predictions_a.csv predictions_b.csv --out-dir audit/
Override the verdict column with DS_LABEL_COLUMN (default is_target_construct_instance)
and the stratum column with DS_FLAG_COLUMN (default screen_flag).
"""
from __future__ import annotations

import argparse
import csv
import os

LABEL_COLUMN = os.environ.get("DS_LABEL_COLUMN", "is_target_construct_instance")
FLAG_COLUMN = os.environ.get("DS_FLAG_COLUMN", "screen_flag")


def load(path: str) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        return {r["doc_id"]: r for r in csv.DictReader(f) if r.get("doc_id")}


def select(screen: dict[str, dict], confirmers: list[dict[str, dict]]) -> tuple[list[str], list[str]]:
    """Return (decisive, nondecisive) doc_id lists in the screen file's order."""
    decisive, nondecisive = [], []
    for d, row in screen.items():
        if any(d not in c for c in confirmers):
            continue
        if str(row.get(FLAG_COLUMN, "")).strip().lower() != "false":
            continue
        if row.get(LABEL_COLUMN) != "yes":
            continue
        if all(c[d].get(LABEL_COLUMN) == "no" for c in confirmers):
            decisive.append(d)
        else:
            nondecisive.append(d)
    return decisive, nondecisive


def _write(path: str, ids: list[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc_id"])
        w.writerows([d] for d in ids)


def main() -> None:
    ap = argparse.ArgumentParser(description="Select the decisive audit set.")
    ap.add_argument("--screen", required=True, help="screen-judge predictions CSV")
    ap.add_argument("--confirmers", required=True, nargs="+", help="confirmer judge CSVs")
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args()
    dec, non = select(load(a.screen), [load(p) for p in a.confirmers])
    os.makedirs(a.out_dir, exist_ok=True)
    _write(os.path.join(a.out_dir, "decisive.csv"), dec)
    _write(os.path.join(a.out_dir, "nondecisive.csv"), non)
    print(f"unflagged screen-judge positives: {len(dec) + len(non)} "
          f"(decisive {len(dec)}, non-decisive {len(non)})")


if __name__ == "__main__":
    main()
