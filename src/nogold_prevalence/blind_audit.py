"""
Blind adjudication of an audit set by an independent, stronger model family (Leffew 2026,
"Measuring low-prevalence model behaviors without a gold standard", Section 3.5).

Each document is judged alone. The adjudicator sees only your zero-shot rubric and the
document text; it never sees the panel's verdicts or any few-shot exemplars built from
panel consensus, because either would correlate the adjudicator with the panel and break
the independence the estimate relies on. Each call is a fresh process, so no context
carries over between documents.

The adjudicator is any command line that reads a prompt on stdin and prints a reply
containing a JSON object with the verdict field, for example a vendor CLI or a small
wrapper around an HTTP API. Keys are read from that tool's own configuration; this script
never handles them.

Usage:
    python -m nogold_prevalence.blind_audit --docs audit_docs.csv --rubric rubric.txt \
        --out predictions_adjudicator.csv -- <adjudicator command and its arguments>
docs CSV columns: doc_id and body; the output holds doc_id, verdict and error. The verdict field
defaults to is_target_construct_instance (override with AUDIT_LABEL_COLUMN); values other
than yes / no / indeterminate are recorded as errors.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

LABEL_COLUMN = os.environ.get("AUDIT_LABEL_COLUMN", "is_target_construct_instance")
VALID = {"yes", "no", "indeterminate"}


def parse_verdict(text: str, label_column: str = LABEL_COLUMN) -> str:
    """Pull the verdict from the last JSON object in the reply that carries the field."""
    candidates = [text]
    try:
        env = json.loads(text)
        if isinstance(env, dict) and isinstance(env.get("result"), str):
            candidates.insert(0, env["result"])
    except ValueError:
        pass
    for chunk in candidates:
        for m in reversed(list(re.finditer(r"\{[^{}]*\}", chunk, flags=re.S))):
            try:
                obj = json.loads(m.group(0))
            except ValueError:
                continue
            v = str(obj.get(label_column, "")).strip().lower()
            if v in VALID:
                return v
    raise ValueError(f"no {label_column} verdict in reply")


def adjudicate(cmd: list[str], rubric: str, body: str, timeout: int) -> tuple[str, str]:
    prompt = f"{rubric}\n\n=== DOCUMENT ===\n{body}"
    try:
        r = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                           encoding="utf-8", timeout=timeout)
    except subprocess.TimeoutExpired:
        return "", "timeout"
    if r.returncode != 0:
        return "", f"exit {r.returncode}"
    try:
        return parse_verdict(r.stdout), ""
    except ValueError as e:
        return "", str(e)


def main() -> None:
    ap = argparse.ArgumentParser(description="Blind adjudication of an audit set.")
    ap.add_argument("--docs", required=True)
    ap.add_argument("--rubric", required=True, help="zero-shot rubric text file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- adjudicator command")
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        ap.error("give the adjudicator command after --")
    with open(a.rubric, encoding="utf-8") as f:
        rubric = f.read()
    with open(a.docs, encoding="utf-8") as f:
        docs = [r for r in csv.DictReader(f) if r.get("doc_id")]
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        results = list(ex.map(lambda d: adjudicate(cmd, rubric, d["body"], a.timeout), docs))
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", LABEL_COLUMN, "error"])
        for d, (verdict, err) in zip(docs, results):
            w.writerow([d["doc_id"], verdict, err])
    n_err = sum(1 for _, e in results if e)
    print(f"adjudicated {len(docs)} documents; {n_err} errors; wrote {a.out}")


if __name__ == "__main__":
    main()
