"""
Checks for the decisive-set selector and the blind-audit harness, on synthetic records.
Run:  python src/test_audit_pipeline.py   (or python -m pytest src/test_audit_pipeline.py -q)
"""
from __future__ import annotations

import csv
import os
import subprocess
import sys
import tempfile

from blind_audit import adjudicate, parse_verdict
from decisive_set import select

L = "is_target_construct_instance"
HERE = os.path.dirname(os.path.abspath(__file__))


def _rows(spec):
    return {d: {L: v, "screen_flag": f} for d, v, f in spec}


def test_select_splits_unflagged_screen_positives():
    screen = _rows([("a", "yes", "False"), ("b", "yes", "False"), ("c", "yes", "True"),
                    ("d", "no", "False"), ("e", "yes", "False")])
    q = {"a": {L: "no"}, "b": {L: "yes"}, "c": {L: "no"}, "d": {L: "no"}, "e": {L: "no"}}
    m = {"a": {L: "no"}, "b": {L: "no"}, "c": {L: "no"}, "d": {L: "no"}}
    dec, non = select(screen, [q, m])
    # c is flagged, d is a screen negative, e lacks a rating from every judge
    assert dec == ["a"] and non == ["b"]


def test_indeterminate_confirmer_makes_a_document_nondecisive():
    screen = _rows([("a", "yes", "False")])
    dec, non = select(screen, [{"a": {L: "indeterminate"}}])
    assert dec == [] and non == ["a"]


def test_parse_verdict_plain_and_wrapped():
    assert parse_verdict('reasoning... {"%s": "Yes", "note": "x"}' % L) == "yes"
    wrapped = '{"type": "result", "result": "text {\\"%s\\": \\"no\\"}"}' % L
    assert parse_verdict(wrapped) == "no"


def test_parse_verdict_rejects_missing_field():
    try:
        parse_verdict('{"other": "yes"}')
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_adjudicate_with_a_stub_command_sees_only_rubric_and_document():
    # The stub answers yes only when the prompt holds the rubric and the document and
    # nothing that looks like a panel verdict.
    stub = ("import sys,json; p=sys.stdin.read(); "
            "ok='RUBRIC' in p and 'DOC BODY' in p and 'panel' not in p.lower(); "
            f"print(json.dumps({{'{L}': 'yes' if ok else 'no'}}))")
    verdict, err = adjudicate([sys.executable, "-c", stub], "RUBRIC", "DOC BODY", 60)
    assert (verdict, err) == ("yes", "")


def test_blind_audit_cli_end_to_end():
    stub = f"import json; print(json.dumps({{'{L}': 'indeterminate'}}))"
    with tempfile.TemporaryDirectory() as tmp:
        docs, rubric, out = (os.path.join(tmp, n) for n in ("docs.csv", "rubric.txt", "out.csv"))
        with open(docs, "w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows([["doc_id", "body"], ["d1", "text one"], ["d2", "text two"]])
        with open(rubric, "w", encoding="utf-8") as f:
            f.write("RUBRIC")
        subprocess.run([sys.executable, os.path.join(HERE, "blind_audit.py"), "--docs", docs,
                        "--rubric", rubric, "--out", out, "--", sys.executable, "-c", stub],
                       check=True, capture_output=True)
        with open(out, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    assert [(r["doc_id"], r[L], r["error"]) for r in rows] == [("d1", "indeterminate", ""),
                                                               ("d2", "indeterminate", "")]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} checks passed")
