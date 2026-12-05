"""
Checks for the audit-anchored estimator: closed-form special cases, then a reproduction of
the headline figures in the paper from its published aggregate counts.
Run:  python src/test_audit_estimate.py   (or python -m pytest src/test_audit_estimate.py -q)
"""
from __future__ import annotations

import csv
import json
import os
import tempfile

from audit_estimate import (audited_prevalence, clopper_pearson, floor_imputed,
                            gate_agreement, tally)

HERE = os.path.dirname(os.path.abspath(__file__))
COUNTS = os.path.join(HERE, "..", "examples", "caretaker_counts.json")
TOL = 1e-12


def _counts():
    with open(COUNTS, encoding="utf-8") as f:
        return json.load(f)


def _base(c):
    return dict(n_flag=c["n_flag"], n_unflag=c["n_unflag"],
                n_unflag_sample=c["n_unflag_sample"], screen_se=c["screen_se"])


def test_clopper_pearson_zero_event_closed_form():
    lo, hi = clopper_pearson(0, 100)
    assert lo == 0.0 and abs(hi - (1 - 0.025 ** (1 / 100))) < 1e-10


def test_clopper_pearson_all_events_closed_form():
    lo, hi = clopper_pearson(100, 100)
    assert hi == 1.0 and abs(lo - 0.025 ** (1 / 100)) < 1e-10


def test_clopper_pearson_brackets_the_proportion():
    for x, n in [(1, 10), (2, 1500), (232, 586)]:
        lo, hi = clopper_pearson(x, n)
        assert lo < x / n < hi


def test_census_only_corpus_is_flagged_share():
    # No unflagged positives and a perfect screen-judge: prevalence is flagged positives / N.
    est = audited_prevalence(100, 40, 900, 0, 300, 1.0)
    assert abs(est.point - 0.04) < TOL and est.lower == est.point


def test_sensitivity_correction_scales_unflagged_term():
    a = audited_prevalence(0, 0, 1000, 10, 100, 1.0)
    b = audited_prevalence(0, 0, 1000, 10, 100, 0.5)
    assert abs(b.point - 2 * a.point) < TOL


def test_floor_imputed_is_zero_for_perfect_sensitivity():
    assert floor_imputed(89396, 2, 1500, 1.0) == 0.0


def test_paper_primary_estimate_and_interval():
    c = _counts()
    est = audited_prevalence(flag_pos=c["flagged_census"]["primary_yes"],
                             unflag_pos=c["unflagged_audit"]["primary_yes"], **_base(c))
    assert round(est.point * 100, 2) == 0.39 and round(est.count) == 353
    assert round(est.lower * 100, 2) == 0.27 and round(est.upper * 100, 2) == 0.74
    lo, hi = clopper_pearson(2, 1500)
    assert round(lo * 100, 3) == 0.016 and round(hi * 100, 3) == 0.481


def test_paper_variants():
    c = _counts()
    fl, un, b = c["flagged_census"], c["unflagged_audit"], _base(c)
    sec = audited_prevalence(flag_pos=fl["secondary_yes"], unflag_pos=un["primary_yes"], **b)
    assert round(sec.point * 100, 2) == 0.38 and round(sec.count) == 339
    both = audited_prevalence(flag_pos=fl["primary_yes"], unflag_pos=un["both_tiers_yes"], **b)
    assert (round(both.point * 100, 2), round(both.lower * 100, 2), round(both.upper * 100, 2)) == (0.32, 0.26, 0.63)
    union = audited_prevalence(flag_pos=fl["primary_yes"], unflag_pos=un["either_tier_yes"], **b)
    assert (round(union.point * 100, 2), round(union.lower * 100, 2), round(union.upper * 100, 2)) == (0.46, 0.30, 0.85)
    worst = audited_prevalence(flag_pos=fl["primary_yes"] + fl["primary_indeterminate"],
                               unflag_pos=un["primary_yes"], **b)
    assert round(worst.point * 100, 2) == 0.47 and round(worst.count) == 419
    high = audited_prevalence(flag_pos=fl["primary_yes"] + fl["primary_indeterminate"],
                              unflag_pos=un["primary_yes"] + un["primary_indeterminate"], **b)
    assert round(high.point * 100, 1) == 1.8 and round(high.count) == 1626
    assert round(floor_imputed(c["n_unflag"], un["primary_yes"], c["n_unflag_sample"], c["screen_se"]), 1) == 1.6


def test_tally_and_gate_agreement_from_csv():
    rows_a = [("d1", "yes"), ("d2", "no"), ("d3", "indeterminate")]
    rows_b = [("d1", "yes"), ("d2", "yes"), ("d3", "no")]
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for name, rows in (("a.csv", rows_a), ("b.csv", rows_b)):
            p = os.path.join(tmp, name)
            with open(p, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["doc_id", "is_target_construct_instance"])
                w.writerows(rows)
            paths.append(p)
        assert tally(paths[0]) == {"yes": 1, "no": 1, "indeterminate": 1}
        assert gate_agreement(*paths) == (2, 3)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} checks passed")
