"""
Audit-anchored corpus prevalence from a targeted stronger-model audit.

Method from Leffew (2026), "Measuring low-prevalence model behaviors without a gold
standard", Sections 3.5 and 4.1.

Design (two strata from a cheap screen):
  * flagged stratum (small, dense): censused by the blind adjudicator, so its rate is a
    count with no sampling error;
  * unflagged stratum (large, sparse): a random sample of n_unflag_sample documents went
    through the judge panel; the high-sensitivity screen-judge's positives in that sample
    (the decisive set plus the non-decisive positives) were all adjudicated. Because the
    screen-judge's sensitivity is close to 1, nearly every true unflagged positive sits
    inside its positives, so the audited count divided by the sample size, divided by the
    screen-judge sensitivity, estimates the unflagged true rate.

    corpus = (N_flag * flag_rate + N_unflag * (unflag_pos / n_unflag_sample) / se) / N

The interval propagates the exact two-sided Clopper-Pearson bounds on the unflagged count
through the same formula; the flagged census contributes no sampling error.

Usage:
    python -m nogold_prevalence.audit_estimate examples/caretaker_counts.json
    python -m nogold_prevalence.audit_estimate --verdicts flagged.csv --unflagged-verdicts unflagged.csv \
        --n-flag 586 --n-unflag 89396 --n-unflag-sample 1500 --screen-se 0.987
The verdict CSVs carry one row per adjudicated document with a yes/no/indeterminate
column (default is_target_construct_instance, override with AUDIT_LABEL_COLUMN).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from dataclasses import dataclass

from scipy.stats import beta as _beta_dist

LABEL_COLUMN = os.environ.get("AUDIT_LABEL_COLUMN", "is_target_construct_instance")


def clopper_pearson(x: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) Clopper-Pearson interval for x successes in n trials."""
    if x < 0 or n <= 0 or x > n:
        raise ValueError("need 0 <= x <= n and n > 0")
    lo = 0.0 if x == 0 else float(_beta_dist.ppf(alpha / 2, x, n - x + 1))
    hi = 1.0 if x == n else float(_beta_dist.ppf(1 - alpha / 2, x + 1, n - x))
    return lo, hi


@dataclass(frozen=True)
class AuditedPrevalence:
    point: float
    lower: float
    upper: float
    count: float
    n_total: int


def audited_prevalence(n_flag: int, flag_pos: int, n_unflag: int, unflag_pos: int,
                       n_unflag_sample: int, screen_se: float,
                       alpha: float = 0.05) -> AuditedPrevalence:
    """Corpus prevalence from a flagged census plus an audited unflagged sample count."""
    if not 0 < screen_se <= 1:
        raise ValueError("screen_se must be in (0, 1]")
    if not 0 <= flag_pos <= n_flag:
        raise ValueError("need 0 <= flag_pos <= n_flag")
    n_total = n_flag + n_unflag

    def corpus(unflag_rate: float) -> float:
        return (flag_pos + n_unflag * unflag_rate / screen_se) / n_total

    lo, hi = clopper_pearson(unflag_pos, n_unflag_sample, alpha)
    point = corpus(unflag_pos / n_unflag_sample)
    return AuditedPrevalence(point, corpus(lo), corpus(hi), point * n_total, n_total)


def floor_imputed(n_unflag: int, unflag_pos: int, n_unflag_sample: int,
                  screen_se: float) -> float:
    """Documents the 1/se sensitivity correction adds: the expected count of true unflagged
    positives the screen-judge missed. A census of the joint-negative mass checks it."""
    return n_unflag * (unflag_pos / n_unflag_sample) * (1 / screen_se - 1)


def tally(path: str, label_column: str = LABEL_COLUMN) -> Counter:
    """Count yes / no / indeterminate verdicts in an adjudication CSV."""
    with open(path, encoding="utf-8") as f:
        return Counter(r.get(label_column, "") for r in csv.DictReader(f) if r.get("doc_id"))


def gate_agreement(path_a: str, path_b: str, label_column: str = LABEL_COLUMN) -> tuple[int, int]:
    """(documents where two adjudicators agree on yes versus not-yes, documents compared)."""
    def load(p):
        with open(p, encoding="utf-8") as f:
            return {r["doc_id"]: r.get(label_column) == "yes" for r in csv.DictReader(f) if r.get("doc_id")}
    a, b = load(path_a), load(path_b)
    common = set(a) & set(b)
    return sum(1 for d in common if a[d] == b[d]), len(common)


def _fmt(est: AuditedPrevalence) -> str:
    return (f"{est.point:.2%} (~{est.count:,.0f} of {est.n_total:,}); "
            f"exact 95% interval {est.lower:.2%} to {est.upper:.2%}")


def report(c: dict) -> list[str]:
    """Every headline figure the paper reports, from published aggregate counts."""
    base = dict(n_flag=c["n_flag"], n_unflag=c["n_unflag"],
                n_unflag_sample=c["n_unflag_sample"], screen_se=c["screen_se"])
    fl, un = c["flagged_census"], c["unflagged_audit"]
    out = []
    primary = audited_prevalence(flag_pos=fl["primary_yes"], unflag_pos=un["primary_yes"], **base)
    out.append(f"primary (flagged and unflagged by the primary tier): {_fmt(primary)}")
    sec = audited_prevalence(flag_pos=fl["secondary_yes"], unflag_pos=un["primary_yes"], **base)
    out.append(f"secondary tier on the flagged census:               {_fmt(sec)}")
    both = audited_prevalence(flag_pos=fl["primary_yes"], unflag_pos=un["both_tiers_yes"], **base)
    out.append(f"unflagged count = documents both tiers confirm:     {_fmt(both)}")
    union = audited_prevalence(flag_pos=fl["primary_yes"], unflag_pos=un["either_tier_yes"], **base)
    out.append(f"unflagged count = documents either tier confirms:   {_fmt(union)}")
    worst_f = audited_prevalence(flag_pos=fl["primary_yes"] + fl["primary_indeterminate"],
                                 unflag_pos=un["primary_yes"], **base)
    out.append(f"flagged indeterminates counted as positive:         {_fmt(worst_f)}")
    worst_all = audited_prevalence(flag_pos=fl["primary_yes"] + fl["primary_indeterminate"],
                                   unflag_pos=un["primary_yes"] + un["primary_indeterminate"], **base)
    out.append(f"all indeterminates counted as positive:             {_fmt(worst_all)}")
    lo, hi = clopper_pearson(un["primary_yes"], c["n_unflag_sample"])
    out.append(f"unflagged stratum rate {un['primary_yes']}/{c['n_unflag_sample']}: "
               f"exact 95% interval {lo:.3%} to {hi:.3%}")
    imp = floor_imputed(c["n_unflag"], un["primary_yes"], c["n_unflag_sample"], c["screen_se"])
    out.append(f"missed positives the sensitivity correction imputes: {imp:.1f} "
               f"(floor census found {c.get('floor_census_primary_yes', 'n/a')})")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("counts", nargs="?", help="JSON file of aggregate counts (see examples/)")
    ap.add_argument("--verdicts", help="flagged-census adjudication CSV")
    ap.add_argument("--unflagged-verdicts", help="unflagged-audit adjudication CSV")
    ap.add_argument("--n-flag", type=int)
    ap.add_argument("--n-unflag", type=int)
    ap.add_argument("--n-unflag-sample", type=int)
    ap.add_argument("--screen-se", type=float)
    a = ap.parse_args()
    if a.counts:
        with open(a.counts, encoding="utf-8") as f:
            print("\n".join(report(json.load(f))))
        return
    if not (a.verdicts and a.unflagged_verdicts and a.n_flag and a.n_unflag
            and a.n_unflag_sample and a.screen_se):
        ap.error("give a counts JSON, or both verdict CSVs plus all four design numbers")
    fl, un = tally(a.verdicts), tally(a.unflagged_verdicts)
    if sum(fl.values()) != a.n_flag:
        ap.error(f"the flagged CSV holds {sum(fl.values())} verdicts; a census needs all {a.n_flag}")
    est = audited_prevalence(a.n_flag, fl["yes"], a.n_unflag, un["yes"], a.n_unflag_sample, a.screen_se)
    print(f"flagged census verdicts: {dict(fl)}")
    print(f"unflagged audit verdicts: {dict(un)}")
    print(f"corpus prevalence: {_fmt(est)}")


if __name__ == "__main__":
    main()
