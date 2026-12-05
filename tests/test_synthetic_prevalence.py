"""
Each estimator and its interval, checked on synthetic data whose true prevalence is known.

The simulations use fixed seeds, so a run is reproducible; the tolerances leave room for
Monte Carlo noise and are far tighter than the failure a broken estimator would produce.
Run:  python -m pytest tests -q
"""
from __future__ import annotations

import csv
import os
import tempfile

import numpy as np
import pytest

from nogold_prevalence.audit_estimate import audited_prevalence, clopper_pearson
from nogold_prevalence.ht_prevalence import (Stratum, beta_binomial_upper,
                                              clopper_pearson_upper,
                                              horvitz_thompson_prevalence,
                                              neyman_allocation)
from nogold_prevalence.latent_class import bootstrap_ci, em, load, rogan_gladen
from nogold_prevalence.signature_mining import fightin_words


def test_horvitz_thompson_interval_covers_the_true_prevalence():
    rng = np.random.default_rng(11)
    sizes, rates, draws = (2000, 8000), (0.30, 0.05), (200, 400)
    truth = sum(n * r for n, r in zip(sizes, rates)) / sum(sizes)
    hits, points = 0, []
    for _ in range(1000):
        strata = []
        for i, (N, r, n) in enumerate(zip(sizes, rates, draws)):
            pop = np.zeros(N, dtype=int)
            pop[: round(N * r)] = 1
            strata.append(Stratum(f"s{i}", N, n, int(rng.choice(pop, n, replace=False).sum())))
        est = horvitz_thompson_prevalence(strata)
        points.append(est.p_hat)
        hits += est.ci_low <= truth <= est.ci_high
    assert abs(np.mean(points) - truth) < 0.002
    assert 0.92 <= hits / 1000 <= 0.98


def test_neyman_allocation_beats_proportional_allocation_on_variance():
    N, p = [2000, 8000], [0.30, 0.05]
    S = [(r * (1 - r)) ** 0.5 for r in p]
    neyman = neyman_allocation(N, S, 600)
    proportional = [120, 480]

    def var(alloc):
        return sum((n / sum(N)) ** 2 * s ** 2 / a for n, s, a in zip(N, S, alloc))

    assert sum(neyman) == 600 and var(neyman) < var(proportional)


def test_zero_event_upper_bounds_cover_the_true_rate():
    rng = np.random.default_rng(5)
    true_rate, n, trials = 0.012, 300, 4000
    xs = rng.binomial(n, true_rate, trials)
    cp = np.mean([clopper_pearson_upper(int(x), n) >= true_rate for x in xs])
    bb = np.mean([beta_binomial_upper(int(x), n) >= true_rate for x in xs])
    assert cp >= 0.95
    assert bb >= 0.93


def test_exact_two_sided_interval_covers_at_least_nominal():
    rng = np.random.default_rng(6)
    true_rate, n = 0.004, 1500
    xs = rng.binomial(n, true_rate, 3000)
    cover = np.mean([clopper_pearson(int(x), n)[0] <= true_rate <= clopper_pearson(int(x), n)[1]
                     for x in xs])
    assert cover >= 0.95


def test_audit_anchored_estimate_recovers_known_prevalence_and_covers():
    n_flag, flag_rate = 500, 0.4
    n_unflag, unflag_rate, screen_se, sample = 50000, 0.003, 0.98, 1500
    truth = (n_flag * flag_rate + n_unflag * unflag_rate) / (n_flag + n_unflag)
    rng = np.random.default_rng(7)
    points, hits = [], 0
    for _ in range(2000):
        flag_pos = int(rng.binomial(n_flag, flag_rate))
        audited = int(rng.binomial(sample, unflag_rate * screen_se))
        est = audited_prevalence(n_flag, flag_pos, n_unflag, audited, sample, screen_se)
        points.append(est.point)
        hits += est.lower <= truth <= est.upper
    assert abs(np.mean(points) - truth) < 0.0003
    assert hits / 2000 >= 0.93


def _synthetic_panel(n, prevalence, se, sp, seed, abstain=0.0):
    rng = np.random.default_rng(seed)
    z = rng.random(n) < prevalence
    obs = {i: {} for i in range(n)}
    for name in se:
        p_yes = np.where(z, se[name], 1 - sp[name])
        votes = rng.random(n) < p_yes
        gone = rng.random(n) < abstain
        for i in range(n):
            obs[i][name] = None if gone[i] else int(votes[i])
    return list(se), list(range(n)), obs, z


SE = {"a": 0.90, "b": 0.80, "c": 0.85}
SP = {"a": 0.95, "b": 0.90, "c": 0.97}


def test_latent_class_recovers_prevalence_and_judge_accuracy_without_labels():
    names, ids, obs, _ = _synthetic_panel(4000, 0.25, SE, SP, seed=1)
    p, se, sp, _ = em(names, ids, obs)
    assert abs(p - 0.25) < 0.02
    for n in names:
        assert abs(se[n] - SE[n]) < 0.06 and abs(sp[n] - SP[n]) < 0.03


def test_latent_class_treats_indeterminate_as_abstention():
    names, ids, obs, _ = _synthetic_panel(4000, 0.10, SE, SP, seed=2, abstain=0.2)
    p, *_ = em(names, ids, obs)
    assert abs(p - 0.10) < 0.02


def test_latent_class_bootstrap_interval_covers_the_truth():
    names, ids, obs, _ = _synthetic_panel(800, 0.15, SE, SP, seed=3)
    lo, hi = bootstrap_ci(names, ids, obs, B=60)
    assert lo <= 0.15 <= hi and hi - lo < 0.12


def test_latent_class_reads_prediction_files_from_a_directory():
    names, ids, obs, _ = _synthetic_panel(600, 0.2, SE, SP, seed=4)
    word = {1: "yes", 0: "no", None: "indeterminate"}
    with tempfile.TemporaryDirectory() as tmp:
        for n in names:
            with open(os.path.join(tmp, f"predictions_{n}.csv"), "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["doc_id", "source_stratum", "is_target_construct_instance"])
                w.writerows([f"d{i}", "all", word[obs[i][n]]] for i in ids)
        got_names, got_ids, got_obs, _ = load(names, tmp, min_docs=100)
        with pytest.raises(SystemExit):
            load(names, os.path.join(tmp, "missing"))
    assert got_names == sorted(names) and len(got_ids) == 600
    p, *_ = em(got_names, got_ids, got_obs)
    assert abs(p - 0.2) < 0.04


def test_rogan_gladen_inverts_the_misclassification_exactly():
    truth, se, sp = 0.07, 0.9, 0.95
    observed = truth * se + (1 - truth) * (1 - sp)
    assert abs(rogan_gladen(observed, se, sp) - truth) < 1e-12
    assert rogan_gladen(0.0, se, sp) == 0.0 and rogan_gladen(1.0, se, sp) == 1.0
    with pytest.raises(ValueError):
        rogan_gladen(0.1, 0.5, 0.5)


def test_fightin_words_ranks_the_planted_term_first():
    rng = np.random.default_rng(8)
    filler = ["table", "window", "river", "garden", "engine", "paper", "bottle", "street"]
    pos = [" ".join(rng.choice(filler, 12)) + " lantern" for _ in range(30)]
    neg = [" ".join(rng.choice(filler, 12)) for _ in range(60)]
    ranked, *_ = fightin_words(pos, neg)
    assert ranked[0][0] == "lantern" and ranked[0][1] > 3
