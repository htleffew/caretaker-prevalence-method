<!-- writing-standard:ignore: 'rare'/'rarely' are the technical construct terms (rare latent constructs), not ornamental usage -->
# nogold-prevalence

No-gold prevalence estimation for rare latent constructs. The package estimates how often a rare behavior shows up in a large corpus when no gold standard exists, by combining a cheap noisy screen with a cross-family panel of LLM judges and a targeted audit by a stronger model. It is the code behind Leffew (2026), "Measuring low-prevalence model behaviors without a gold standard" (see [Citing](#citing)).

## Install

```
pip install nogold-prevalence
```

Until the first release is on PyPI, install from a clone of this repository:

```
git clone https://github.com/htleffew/caretaker-prevalence-method
cd caretaker-prevalence-method
pip install .
```

It needs Python 3.9 or later and scipy. `pip install "nogold-prevalence[signature]"` adds NLTK for the signature-mining step.

## Quickstart: reproduce the paper's headline number

The paper's headline is a corpus prevalence of 0.39% (about 353 of 89,982 documents) with an exact 95% interval of 0.27% to 0.74%. The counts below are the published aggregates: a census of 586 flagged documents (232 confirmed), an audited random sample of 1,500 unflagged documents (2 confirmed), and a screen-judge sensitivity of 0.987.

```python
from nogold_prevalence.audit_estimate import audited_prevalence

est = audited_prevalence(n_flag=586, flag_pos=232, n_unflag=89396,
                         unflag_pos=2, n_unflag_sample=1500, screen_se=0.987)
print(f"{est.point:.2%} (~{est.count:,.0f} of {est.n_total:,}); "
      f"95% interval {est.lower:.2%} to {est.upper:.2%}")
```

This prints `0.39% (~353 of 89,982); 95% interval 0.27% to 0.74%`.

The same counts are in `examples/caretaker_counts.json` (aggregates only; no document text or identifiers), and the command line prints every variant the paper reports:

```
nogold-audit-estimate examples/caretaker_counts.json
```

You should see 0.38% with the Sonnet census, 0.47% with the flagged indeterminates counted as positive, 1.81% (about 1,626) with every indeterminate counted as positive, the unflagged-only variants (0.32% for the one document both tiers confirm, 0.46% for the three either tier confirms), and the 1.6 missed positives the sensitivity correction imputes, against the 2 the floor census found.

## Methods
- **Horvitz-Thompson** stratified prevalence + analytical variance; Neyman allocation; Beta-Binomial and Clopper-Pearson zero-event upper bounds (`nogold_prevalence.ht_prevalence`).
- **Hui-Walter / Dawid-Skene latent class**: recover each judge's sensitivity/specificity AND prevalence from agreement alone, no gold standard, given conditionally-independent judges across populations with different base rates (`nogold_prevalence.latent_class`).
- **Rogan-Gladen** correction of a single cheap judge's observed rate using the no-gold se/sp estimates (`rogan_gladen` in `nogold_prevalence.latent_class`).
- **Fightin' Words** (Monroe et al. 2008) log-odds + log-likelihood collocations to rediscover a construct's lexical signature from ensemble-consensus labels (`nogold_prevalence.signature_mining`).
- **Decisive-set selection** for the targeted audit; it picks every unflagged document the high-sensitivity screen-judge calls positive and splits them into the decisive set (every confirmer judge said no) and the rest (`nogold_prevalence.decisive_set`).
- **Blind adjudication harness**; each document goes to an independent stronger model family with only the zero-shot rubric and the document text, through any command line you supply (`nogold_prevalence.blind_audit`).
- **Audit-anchored prevalence**; it combines a census of the flagged stratum with the audited unflagged count, corrects for the screen-judge's sensitivity, and carries exact Clopper-Pearson bounds through to a corpus interval (`nogold_prevalence.audit_estimate`).

## Why no gold standard
At frontier scale there is often no ground truth for a rare construct. The lineage is measurement science: estimating test accuracy and prevalence with no gold standard is Hui & Walter (1980); the base-rate problem is Meehl & Rosen (1955). See `METHODS_CROSSWALK.md` for the full measurement-science / ML mapping and references.

## Command-line tools

| Command | Does |
|---|---|
| `nogold-decisive-set` | Picks the unflagged documents the screen-judge calls positive and splits them into decisive and non-decisive. |
| `nogold-blind-audit` | Sends each selected document to an adjudicator command you supply, with only the rubric and the text. |
| `nogold-audit-estimate` | Computes the audit-anchored prevalence and interval from counts or verdict CSVs. |
| `nogold-latent-class` | Fits the latent-class model to `predictions_<judge>.csv` files in `--dir`. |
| `nogold-signature` | Mines distinguishing terms from `silver_consensus.csv` in `--dir`. |

To run the audit on your own corpus, the order is `nogold-decisive-set` on your judge prediction files, then `nogold-blind-audit` on the selected documents (attach the text yourself), then `nogold-audit-estimate --verdicts ... --unflagged-verdicts ...` with your stratum sizes.

## Input format
`nogold-latent-class` reads one `predictions_<judge>.csv` per judge from the directory you give with `--dir`, keyed on `doc_id`. The verdict column defaults to `is_target_construct_instance` (values `yes` / `no`; anything else is treated as an abstention). Point it at your own column with the `LC_LABEL_COLUMN` environment variable, for example `LC_LABEL_COLUMN=is_sleep_nudge nogold-latent-class --dir predictions/`. The audit tools read `AUDIT_LABEL_COLUMN` and `DS_LABEL_COLUMN` the same way.

## Tests

```
pip install -e ".[test]"
python -m pytest tests -q
```

The tests pin each estimator to a closed-form case, then check it on synthetic data with a known prevalence: coverage of the Horvitz-Thompson, Clopper-Pearson and audit-anchored intervals, recovery of prevalence and judge accuracy by the latent-class model without labels, and the paper's published figures.

## Citing

See `CITATION.cff`, which GitHub shows under "Cite this repository".

_The construct-specific judge rubric, codebook, corpus data, and application results are maintained in a separate private repository._