<!-- writing-standard:ignore: 'rare'/'rarely' are the technical construct terms (rare latent constructs), not ornamental usage -->
# No-gold prevalence estimation for rare latent constructs

A construct-agnostic toolkit for estimating the prevalence of a rare, latent behavioral construct in a large corpus **without a gold standard**, by combining a cheap noisy screen with a cross-family ensemble of LLM judges.

## Methods
- **Horvitz-Thompson** stratified prevalence + analytical variance; Neyman allocation; Beta-Binomial and Clopper-Pearson zero-event upper bounds (`src/ht_prevalence.py`).
- **Hui-Walter / Dawid-Skene latent class**: recover each judge's sensitivity/specificity AND prevalence from agreement alone, no gold standard, given conditionally-independent judges across populations with different base rates (`src/latent_class.py`).
- **Rogan-Gladen** correction of a single cheap judge's observed rate using the no-gold se/sp estimates.
- **Fightin' Words** (Monroe et al. 2008) log-odds + log-likelihood collocations to rediscover a construct's lexical signature from ensemble-consensus labels (`src/signature_mining.py`).
- **Decisive-set selection** for the targeted audit; it picks every unflagged document the high-sensitivity screen-judge calls positive and splits them into the decisive set (every confirmer judge said no) and the rest (`src/decisive_set.py`).
- **Blind adjudication harness**; each document goes to an independent stronger model family with only the zero-shot rubric and the document text, through any command line you supply (`src/blind_audit.py`).
- **Audit-anchored prevalence**; it combines a census of the flagged stratum with the audited unflagged count, corrects for the screen-judge's sensitivity, and carries exact Clopper-Pearson bounds through to a corpus interval (`src/audit_estimate.py`).

## Reproduce the paper's audited numbers
`examples/caretaker_counts.json` holds the aggregate counts I published in the paper (stratum sizes, the audit verdict tallies for each Claude tier, the screen-judge sensitivity). It holds no document text or identifiers. To recompute the headline figures:

```
pip install -r requirements.txt
python src/audit_estimate.py examples/caretaker_counts.json
```

You should see a corpus prevalence of 0.39% (about 353 of 89,982) with an exact 95% interval of 0.27% to 0.74%, 0.38% with the Sonnet census, 0.47% with the flagged indeterminates counted as positive, and 1.81% (about 1,626) with every indeterminate counted as positive. The run also prints the unflagged-only variants (0.32% for the one document both tiers confirm, 0.46% for the three either tier confirms) and the 1.6 missed positives the sensitivity correction imputes, against the 2 the floor census found. `python src/test_audit_estimate.py` checks the same figures.

To run the audit on your own corpus, the order is `decisive_set.py` on your judge prediction files, then `blind_audit.py` on the selected documents (attach the text yourself), then `audit_estimate.py --verdicts ... --unflagged-verdicts ...` with your stratum sizes.

## Why no gold standard
At frontier scale there is often no ground truth for a rare construct. The lineage is measurement science: estimating test accuracy and prevalence with no gold standard is Hui & Walter (1980); the base-rate problem is Meehl & Rosen (1955). See `METHODS_CROSSWALK.md` for the full measurement-science / ML mapping and references.

## Input format
`src/latent_class.py` reads one `predictions_<judge>.csv` per judge from its own directory, keyed on `doc_id`. The verdict column defaults to `is_target_construct_instance` (values `yes` / `no`; anything else is treated as an abstention). Point it at your own column with the `LC_LABEL_COLUMN` environment variable, for example `LC_LABEL_COLUMN=is_sleep_nudge python src/latent_class.py`. Requirements are in `requirements.txt` (scipy is needed by `ht_prevalence.py` and the test).

Tests: `python src/test_ht_prevalence.py` (12 closed-form checks), `python src/test_audit_estimate.py` (9 checks, including the paper's figures) and `python src/test_audit_pipeline.py` (6 checks on synthetic records).

_The construct-specific judge rubric, codebook, corpus data, and application results are maintained in a separate private repository._
