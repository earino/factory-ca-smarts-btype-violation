---
license: other
license_name: upstream-terms-preserved
license_link: LICENSE.md
task_categories:
- tabular-classification
configs:
- config_name: default
  data_files:
  - split: train
    path: extract/public/train.csv
  - split: validation
    path: extract/public/eval.csv
  - split: test
    path: extract/private/holdout.csv
---

<!-- dataset-factory:links -->
**Dataset Factory · v-30fb6c771a3b7095**

[Dataset website](https://earino.github.io/factory-ca-smarts-btype-violation/versions/v-30fb6c771a3b7095/) · [GitHub release](https://github.com/earino/factory-ca-smarts-btype-violation/releases/tag/v-30fb6c771a3b7095) · [Hugging Face](https://huggingface.co/datasets/earino/factory-ca-smarts-btype-violation/tree/v-30fb6c771a3b7095) · [Catalogue](https://earino.github.io/dataset-factory-site/)

Artifact: 56e62652f16688515308ef65e02fbb24df09c6a5a8fe77544959c5def06ce840
<!-- /dataset-factory:links -->

# Will a first routine California construction or industrial stormwater compliance inspection find a violation?

At the start of a Construction or Industrial site's first recorded B Type stormwater compliance inspection, will that inspection record at least one violation?

Derived from California State Water Resources Control Board. This is not its official product.

Prediction time: Immediately before the first recorded Construction/Industrial B Type compliance inspection for the site, using permit/application, site and scheduling attributes recorded for that inspection. This is a retrospective event-record prediction time; historical feature availability is not independently verified.

Evaluation scope: `retrospective_research`. Public validation is development data. The downloadable labeled holdout is public; it is not cryptographically sealed. No final holdout benchmark score is claimed.

## Measured baseline

The existing runner was used unchanged on public validation. See `evaluation.json` for rows, controls, per-year results and limitations.

```json
{
  "full_model": {
    "auc": 0.5992104518209456,
    "brier": 0.1528334644600546
  },
  "majority_prior": {
    "auc": 0.5,
    "brier": 0.15010253747696015
  },
  "calendar_identity": {
    "auc": 0.5196171645189479,
    "brier": 0.15006706531292396
  }
}
```

## Limitations

- Current-vintage 2026-11-30 snapshot; the first B Type inspection in this snapshot is not guaranteed to be the site's first-ever inspection, and reporting coverage changes over time.
- Inspection-to-violation linkage relies on the documented VIOLATION_SOURCE_ID field, not an enforced foreign key; some links may be missing, stale or mismatched.
- The label counts any inspection-sourced violation, including alleged violations later dismissed; it is not a severity measure.
- The source contains invalid dates and 'NA' strings; construction must coerce dates and filter to plausible ranges.
- California-only source; results do not generalize to other states or national stormwater programs.
- The public-domain/no-restriction designation is the publisher's catalog and rights statement; no separate legal opinion or worldwide dedication is asserted.
- The first-per-site restriction discards repeat inspections; results apply only to the first recorded B Type inspection of Construction or Industrial sites.
- Inspection targeting is not random, so predictive associations should not be interpreted causally.
- Current 2026-11-30 snapshot; the first B Type inspection in this snapshot is not guaranteed to be the site first-ever inspection, and reporting coverage changes over time.
- Inspection-to-violation linkage relies on the documented VIOLATION_SOURCE_ID field, not an enforced foreign key; missing or mismatched links can make outcomes uncertain.
- The source contains invalid dates and NA strings; construction coerces dates, filters to the declared range and fails on unusable selected join keys rather than labeling them negative.
- The first-per-site restriction discards repeat inspections; results apply only to the first recorded Construction/Industrial B Type inspection.
- Site attributes can be missing; missing categorical and numeric values are preserved as empty rather than imputed as zero.
- Historical pre-inspection availability of permit, site and scheduling attributes is assumed, not verified by a full-row availability ledger.
- No uncertainty interval; observed differences do not establish universal headroom

## Loading and reproduction

Verify all downloaded files with `verify_dataset.py`. CSV splits live under `extract/`; `meta.json` declares the target and identifiers. `MANIFEST.json` binds data, source snapshot, code and measured evidence.

To reconstruct without network source drift, extract `source-snapshot.tar.gz` into a new cache directory, install `reproduction/requirements.txt` in an isolated Python environment, then run `python reproduction/dataset_run.py --output NEW_EMPTY_DIRECTORY --source-cache CACHE_DIRECTORY`. Compare the qualification artifact digest with this manifest. This performs full validation and baseline evaluation and may need worker resources.

See `LICENSE.md` for source terms and preserved attribution.
