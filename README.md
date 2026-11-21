# RESOLVAge

RESOLVAge estimates mortality-equivalent physiological age from incomplete clinical
panels. A SHA-256-locked model developed in NHANES III combines up to 16 routine
hematologic, biochemical and anthropometric measurements, decomposes physiological
age acceleration across five organ systems (`Imm`, `Heme`, `Metab`, `Renal`, `Soma`),
quantifies measurement support via an analytical Information Completeness Index (ICI),
and provides split-conformal 95% complete-panel reconstruction intervals. Policy-bound
sequential reflex assay selection (`RESOLVAge-Adapt`), intersection-locked longitudinal
pace estimation and supported-axis competing-risks inference (`resolvage.laws`) share
the same locked engine.

## Scope

This repository provides the standalone scoring, reconstruction-interval, sequential
reflex, longitudinal-pace and supported-axis statistical inference Python package,
together with a zero-dependency offline HTML calculator and synthetic worked examples.
Scoring uses the distributed NHANES III numerical assets locally and never refits
biomarker weights or connects to external servers.

## Installation

Python 3.10 or later is required.

```bash
python -m pip install "git+https://github.com/hyu020/RESOLVAge.git@v1.0.0"
```

For survival currency, competing-risks decomposition and meta-analysis functions in
`resolvage.laws`, install the `analysis` extra:

```bash
git clone https://github.com/hyu020/RESOLVAge.git
cd RESOLVAge
python -m pip install ".[analysis]"
```

## Quick start

```python
import pandas as pd
from resolvage import RESOLVAgeEngine

patients = pd.DataFrame([
    {"age": 60, "sex_female": 1, "wbc": 6.1, "lymph_pct": 30,
     "rdw_cv": 13.0, "mcv": 90, "hemoglobin": 13.8, "platelets": 240,
     "sbp": 124, "bmi": 25.2, "whtr": 0.51}
])

engine = RESOLVAgeEngine.load_default()
scores = engine.predict(patients)
print(scores[["resolv_age", "resolv_delta_age", "resolv_ici",
              "resolv_age_ci95_low", "resolv_age_ci95_high"]])

next_assays = engine.recommend_next_assays(patient_row=patients.iloc[0])
print(next_assays.attrs["status"], next_assays.attrs["lam_certified"])
print(next_assays[["candidate_biomarker", "expected_pflip_reduction_per_cost"]])
```

`sex_female` encodes sex as `1` for female and `0` for male. Unmeasured assay columns
may be omitted or set to `NaN`. Supply measurements in the documented clinical units;
the package does not infer laboratory units automatically.

## Documentation

- [User guide and function reference (PDF)](docs/RESOLVAge-manual.pdf)
- [User guide and function reference (Markdown)](docs/RESOLVAge-manual.md)
- [User guide and function reference (HTML)](docs/RESOLVAge-manual.html)
- [Executable vignette](vignettes/RESOLVAge.qmd)
- [Complete input specification](docs/input-specification.md)
- [Model description and statistical scope](docs/model-description.md)
- [Worked Python example](examples/quick_start.py)
- [Offline browser calculator](calculator/RESOLVAge.html)

Open `calculator/RESOLVAge.html` directly in any modern browser for local offline evaluation.

## Interpreting the output

Physiological age acceleration (`resolv_delta_age`) is estimated physiological age
minus chronological age in years. Five-axis contributions sum to `resolv_delta_age`,
and an axis is considered directly supported only when at least one constituent assay
is observed and axis `ICI >= 0.40` (with serum creatinine anchoring `Renal`).

Reconstruction intervals (`resolv_age_ci95_low`, `resolv_age_ci95_high`) bound the
individual's complete 16-marker model score rather than future clinical events.
Frozen absolute mortality risk columns use the NHANES III baseline hazard; across
populations or eras with different background mortality, use `fit_baseline_hazard_offset`
for 1-parameter baseline-hazard recalibration (`calibration-in-the-large`) while
preserving all locked biomarker weights. Adaptive stopping certificates apply strictly
to the calibrated starting panels, targets and acquisition units in `CALIBRATED_POLICIES`.
The software is intended for research use.

## Verification

```bash
python -m pip install ".[test]"
python -m pytest -q
python examples/quick_start.py
```

Example tables and regression fixtures contain synthetically generated records rather
than participant data. See [NEWS.md](NEWS.md) for release notes and
[CITATION.cff](CITATION.cff) for citation metadata.

## License

MIT License. Copyright (c) 2026 Huichuan Yu (<yuhch5@mail.sysu.edu.cn>).
