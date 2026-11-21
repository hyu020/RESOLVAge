# Package information

| Field | Value |
|---|---|
| Package | RESOLVAge (`resolvage`) |
| Version | 1.0.0 |
| Date | 21 November 2026 |
| Title | Measurement-aware physiological age from incomplete clinical panels |
| Author and maintainer | Huichuan Yu <yuhch5@mail.sysu.edu.cn> |
| License | MIT |
| Requires | Python >=3.10; NumPy >=1.24; pandas >=2.0; SciPy >=1.11 |
| Analysis extra | lifelines >=0.28; statsmodels >=0.14 |
| Repository | https://github.com/hyu020/RESOLVAge |

This manual contains a worked user guide, a complete input specification, a statistical
model description and a function reference organized by Description, Usage, Arguments,
Details, Value and Examples.



# User guide

## Introduction

Routine clinical encounters differ in the laboratory and anthropometric measurements
they contain. RESOLVAge estimates mortality-equivalent physiological age from the
observed panel, separates physiological age acceleration from measurement support via
the Information Completeness Index (ICI), and constructs calibrated complete-panel
reconstruction intervals. This vignette demonstrates scoring, organ-axis support,
policy-bound sequential assay selection and intersection-locked longitudinal analysis
on synthetically generated records.

## Installation

```bash
python -m pip install "git+https://github.com/hyu020/RESOLVAge.git@v1.0.0"
```

## Define synthetic observations

```python
import numpy as np
import pandas as pd
from resolvage import RESOLVAgeEngine
from resolvage.adapt import START_CBC6, START_TRIAGE, recommend_for_patient

patients = pd.DataFrame({
    "age": [45, 55, 60, 68, 73, 80],
    "sex_female": [1, 0, 1, 0, 1, 0],
    "wbc": [5.6, 6.1, 6.8, 7.5, 8.1, 7.0],
    "lymph_pct": [33, 30, 28, 25, 24, 27],
    "rdw_cv": [12.3, 12.8, 13.1, 13.6, 14.0, 13.8],
    "mcv": [88, 90, 91, 92, 90, 94],
    "hemoglobin": [13.6, 15.0, 13.7, 14.0, 12.8, 13.1],
    "platelets": [250, 235, 240, 220, 215, 205],
    "sbp": [115, 122, 128, 135, 140, 138],
    "bmi": [23, 25, 26, 27, 28, 26],
    "whtr": [.46, .49, .51, .54, .56, .53],
    "albumin": [45, 44, 43, 42, 40, 41],
    "creatinine": [65, 85, 72, 95, 88, 105],
    "glucose": [4.9, 5.2, 5.4, 5.8, 6.2, 5.7],
    "alp": [60, 68, 72, 80, 85, 78],
    "hdl": [1.6, 1.3, 1.5, 1.2, 1.4, 1.2],
    "triglycerides": [1.0, 1.3, 1.4, 1.7, 1.8, 1.5],
    "crp": [1.0, 2.0, 2.5, 4.0, 5.0, 3.5],
})
engine = RESOLVAgeEngine.load_default()
```

Supply measurements in the units documented in the input specification. Omit absent
columns or encode missing values as `NaN`; never substitute zero for unmeasured assays.

## Score a partial clinical panel

```python
partial = patients[["age", "sex_female", *START_TRIAGE]].copy()
scores = engine.predict(partial)
scores[["resolv_age", "resolv_delta_age", "resolv_ici",
        "resolv_age_ci95_low", "resolv_age_ci95_high"]].round(3)
```

`resolv_delta_age` reports physiological age minus chronological age in years, and
`[resolv_age_ci95_low, resolv_age_ci95_high]` reconstructs the complete 16-biomarker
model score. Adding an assay can move the conditional point estimate in either
direction while monotonically increasing linearized projection information (`ICI`).

## Inspect organ-axis support

```python
axis_names = ["Imm", "Heme", "Metab", "Renal", "Soma"]
axis_columns = [f"resolv_delta_{axis}" for axis in axis_names]
np.testing.assert_allclose(scores[axis_columns].sum(axis=1),
                           scores["resolv_delta_age"], atol=1e-12)
scores[["resolv_ici_tier", "n_supported_axes", "unresolved_axes"]]
```

Axis values are additive mortality-equivalent attributions in years. Interpret an
individual axis clinically or in multivariable models only when at least one direct
assay in that axis is observed and its axis `ICI` is at least `0.40`. Here serum
creatinine is absent from the triage panel, so `Renal` is flagged in `unresolved_axes`.

## Policy-bound sequential reflex recommendations

```python
recommendations = engine.recommend_next_assays(patient_row=partial.iloc[2])
recommendations[["candidate_biomarker", "added_assays",
                 "expected_pflip_reduction_per_cost"]]
```

When the observed panel matches one of the 32 NHANES III-calibrated configurations in
`CALIBRATED_POLICIES`, `recommend_for_patient` automatically binds the corresponding
Learn-then-Test threshold (`0.21` for triage-start binary single-analyte evaluation
and `0.12` for EDTA CBC-6 binary single-analyte evaluation):

```python
cbc = patients.loc[2, ["age", "sex_female", *START_CBC6]]
decision = recommend_for_patient(engine, cbc)
{key: decision[key] for key in
 ["status", "policy_id", "p_flip", "lam_certified", "certified_stop"]}
```

Custom decision targets, non-standard partial panels or user-supplied thresholds return
`is_certified_policy=False` and `certified_stop=False` so exploratory rankings are
never conflated with NHANES III-calibrated stopping rules.

## Compare longitudinal visits on shared panels

```python
visit0 = patients.assign(sid=np.arange(len(patients)), calendar=2020.0)
visit1 = visit0.copy()
visit1["age"] += 3
visit1["calendar"] += 3
visit1["sbp"] += 2
visit1["albumin"] -= 0.5
visit1.loc[0, "crp"] = np.nan
pace = engine.compute_longitudinal_pace(visit0, visit1)
pace[["sid", "dt_years", "shared_biomarker_count", "shared_reviewable", "pace_raw_yr_per_yr"]]
```

Each participant is scored across visits strictly on their shared observed biomarker
intersection, eliminating panel-switch drift by construction. `pace_raw_yr_per_yr`
measures annualized change in physiological age acceleration (`yr/yr`); empirical-Bayes
assay-CV shrinkage requires an adequate cohort sample for substantive inference.

## Session information

```python
import platform
from importlib.metadata import version
import resolvage

{"Python": platform.python_version(), "RESOLVAge": resolvage.__version__,
 **{name: version(name) for name in ["numpy", "pandas", "scipy"]}}
```


# Input specification

Each row represents one observation. `age` is chronological age in years and
`sex_female` is 1 for female or 0 for male, as encoded in the development model.
Both columns are required. Assay columns are optional; missing values are encoded
as `NaN` or by omitting a column. A row requires at least one usable assay for an
age estimate. Non-numeric assay entries are treated as missing.

| Column | Measurement | Unit | Axis | Model clipping range |
|---|---|---|---|---|
| `wbc` | White blood cell count | 10^9/L | Imm | 0.8-60 |
| `lymph_pct` | Lymphocytes | % of white cells | Imm | 2-85 |
| `crp` | C-reactive protein | mg/L | Imm | 0-200 |
| `rdw_cv` | Red cell distribution width, coefficient of variation | % | Heme | 9.5-32 |
| `mcv` | Mean corpuscular volume | fL | Heme | 55-125 |
| `hemoglobin` | Hemoglobin | g/dL | Heme | 6-21 |
| `platelets` | Platelet count | 10^9/L | Heme | 30-800 |
| `albumin` | Serum albumin | g/L | Metab | 20-58 |
| `glucose` | Blood glucose | mmol/L | Metab | 2.2-35 |
| `alp` | Alkaline phosphatase | U/L | Metab | 15-800 |
| `hdl` | HDL cholesterol | mmol/L | Metab | 0.3-4 |
| `triglycerides` | Triglycerides | mmol/L | Metab | 0.2-20 |
| `creatinine` | Serum creatinine | micromol/L | Renal | 25-1200 |
| `sbp` | Systolic blood pressure | mmHg | Soma | 75-240 |
| `bmi` | Body mass index | kg/m^2 | Soma | 13-65 |
| `whtr` | Waist-to-height ratio | dimensionless | Soma | 0.30-1.05 |

These are numerical clipping limits used by the fitted model, not reference
intervals or treatment targets. Positive values outside a limit are clipped;
zero and negative values are missing except that CRP can be zero. Missingness is
established before clipping. Units must be converted before calling the package.
For example, hemoglobin in g/L must be divided by 10, and albumin in g/dL must be
multiplied by 10.

CRP is historically aligned to the NHANES III detection limit: values below
3 mg/L are replaced by 3/sqrt(2) mg/L before transformation. Creatinine must use
the assay scale appropriate to the model; the package does not identify a
laboratory's calibration from the number alone.

## Optional derived measurements

`harmonize_physiological_identities` fills missing values only. A directly
recorded target value is retained.

| Optional columns | Derived column | Rule |
|---|---|---|
| `mch_pg`, `mchc_g_l` | `mcv` | 1000 * MCH / MCHC, with positive MCH and MCHC >100 g/L |
| `weight_kg`, `height_m` | `bmi` | weight / height^2, for weight >20 kg and 1.1 < height <2.3 m |
| `waist_cm`, `height_m` | `whtr` | waist / (100 * height), for 40 < waist <200 cm and 1.1 < height <2.3 m |
| `neutrophil_abs`, `lymphocyte_abs`, optional `monocyte_abs` | `wbc`, `lymph_pct` | Approximate leukocyte reconstruction, using absolute counts in 10^9/L |

The leukocyte rule uses (neutrophils + lymphocytes + monocytes)/0.97 when
monocytes are available and non-negative, otherwise
(neutrophils + lymphocytes)/0.91. Lymphocyte percentage is then 100 times the
absolute lymphocyte count divided by WBC. These fraction assumptions make the
leukocyte rule an approximation. Disable it with
`allow_leukocyte_conservation=False` in `predict` when direct counts are required.

## Longitudinal and outcome data

Longitudinal methods additionally require a participant identifier (`sid` by
default) and observation time (`calendar` by default), in years on a common
numeric scale. Two-visit data must have unique identifiers within each visit.
Multiwave data must have one row per participant and time.

Survival methods take positive follow-up time `t`, event indicator `e` (0 or 1),
and optional cluster, weight and cause columns. Keep the original assay columns
alongside score columns when evaluating direct organ support. Cluster identifiers
must represent the sampling or dependence structure of the analysis.


# Model description

RESOLVAge uses a locked physiological state model and bilateral proportional-hazards
Gompertz mortality model developed once in NHANES III (1988–1994). Sex-specific
normative trajectories, survey-weighted expectation–maximization residual covariance
(`Sigma`) across incomplete panels and non-negative bilateral Gompertz slopes were
estimated in 11,388 adults across 68 derivation clusters (5,160 deaths). Disjoint
calibration clusters comprised 4,883 adults across 30 clusters (1,940 deaths), of
whom 3,430 complete 16-biomarker panels across 25 clusters supplied split-conformal
interval multipliers and sequential reflex stopping thresholds.

## Hybrid conditional state architecture and age scale

Each assay is winsorized to documented numerical limits, transformed via its locked
link function (`log(x)`, `log(x + 0.1)` for CRP after mapping values below 3.0 mg/L
to `3/sqrt(2)` mg/L, or native linear scale), standardized against sex-specific
30–60-year medians and robust dispersion, and clipped to `[-6, 6]`. Positive and
negative departures from the sex-specific reference trajectory carry separate
non-negative Gompertz hazard slopes.

Point-estimate scoring integrates positive and negative departures in closed form
using exact Gaussian folded-normal first moments under the conditional mean
`mu_{M|O}` and conditional covariance `V_{M|O}` given observed assays `O`. The
resulting log-hazard predictor is inverted monotonically along sex-specific normative
reference curves over 18–110 years (a numerical interpolation domain rather than a
claim of clinical validation at every extreme age). Physiological age acceleration
(`resolv_delta_age`) equals estimated physiological age minus chronological age.

## Organ-axis attributions and Information Completeness Index (ICI)

Physiological age acceleration is partitioned additively across five physiological
axes: immune-inflammatory (`Imm`), hematologic (`Heme`), metabolic-hepatic (`Metab`),
renal (`Renal`) and somatic-hemodynamic (`Soma`), allocating minor grid-interpolation
residuals proportionally to attributed axis magnitudes so the five axes sum to
`resolv_delta_age`. Axis values are mortality-equivalent attributions in years from a
joint systemic model rather than five separately fitted clocks; serum creatinine is
the sole direct assay in `Renal`.

The analytical Information Completeness Index (`ICI`) quantifies the fraction of prior
linearized hazard-projection variance at the age-55 sex-averaged reference state
resolved by the observed assay mask `O`. By Schur-complement positive semidefiniteness,
neither global `ICI` nor any organ-axis `ICI` ever decreases when an assay is added.
An organ axis is marked supported when at least one constituent assay is directly
observed and axis `ICI >= 0.40`. `High` measurement support requires global
`ICI >= 0.65` with at least four supported axes; `Standard` precision eligibility
requires global `ICI >= 0.30` with at least two supported axes; sparser panels are
labeled `Screening-Only` (`resolv_reviewable = False`).

## Full-panel reconstruction intervals and baseline-hazard calibration

Around each partial-panel score (`k = |O| < 16`), RESOLVAge constructs nominal 95%
split-conformal reconstruction intervals for the individual's complete 16-biomarker
model score using 256 scrambled-Sobol draws from a conditional multivariate Student-t
reference (`nu = 5`; Ding, 2016) with Mahalanobis squared distance `d_O`. Conditional
dispersion inflates proportionally when `d_O > k` and retains a conservative variance
floor at `V_{M|O} * (nu + k - 2) / (nu + k)` whenever `d_O <= k`. Raw half-widths
(with a 0.05-year grid floor) are scaled by finite-sample split-conformal order
statistics (Lei et al., 2018) estimated in the 25 held-out NHANES III calibration
clusters, including asymmetric lower/upper tail multipliers for nine-marker and
creatinine-omitted masks (`conformal.py` preserves the exact unclipped draw scale used
when locking `RESOLVAge_Conformal.json`, whereas adaptive preposterior and organ-breadth
draws in `adapt.py` and `laws.py` clip simulated coordinates to `[-6, 6]`). Complete
16-biomarker panels have zero reconstruction uncertainty (`width = 0`), which reflects
absence of missing-assay uncertainty rather than absence of biological or analytical
variation. `resolv_sd_years` reports interval width divided by `3.92` as a scale summary.

Absolute mortality risk at horizon `h` evaluates `1 - exp(-H(h))` under the Gompertz
cumulative hazard `H(h) = exp(b + delta_0 + eta) * (exp(Gamma * h) - 1) / Gamma`. By
default (`baseline_log_hazard_offset = 0.0`), risks reflect 1988–1994 NHANES III
background mortality. When transporting absolute risk predictions to populations or
eras with different background mortality, `fit_baseline_hazard_offset` estimates the
1-degree-of-freedom local log-hazard offset `delta_0` (`calibration-in-the-large`)
without altering any biomarker weight, physiological age or relative hazard ranking.

## Policy-bound sequential reflex testing (`RESOLVAge-Adapt`)

`RESOLVAge-Adapt` uses 256 variance-floored, `[-6, 6]`-clipped conditional Student-t
draws (`nu = 5`) to estimate the probability (`p_flip`) that measuring all remaining
assays would alter a prespecified complete-panel classification, and ranks candidate
assays or clinical order bundles by expected disagreement reduction per unit cost.

Along the fixed candidate grid `0 = lambda_0 < lambda_1 < ... < lambda_M = 0.50`,
fixed-sequence Learn-then-Test calibration (Bates et al., 2021; Angelopoulos et al.,
2025) tests `H_{0,m}: R(lambda_m) >= alpha` (`alpha = 0.05`) at level `delta = 0.05`
using `p_m = max(p_{m,binom}, p_{m,cluster})`, combining the exact binomial test with
the one-sided `(G - 1)`-df Student-t test on cluster-level excess disagreement sums
across `G = 25` held-out NHANES III clusters. Fixed-sequence testing controls
familywise error without requiring individual trajectories to be monotone; if the
initial candidate fails (`p_0 > delta`), `learn_then_test` returns `certified=False`
and `lam=None` with fallback to complete 16-biomarker measurement. Evaluation helpers
distinguish the zero-threshold stopping rule (`lambda=0, zero estimated flip`, where
finite draws can yield zero estimated flip probability prior to 16 items) from forced
16-biomarker measurement (`full_16_marker_panel`). Because the 25-cluster Student-t
component is a finite-cluster approximation that can exhibit mild right-skew inflation
immediately adjacent to the 5% boundary under high intracluster correlation, local
concordance auditing is recommended before operational deployment.

In `recommend_for_patient` and the offline HTML calculator, certified stopping flags
(`is_certified_policy=True`) are bound strictly to the 32 NHANES III-calibrated policy
combinations in `CALIBRATED_POLICIES` (matching starting panel, ordering unit, decision
target, selector, default unit costs, sampling settings, zero baseline offset and
locked model digest, including verification that intermediate panels follow the
policy's acquisition path). Records without usable biomarkers return
`status="insufficient_data"`, and non-standard panels or custom targets/thresholds
return `is_certified_policy=False` (`certified_stop=False`) as exploratory guidance.

## Supported-axis survival and competing-risks inference (`resolvage.laws`)

Multivariable outcome functions fold unsupported axes into `resolv_delta_unresolved`,
extract full cluster-sandwich covariance matrices for per-axis standard errors,
equality-of-slopes Wald tests and REML/Hartung–Knapp pooling, and fit a strictly
nested six-model cause-stratified Efron partial-likelihood Lunn–McNeil hierarchy
(`M_0 -> M_W_mag -> M_W_full` and `M_W_mag -> M_H_mag -> M_H_mag_W_comp -> M_H_full`;
Lunn & McNeil, 1995) with warm-started optimization and explicit convergence diagnostics.

## Numerical assets

`RESOLVAge_Model.json` and `RESOLVAge_Conformal.json` store the locked NHANES III
parameters and conformal multipliers, verified against their SHA-256 digests on every
load. Examples and test fixtures contain synthetically generated records only.

## References

1. Gompertz B (1825). On the nature of the function expressive of the law of human
   mortality. *Philosophical Transactions of the Royal Society of London* 115:513-583.
   https://doi.org/10.1098/rstl.1825.0026

2. Lunn M, McNeil D (1995). Applying Cox regression to competing risks. *Biometrics*
   51:524-532. https://doi.org/10.2307/2532940

3. Ding P (2016). On the conditional distribution of the multivariate t distribution.
   *The American Statistician* 70:293-295. https://doi.org/10.1080/00031305.2016.1164756

4. Lei J, G'Sell M, Rinaldo A, Tibshirani RJ, Wasserman L (2018). Distribution-free
   predictive inference for regression. *Journal of the American Statistical Association*
   113:1094-1111. https://doi.org/10.1080/01621459.2017.1307116

5. Bates S, Angelopoulos A, Lei L, Malik J, Jordan M (2021). Distribution-free,
   risk-controlling prediction sets. *Journal of the ACM* 68:1-34.
   https://doi.org/10.1145/3478535

6. Angelopoulos AN, Bates S, Candès EJ, Jordan MI, Lei L (2025). Learn then test:
   Calibrating predictive algorithms to achieve risk control. *Annals of Applied
   Statistics* 19:1641-1662. https://doi.org/10.1214/24-AOAS1998

7. National Center for Health Statistics. NHANES III data and documentation.
   https://wwwn.cdc.gov/nchs/nhanes/nhanes3/default.aspx


# Function reference

## RESOLVAgeEngine

### Description

Load the SHA-256-locked physiological age model and conformal calibrator for
partial-panel scoring, complete-panel interval reconstruction, organ attribution,
baseline-hazard recalibration, sequential assay selection and longitudinal analysis.

### Usage

```python
from resolvage import RESOLVAgeEngine
engine = RESOLVAgeEngine.load_default()
engine = RESOLVAgeEngine.load(model_path=None, calibration_path=None)
```

### Arguments

`model_path`: Optional path to `RESOLVAge_Model.json`. Defaults to the asset
distributed inside `resolvage/models/`.

`calibration_path`: Optional path to `RESOLVAge_Conformal.json`. Defaults to the
calibration asset beside the model.

### Details

Both JSON files are verified against their locked SHA-256 cryptographic digests on
every load (`engine.model_sha256` and `engine.calibration_sha256`). Loading uses no
network connection and performs no parameter refitting. Fitted parameters are
available on `engine.model`, and `engine.info` evaluates analytical Information
Completeness Index (`ICI`) projections.

### Value

A `RESOLVAgeEngine` instance with the locked NHANES III model and split-conformal
interval calibrator loaded.

### Examples

```python
from resolvage import RESOLVAgeEngine
engine = RESOLVAgeEngine.load_default()
len(engine.feature_names), engine.baseline_log_hazard_offset
```

### See Also

`predict`, `fit_baseline_hazard_offset`, `score_arrays`, `recommend_next_assays`.

## predict

### Description

Score observations in native clinical units while preserving the input `DataFrame`
index.

### Usage

```python
engine.predict(df, age_col="age", sex_female_col="sex_female",
               min_observed_biomarkers=1, horizons_years=(4., 5., 10.),
               uncertainty_mode="student_t_qmc",
               allow_leukocyte_conservation=True,
               baseline_log_hazard_offset=None)
```

### Arguments

`df`: A pandas `DataFrame`, one observation per row, in the clinical units listed
in the input specification.

`age_col`, `sex_female_col`: Demographic column names (`sex_female` is `1` for
female and `0` for male).

`min_observed_biomarkers`: Minimum number of usable assays per row (`>= 1`). Rows
with missing demographics or fewer usable assays return `NaN` score fields.

`horizons_years`: Sequence of positive finite follow-up horizons in years for
absolute Gompertz mortality risk output. Pass `()` to omit risk columns.

`uncertainty_mode`: One of `"student_t_qmc"` (computes split-conformal 95%
complete-panel reconstruction intervals), `"exact_second_moment"` or `"none"`
(skips interval simulation while returning identical closed-form point scores).

`allow_leukocyte_conservation`: Enable optional leukocyte reconstruction from
absolute neutrophil and lymphocyte counts when direct WBC or lymphocyte percentage
is unrecorded.

`baseline_log_hazard_offset`: Optional finite scalar log-hazard shift (`delta_0`)
for absolute risk calculation. Defaults to `engine.baseline_log_hazard_offset`
(`0.0` for frozen NHANES III baseline mortality).

### Value

A `DataFrame` containing the columns below (plus `resolv_risk_<h>y` for each
requested horizon):

| Column | Meaning |
|---|---|
| `resolv_age` | Mortality-equivalent physiological age, years |
| `resolv_delta_age` | Physiological age minus chronological age, years |
| `resolv_lp` | Log-hazard predictor relative to age-45 female reference |
| `resolv_age_ci95_low`, `resolv_age_ci95_high` | Calibrated 95% complete-panel reconstruction bounds, years |
| `resolv_sd_years` | Reconstruction interval width divided by 3.92 |
| `resolv_ici` | Global Information Completeness Index (`0` to `1`) |
| `resolv_observed_count` | Number of usable model assays after harmonization |
| `ici_Imm`, `ici_Heme`, `ici_Metab`, `ici_Renal`, `ici_Soma` | Organ-axis Information Completeness Index |
| `resolv_delta_Imm`, `resolv_delta_Heme`, `resolv_delta_Metab`, `resolv_delta_Renal`, `resolv_delta_Soma` | Additive organ-axis contributions summing to `resolv_delta_age`, years |
| `n_supported_axes` | Number of axes with `ICI >= 0.40` and a directly observed assay |
| `unresolved_axes` | Comma-separated unsupported axes |
| `resolv_ici_tier` | `High`, `Standard` or `Screening-Only` |
| `resolv_reviewable` | `True` for `High` or `Standard` precision eligibility |
| `resolv_dominant_ageotype` | Leading supported axis (`>= 1.5` years), `Balanced` or `Unresolved-Axis` |
| `resolv_organ_dispersion` | Standard deviation across the five axis contributions |
| `resolv_mahalanobis_d2` | Observed-state squared Mahalanobis distance |
| `resolv_risk_5y` | Example Gompertz absolute mortality risk at 5 years |

### Examples

```python
import pandas as pd
patient = pd.DataFrame([{"age": 60, "sex_female": 1,
                         "wbc": 6.1, "mcv": 90, "albumin": 43}])
scores = engine.predict(patient, horizons_years=(5., 10.))
scores[["resolv_age", "resolv_delta_age", "resolv_ici"]]
```

### See Also

`fit_baseline_hazard_offset`, `harmonize_physiological_identities`, `transforms`, `score_arrays`.

## fit_baseline_hazard_offset

### Description

Estimate the 1-degree-of-freedom local baseline log-hazard offset
(`calibration-in-the-large`) in a target survival cohort while keeping all 16
biomarker weights, physiological ages and relative hazard rankings strictly locked.

### Usage

```python
engine.fit_baseline_hazard_offset(
    df, duration_col="t", event_col="e",
    age_col="age", sex_female_col="sex_female",
    weights_col=None, allow_leukocyte_conservation=True,
    inplace=False)
```

### Arguments

`df`: Cohort `DataFrame` containing native-unit biomarkers, demographics, positive
follow-up duration and binary event status (`0` or `1`).

`duration_col`, `event_col`: Follow-up time (years) and event-indicator columns.

`age_col`, `sex_female_col`: Demographic columns.

`weights_col`: Optional positive sampling or inverse-probability weights.

`allow_leukocyte_conservation`: Passed to `predict`.

`inplace`: When `True`, updates `engine.baseline_log_hazard_offset` in place.

### Value

A dictionary containing `baseline_log_hazard_offset` (`delta_0` estimate), `se`,
`n`, `observed_events`, `expected_events_frozen` and `eo_ratio_frozen`.

## transforms and score_arrays

### Description

Transform native-unit assay tables once and score numerical arrays directly for
batch masking, calibration replay or simulation studies.

### Usage

```python
from resolvage.engine import FEATURES, transforms
y = transforms(frame, allow_proxy=True, crp_alignment=True)
engine.score_arrays(y, age, sex, horizons=(),
                    raw_interval=False, interval=False,
                    baseline_log_hazard_offset=None)
```

### Arguments

`frame`: `DataFrame` in native clinical units.

`allow_proxy`: Enable optional leukocyte conservation rule.

`crp_alignment`: Apply historical 3.0 mg/L CRP detection-limit alignment (`3/sqrt(2)`
mg/L below 3.0 mg/L). Keep `True` for standard locked scoring.

`y`: Float array of shape `(n, 16)` in `FEATURES` order containing transformed
values and `NaN` for absent assays.

`age`, `sex`: Length-`n` numerical arrays (`sex` is the female indicator). Callers
must ensure finite demographic values.

`horizons`: Positive finite risk horizons in years.

`raw_interval`: Include uncalibrated conditional Student-t half-widths as
`raw_halfwidth`.

`interval`: Compute split-conformal 95% complete-panel reconstruction bounds.

`baseline_log_hazard_offset`: Optional finite scalar baseline log-hazard shift.

### Value

`transforms` returns an `(n, 16)` float array. `score_arrays` returns a dictionary
of NumPy arrays matching the columns of `predict`.

## harmonize_physiological_identities

### Description

Fill missing `mcv`, `bmi` and `whtr` via exact physical identities, with optional
approximate reconstruction of `wbc` and `lymph_pct` from absolute differential counts.

### Usage

```python
from resolvage import harmonize_physiological_identities
harmonize_physiological_identities(df, allow_leukocyte_conservation=True)
```

### Value

A copy of `df` with eligible missing target columns populated; directly recorded
values are never overwritten.

## recommend_next_assays and recommend_next_bundles

### Description

Rank candidate next assays or clinical bundles. With `patient_row`, rankings use
patient-specific preposterior decision-disagreement reduction (`RESOLVAge-Adapt`);
without `patient_row`, rankings use pattern-level Schur `ICI` gain.

### Usage

```python
engine.recommend_next_assays(observed_biomarkers=(), top_k=5,
                             patient_row=None, **kwargs)
engine.recommend_next_bundles(observed_biomarkers=(), bundles=None,
                              patient_row=None, **kwargs)
```

### Arguments

`observed_biomarkers`: Sequence of observed assay names for pattern-level ranking
(ignored when `patient_row` is supplied).

`top_k`: Maximum number of single-assay rows returned.

`patient_row`: One-row `DataFrame`, `Series` or `dict` in native clinical units
including `age` and `sex_female`.

`bundles`: Mapping from bundle name to assay-name sequence (`CLINICAL_UNITS` by
default when `patient_row` is supplied; `CLINICAL_BUNDLES` otherwise).

`kwargs`: Forwarded to `recommend_for_patient` (`target`, `lam_certified`, `costs`,
`n_draws`, `seed`, `student_t`, `selector`, `start_panel`).

### Value

A ranked `DataFrame`. When `patient_row` is supplied, `DataFrame.attrs` stores
`status`, `policy_id`, `is_certified_policy`, `p_flip`, `lam_certified`,
`lam_threshold`, `certified_stop` and `advisory_stop`.

## DecisionTarget and recommend_for_patient

### Description

Specify a validated classification target and compute policy-bound stopping status
and candidate measurement rankings for a single patient record.

### Usage

```python
from resolvage.adapt import CALIBRATED_POLICIES, DecisionTarget, recommend_for_patient
target = DecisionTarget(kind="delta_age", thresholds=(5.0,), horizon=10.0)
recommend_for_patient(engine, patient_row, target=target, lam_certified=None,
                      units=None, costs=None, n_draws=256, seed=51231,
                      student_t=True, selector="decision", start_panel=None)
```

### Arguments

`kind`: `"delta_age"` or `"risk"` (validated at initialization).

`thresholds`: Non-empty strictly increasing tuple of finite boundaries (`(5.0,)`
for binary elevated age acceleration; `(-5.0, 5.0)` for three-class stratification;
strictly within `(0, 1)` when `kind="risk"`).

`horizon`: Positive finite follow-up horizon in years when `kind="risk"`.

`engine`, `patient_row`: Loaded `RESOLVAgeEngine` and one native-unit record.

`lam_certified`: Optional threshold in `[0, 1]`. Leave `None` (default) to resolve
the exact threshold automatically from `CALIBRATED_POLICIES` when the panel and
configuration match one of the 32 NHANES III-calibrated policies.

`units`, `costs`, `n_draws`, `seed`, `student_t`, `selector`: Acquisition-unit map,
unit costs, power-of-two Sobol draw count, seed, Student-t toggle and acquisition
rule (`"decision"`, `"mse"`, `"schur"` or `"random"`).

`start_panel`: Optional `"triage"` or `"cbc6"` to disambiguate the intended
starting policy when additional reflex measurements have already been collected.

### Value

A dictionary containing:

- `status`: `"insufficient_data"` (no usable biomarker), `"certified_stop"`,
  `"certified_reflex"`, `"advisory_ranking_only"`, `"uncalibrated_custom_stop"` or
  `"uncalibrated_custom_reflex"`.
- `policy_id`, `is_certified_policy`: Matched NHANES III policy identifier (e.g.
  `"triage_single_binary_decision"` or `"cbc6_single_binary_decision"`) and boolean
  certification indicator.
- `lam_certified`, `certified_stop`: Populated only when `is_certified_policy=True`;
  otherwise `None` and `False` so uncalibrated configurations never claim
  certification.
- `lam_threshold`, `advisory_stop`: Active threshold and stop indicator for custom
  thresholds.
- `resolv_age`, `resolv_delta_age`, `resolv_ici`, `resolv_reviewable`,
  `observed_assays`, `decision_value`, `decision_class`, `p_flip` and
  `recommendations` (`DataFrame`).

## AdaptiveTester, learn_then_test and evaluation helpers

### Description

Replay sequential assay-acquisition trajectories on complete panels, calibrate
stopping thresholds via cluster-aware fixed-sequence Learn-then-Test, and compare
operating characteristics.

### Usage

```python
from resolvage.adapt import (
    AdaptiveTester, START_TRIAGE, learn_then_test, stop_at,
    evaluate, evaluate_full_panel, evaluate_subgroups,
    frontier, run_certified_comparison,
)
tester = AdaptiveTester(engine, units=units, costs={}, target=target,
                        n_draws=256, seed=51231, chunk=256,
                        selector="decision", student_t=True)
traj = tester.trajectories(y_full, age, sex, start=START_TRIAGE, max_steps=32)
ltt = learn_then_test(traj, alpha=0.05, delta=0.05, clusters=None, lambdas=None)
stop_at(traj, lam, strict=True)
evaluate(traj, lam, label)
evaluate_full_panel(traj, label="full_16_marker_panel")
evaluate_subgroups(traj, lam, meta_df, group_cols)
frontier(traj, lambdas=None)
run_certified_comparison(engine, y_cal, age_cal, sex_cal,
                         y_test, age_test, sex_test, target, ...)
```

### Details

`learn_then_test` tests candidate thresholds sequentially from smallest to largest,
halting at the first `p_value > delta`. It returns `lam` (`float` or `None`),
`certified` (`bool`), `fallback_policy` (`None` or `"full_16_marker_panel"`),
`path` (`DataFrame`), `alpha` and `delta`. When the initial candidate fails,
`certified` is `False` and `lam` is `None`.

`run_certified_comparison` reports certified stopping policies (falling back to
`evaluate_full_panel` if `certified=False`), distinguishes `lambda=0, zero estimated
flip` from forced complete 16-biomarker measurement (`full_16_marker_panel (forced
complete panel)`), and returns `(summary_df, paths_df, test_trajectories)`.

## Longitudinal methods

### Usage

```python
engine.compute_longitudinal_pace(df_wave0, df_wave1, id_col="sid",
                                 time_col="calendar", assay_cvs=None)
engine.estimate_technical_error_variance(df_reference, panel_biomarkers,
                                         assay_cvs=None, n_mc_repeats=16,
                                         seed=202611)
engine.compute_multiwave_lme_pace(df_long, id_col="sid",
                                  time_col="calendar", min_waves=2)
```

### Value

`compute_longitudinal_pace` scores each participant on their shared observed panel
across visits (`dt_years > 0.25`) and returns `dt_years`, `shared_biomarker_count`,
`shared_ici`, `shared_reviewable`, `delta_age_wave0`, `delta_age_wave1`,
`pace_raw_yr_per_yr`, `pace_eb_yr_per_yr`, `pace_blomqvist_yr_per_yr`,
`sigma2_tech_yr2`, `r_technical` and `eb_shrinkage_lambda`, with sample diagnostics
in `result.attrs["diagnostics"]`. `compute_multiwave_lme_pace` fits a profiled
random-intercept/random-slope REML model and attaches convergence metadata in
`result.attrs["fit"]`.

## extract_native_homeostatic_curves

### Usage

```python
engine.extract_native_homeostatic_curves(
    markers=("bmi", "glucose", "hemoglobin", "albumin", "creatinine", "sbp"),
    reference_age=55.0, n_grid=200)
```

### Value

A `DataFrame` with `biomarker`, `axis`, `description`, `sex`, `reference_age`,
`native_value`, `z_standardized`, `normative_z_at_reference_age`,
`log_hazard_above_nadir` and `equivalent_age_years_above_nadir`.

## Supported-axis survival, competing-risks and breadth functions (`resolvage.laws`)

### Usage

```python
from resolvage import laws
prepared, axes, residual = laws.prepare_supported_axes(
    df, axis_gate=0.40, min_cohort_availability=0.50)
res_l1 = laws.test_common_currency(
    df, cohort="Study", covars=("age", "sex_female"),
    t="t", e="e", w=None, cluster_col=None,
    axis_gate=0.40, min_cohort_availability=0.50, robust=True)
res_ic = laws.test_common_currency_interval(
    df_interval, cohort="Study", covars=("age", "sex_female"),
    lower="lower", upper="upper", death="death", cluster_col="cluster",
    axis_gate=0.40, min_cohort_availability=0.50)
pooled = laws.pool_common_currency(
    per_axis, exclude_nhanes=True, require_converged=True)
res_l2 = laws.double_dissociation_time_to_event(
    df, cohort="Study", cause_col="cause", cause_map=None,
    covars=("age", "sex_female"), t="t", e="e", cluster_col=None,
    min_cause_events=40, axes=None, n_folds=5, n_boot=0, seed=51231)
res_mnl = laws.double_dissociation_decedent_mnlogit(
    df, cohort="Study", cause_col="cause", cause_map=None,
    covars=("age", "sex_female"), t="t", e="e", min_cause_events=40, axes=None)
draws = laws.axis_posterior_draws(
    engine, y, age, sex, n_draws=128, seed=51231, student_t=True)
breadth = laws.posterior_breadth(draws, threshold=1.5)
laws.test_breadth(
    df, cohort="Study", breadth_col="E_n_eff", covars=("age", "sex_female"),
    t="t", e="e", w=None, cluster_col=None, binary_outcomes=())
laws.matched_breadth_contrast(
    df, breadth_col="E_n_eff", bins=10, t="t", e="e", cluster_col=None)
```

### Details and Value

- `test_common_currency` and `test_common_currency_interval` return `per_axis`
  (including `se`, `ci95_low`, `ci95_high`, `covariance_type` and `converged`),
  `vcov_axes` (the full `(k x k)` robust/cluster-sandwich covariance matrix across
  supported axes) and `summary` (including `(k-1)`-df `wald_equal_rates` computed
  from the full sandwich covariance and likelihood-ratio timing shares).
- `pool_common_currency` pools axis log-HRs via REML + modified Hartung–Knapp
  intervals, warns if non-converged rows are supplied, excludes them when
  `require_converged=True`, and stores diagnostics in `result.attrs["diagnostics"]`.
- `double_dissociation_time_to_event` fits the strictly nested six-model
  cause-stratified Lunn–McNeil Efron partial-likelihood hierarchy (`M_0`, `M_W_mag`,
  `M_W_full`, `M_H_mag`, `M_H_mag_W_comp`, `M_H_full`) with nested warm-starts,
  5-fold grouped out-of-fold partial log-likelihood gains (`oof_delta_ll`), optional
  cluster-bootstrap 95% CIs, `converged`, `n_boot_requested`, `n_boot_valid` and
  full optimizer diagnostics in `result.attrs["diagnostics"]`.
