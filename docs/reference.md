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
