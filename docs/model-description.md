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
