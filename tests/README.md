# Automated verification suite

`examples/synthetic_panels.csv` contains 96 synthetically generated records drawn
from independent log-normal and demographic distributions (`seed = 51231`). They
are software test inputs and contain no study participant records.

`data/scoring_reference.npz` stores transformed partial panels, demographics and
locked reference outputs across complete, single-assay and creatinine-withheld
masks for numerical regression testing.

`test_resolvage.py` verifies:

1. Point scores, 95% complete-panel reconstruction bounds (`atol = 1e-13`) and
   Gompertz mortality risks (`atol = 1e-12`) against `scoring_reference.npz`, plus
   1-df local baseline-hazard recalibration (`fit_baseline_hazard_offset`).
2. Monotonicity across all 524,288 directed single-assay `ICI` transitions.
3. Exact parity between `AdaptiveTester.plan_group` and `RESOLVAgeEngine.score_arrays`,
   policy-bound automatic threshold lookup across `START_TRIAGE` (`0.21`) and
   `START_CBC6` (`0.12`), empty-panel rejection (`status="insufficient_data"`,
   `certified_stop=False`), off-policy custom/partial-bundle rejection, first-step
   `learn_then_test` failure handling (`certified=False, lam=None`) and separation
   of `lambda=0 (zero estimated flip)` from forced 16-biomarker measurement.
4. Correlated unbalanced 25-cluster Learn-then-Test familywise error rate across
   distinct multi-step unsafe thresholds with non-monotone individual flips.
5. Full cluster-sandwich covariance parity (diagonal and off-diagonal) in
   `laws.test_common_currency`, convergence filtering in `laws.pool_common_currency`,
   and strictly nested Lunn–McNeil competing-risks calibration under both strong
   covariate-confounded null interaction and true organ-specific cause heterogeneity.
6. Two-visit longitudinal pace edge cases (`0`, `1` and sparse non-overlapping panels).
7. Cryptographic SHA-256 asset verification, standalone HTML calculator parity
   against Python (`< 1e-13` years via Node.js when available) and execution of all
   Python chunks in `vignettes/RESOLVAge.qmd`.
