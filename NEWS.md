# RESOLVAge 1.0.0

Initial release of the `resolvage` Python package and standalone offline calculator:

- Locked NHANES III physiological state and bilateral Gompertz mortality-equivalent age scoring across up to 16 routine hematologic, biochemical and anthropometric measurements (`RESOLVAge_Model.json`).
- Analytical Information Completeness Index (ICI) globally and across five physiological axes (`Imm`, `Heme`, `Metab`, `Renal`, `Soma`), with multi-axis precision eligibility gating.
- Finite-sample split-conformal 95% complete-panel reconstruction intervals (`RESOLVAge_Conformal.json`) and optional 1-parameter local baseline-hazard recalibration (`fit_baseline_hazard_offset`).
- Policy-bound cluster-calibrated sequential reflex testing (`RESOLVAge-Adapt`) across 32 locked NHANES III policies, plus intersection-locked two-visit and multiwave longitudinal pace estimators.
- Supported-axis survival currency tests with full cluster-sandwich covariance, strictly nested six-model Lunn–McNeil competing-risks decomposition, and posterior organ-breadth analyses (`resolvage.laws`).
- Standalone zero-dependency HTML calculator, worked vignette and complete user/reference manual.
