"""Comprehensive numerical, statistical, policy-safety and calculator parity tests."""
from pathlib import Path
import json
import re
import shutil
import subprocess
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import beta

from resolvage import RESOLVAgeEngine
from resolvage.conformal import NAMED_MASKS
from resolvage.engine import AXES, BITS, FEATURES, FULL, transforms
from resolvage import adapt, laws

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
REPO_ROOT = HERE.parent


@pytest.fixture(scope="session")
def engine():
    return RESOLVAgeEngine.load_default()


@pytest.fixture(scope="session")
def complete():
    return pd.read_csv(REPO_ROOT / "examples/synthetic_panels.csv")


def test_point_interval_and_risk_regression(engine):
    fixture = np.load(DATA / "scoring_reference.npz")
    actual = engine.score_arrays(fixture["y"], fixture["age"], fixture["sex"], horizons=(5, 10), interval=True)
    strict_age_keys = {"resolv_age", "resolv_delta_age", "resolv_age_ci95_low", "resolv_age_ci95_high"}
    for key in fixture.files:
        if key in {"y", "age", "sex"}:
            continue
        expected = fixture[key]
        assert np.array_equal(np.isnan(actual[key]), np.isnan(expected))
        if expected.dtype == bool:
            np.testing.assert_array_equal(actual[key], expected)
        else:
            atol = 1e-13 if key in strict_age_keys else 1e-12
            np.testing.assert_allclose(actual[key], expected, rtol=1e-12, atol=atol, equal_nan=True)


def test_predict_input_validation_and_baseline_offset_recalibration(engine, complete):
    with pytest.raises(ValueError, match="uncertainty_mode"):
        engine.predict(complete.iloc[:3], uncertainty_mode="student_t")
    with pytest.raises(ValueError, match="horizons_years"):
        engine.predict(complete.iloc[:3], horizons_years=(-5.0,))
    with pytest.raises(ValueError, match="min_observed_biomarkers"):
        engine.predict(complete.iloc[:3], min_observed_biomarkers=0)

    rng = np.random.default_rng(51231)
    df_surv = complete.copy()
    base_pred = engine.predict(df_surv, horizons_years=(5.0,), uncertainty_mode="exact_second_moment")
    # Simulate lower external background mortality (true offset = -0.70)
    true_offset = -0.70
    rate = np.exp(engine.model.log_h45 + true_offset + base_pred["resolv_lp"].to_numpy(float))
    df_surv["t"] = np.clip(rng.exponential(1.0 / np.maximum(rate, 1e-4)), 0.2, 10.0)
    df_surv["e"] = rng.binomial(1, 0.35, size=len(df_surv))

    cal = engine.fit_baseline_hazard_offset(df_surv, duration_col="t", event_col="e", inplace=False)
    assert np.isfinite(cal["baseline_log_hazard_offset"]) and cal["se"] > 0
    assert engine.baseline_log_hazard_offset == 0.0  # Instance remained untouched when inplace=False

    recal_pred = engine.predict(
        df_surv,
        horizons_years=(5.0,),
        uncertainty_mode="exact_second_moment",
        baseline_log_hazard_offset=cal["baseline_log_hazard_offset"],
    )
    # Age acceleration is invariant to baseline_log_hazard_offset while absolute risk shifts
    np.testing.assert_allclose(recal_pred["resolv_delta_age"], base_pred["resolv_delta_age"], atol=1e-14)
    assert not np.allclose(recal_pred["resolv_risk_5y"], base_pred["resolv_risk_5y"])


def test_all_524288_directed_single_marker_ici_edges(engine):
    codes = np.arange(FULL + 1, dtype=np.int64)
    values = np.zeros((FULL + 1, 1 + len(AXES)))
    supported = np.zeros((FULL + 1, len(AXES)), dtype=bool)
    for k in range(1, len(FEATURES) + 1):
        ix = np.flatnonzero(np.array([int(x).bit_count() == k for x in codes]))
        obs = np.flatnonzero(((codes[ix, None] & BITS) > 0).ravel()).reshape(-1, k) % len(FEATURES)
        values[ix] = engine.info.values(obs)
        supported[ix] = engine.info.support(values[ix], obs)
    decreases = gate_decreases = edges = 0
    for bit in BITS:
        before = codes[(codes & bit) == 0]
        after = before | bit
        increment = values[after] - values[before]
        decreases += int(np.any(increment < -1e-12, axis=1).sum())
        gate_decreases += int(np.any(supported[before] & ~supported[after], axis=1).sum())
        edges += len(before)
    assert edges == 524288
    assert decreases == 0 and gate_decreases == 0


@pytest.mark.parametrize(
    "marks",
    [adapt.START_TRIAGE, adapt.START_CBC6, FEATURES, tuple(m for m in FEATURES if m != "creatinine")],
)
def test_adaptive_tester_exact_scoring_parity(engine, complete, marks):
    frame = complete.iloc[:50]
    y = transforms(frame)
    code = adapt._code(marks)
    y = np.where((code & BITS).astype(bool), y, np.nan)
    age, sex = frame.age.to_numpy(float), frame.sex_female.to_numpy(float)
    z, drift = engine.normal(y, age, sex)
    tester = adapt.AdaptiveTester(engine, n_draws=256, student_t=True)
    remaining = [k for k, c in tester.unit_codes.items() if c & ~code & FULL]
    plan = tester.plan_group(z, drift, age, sex, code, remaining)
    actual = engine.score_arrays(y, age, sex)
    assert np.max(np.abs(plan["value"] - actual["resolv_delta_age"])) < 1e-12


def test_adaptive_policy_binding_and_safety_guards(engine, complete):
    # 1. Empty biomarker panel must never return certified_stop=True
    empty_res = adapt.recommend_for_patient(engine, {"age": 60, "sex_female": 1})
    assert empty_res["status"] == "insufficient_data"
    assert empty_res["is_certified_policy"] is False
    assert empty_res["certified_stop"] is False
    assert empty_res["lam_certified"] is None
    assert np.isnan(empty_res["resolv_age"]) and np.isnan(empty_res["p_flip"])

    # 2. Invalid DecisionTarget validation
    with pytest.raises(ValueError, match="kind"):
        adapt.DecisionTarget(kind="age", thresholds=(5.0,))
    with pytest.raises(ValueError, match="strictly increasing"):
        adapt.DecisionTarget(kind="delta_age", thresholds=(5.0, -5.0))

    # 3. CBC-6 start automatically binds 0.12 (not 0.21!) and rejects false STOP when 0.12 < p_flip <= 0.21
    cbc_cols = ["age", "sex_female", *adapt.START_CBC6]
    found_between = False
    for idx in range(len(complete)):
        row_cbc = complete.loc[idx, cbc_cols]
        r_cbc = adapt.recommend_for_patient(engine, row_cbc)
        assert r_cbc["is_certified_policy"] is True
        assert r_cbc["policy_id"] == "cbc6_single_binary_decision"
        assert r_cbc["lam_certified"] == pytest.approx(0.12)
        if 0.121 < r_cbc["p_flip"] <= 0.21:
            found_between = True
            assert r_cbc["certified_stop"] is False
            assert r_cbc["status"] == "certified_reflex"
            break
    assert found_between, "Expected at least one synthetic CBC-6 record with 0.12 < p_flip <= 0.21."

    # 4. Triage start binds 0.21 for binary and 0.06 for three-class
    triage_row = complete.loc[0, ["age", "sex_female", *adapt.START_TRIAGE]]
    r_tri_bin = adapt.recommend_for_patient(engine, triage_row)
    assert r_tri_bin["is_certified_policy"] is True and r_tri_bin["lam_certified"] == pytest.approx(0.21)
    r_tri_3c = adapt.recommend_for_patient(engine, triage_row, target=adapt.DecisionTarget("delta_age", (-5.0, 5.0)))
    assert r_tri_3c["is_certified_policy"] is True and r_tri_3c["lam_certified"] == pytest.approx(0.06)

    # 5. Sparse single-biomarker or partial clinical bundle must be uncalibrated (advisory only)
    sparse_res = adapt.recommend_for_patient(engine, {"age": 60, "sex_female": 1, "bmi": 25.0})
    assert sparse_res["is_certified_policy"] is False
    assert sparse_res["certified_stop"] is False
    assert sparse_res["lam_certified"] is None
    assert sparse_res["status"] == "advisory_ranking_only"

    partial_bundle = dict(triage_row)
    partial_bundle["albumin"] = 43.0  # Only 1 of 4 assays in 'Basic chemistry'
    r_partial_bundle = adapt.recommend_for_patient(engine, partial_bundle, units=adapt.CLINICAL_UNITS)
    assert r_partial_bundle["is_certified_policy"] is False
    assert r_partial_bundle["certified_stop"] is False


def test_patient_row_personalizes_assays_and_bundles(engine, complete):
    columns = ["age", "sex_female", *adapt.START_TRIAGE]
    scores = engine.predict(complete[columns], horizons_years=(), uncertainty_mode="exact_second_moment")
    low = complete.iloc[int(np.argmin(np.abs(scores.resolv_delta_age + 5)))][columns]
    near = complete.iloc[int(np.argmin(np.abs(scores.resolv_delta_age - 4.8)))][columns]
    a = engine.recommend_next_assays(patient_row=low, top_k=16)
    b = engine.recommend_next_assays(patient_row=near, top_k=16)
    assert abs(a.attrs["p_flip"] - b.attrs["p_flip"]) > 0.1
    assert list(a.candidate_biomarker) != list(b.candidate_biomarker)
    ar = adapt.recommend_for_patient(engine, low)
    br = adapt.recommend_for_patient(engine, near)
    assert list(a.candidate_biomarker) == list(ar["recommendations"].unit)
    assert list(b.candidate_biomarker) == list(br["recommendations"].unit)
    bundles = engine.recommend_next_bundles(patient_row=near)
    direct = adapt.recommend_for_patient(engine, near, units=adapt.CLINICAL_UNITS)
    assert list(bundles.clinical_bundle) == list(direct["recommendations"].unit)


def test_ltt_first_threshold_failure_and_lambda0_separation(engine, complete):
    # Construct a trajectory where even the first candidate threshold fails (100% error at step 0)
    pid = np.arange(100)
    bad_step0 = pd.DataFrame(dict(pid=pid, step=0, code=adapt.TRIAGE_CODE, pflip=0.0, cls=1, truth_cls=0, truth_value=-2.0, value=6.0, cost=0.0, n_assays=9))
    full_step1 = pd.DataFrame(dict(pid=pid, step=1, code=FULL, pflip=0.0, cls=0, truth_cls=0, truth_value=-2.0, value=-2.0, cost=7.0, n_assays=16))
    traj_fail = pd.concat([bad_step0, full_step1], ignore_index=True).sort_values(["pid", "step"])
    ltt_fail = adapt.learn_then_test(traj_fail, alpha=0.05, delta=0.05, lambdas=[0.0, 0.05, 0.10])
    assert ltt_fail["certified"] is False
    assert ltt_fail["lam"] is None
    assert ltt_fail["fallback_policy"] == "full_16_marker_panel"

    # Verify run_certified_comparison separates 'lambda=0, zero estimated flip' from forced 16-marker panel
    y_cal = transforms(complete.iloc[:40])
    a_cal = complete.iloc[:40]["age"].to_numpy(float)
    s_cal = complete.iloc[:40]["sex_female"].to_numpy(float)
    y_te = transforms(complete.iloc[40:70])
    a_te = complete.iloc[40:70]["age"].to_numpy(float)
    s_te = complete.iloc[40:70]["sex_female"].to_numpy(float)
    summary, _, _ = adapt.run_certified_comparison(
        engine,
        y_cal,
        a_cal,
        s_cal,
        y_te,
        a_te,
        s_te,
        target=adapt.DecisionTarget("delta_age", (5.0,)),
        selectors=("decision",),
    )
    policies = list(summary["policy"])
    assert any("zero estimated flip" in p for p in policies)
    assert any("full_16_marker_panel" in p for p in policies)
    assert not any("full information" in p for p in policies)
    full_row = summary.loc[summary["policy"].str.contains("full_16_marker_panel")].iloc[0]
    assert full_row["mean_assays"] == pytest.approx(16.0) and full_row["discordance"] == pytest.approx(0.0)


def test_cluster_aware_ltt_multi_step_unbalanced_fwer():
    # Unbalanced 25-cluster simulation across distinct candidate thresholds with non-monotone flips
    rng = np.random.default_rng(51231)
    cluster_sizes = np.array([210, 195, 180, 175, 170, 165, 160, 155, 150, 145,
                              140, 138, 135, 132, 130, 125, 120, 115, 110, 105,
                              100, 95, 90, 85, 80])
    G = len(cluster_sizes)
    clusters = np.repeat(np.arange(G), cluster_sizes)
    n_tot = len(clusters)
    pid = np.arange(n_tot)
    reps = 400
    false_cert = 0
    for _ in range(reps):
        base_p = 0.062
        rho = 0.02
        conc = 1.0 / rho - 1.0
        cl_risk = rng.beta(base_p * conc, (1.0 - base_p) * conc, size=G)
        u_base = rng.random(n_tot)
        u_flip = rng.random(n_tot)
        # Distinct candidate thresholds at pflip = 0.20, 0.10, 0.05, and 0.00 (complete)
        e_05 = (u_base < cl_risk[clusters]).astype(int)
        e_10 = ((u_base < np.clip(cl_risk[clusters] + 0.008, 0.0, 0.99)) ^ (u_flip < 0.01)).astype(int)
        e_20 = ((u_base < np.clip(cl_risk[clusters] + 0.018, 0.0, 0.99)) ^ (u_flip < 0.02)).astype(int)
        traj = pd.concat(
            [
                pd.DataFrame(dict(pid=pid, step=0, pflip=0.20, cls=e_20, truth_cls=0, cost=0.0, n_assays=9)),
                pd.DataFrame(dict(pid=pid, step=1, pflip=0.10, cls=e_10, truth_cls=0, cost=1.0, n_assays=10)),
                pd.DataFrame(dict(pid=pid, step=2, pflip=0.05, cls=e_05, truth_cls=0, cost=2.0, n_assays=11)),
                pd.DataFrame(dict(pid=pid, step=3, pflip=0.00, cls=0, truth_cls=0, cost=7.0, n_assays=16)),
            ],
            ignore_index=True,
        ).sort_values(["pid", "step"])
        res = adapt.learn_then_test(traj, alpha=0.05, delta=0.05, clusters=clusters, lambdas=[0.0, 0.05, 0.10, 0.20])
        # Verify distinct error counts across nonzero candidate steps
        assert res["path"]["discordant"].nunique() >= 2
        false_cert += int(res["certified"] and (res["lam"] or 0.0) > 0.0)
    upper = float(beta.ppf(0.95, false_cert + 1, reps - false_cert))
    assert false_cert / reps <= 0.05 and upper < 0.06


def test_l1_cluster_sandwich_covariance_and_pool_diagnostics():
    from lifelines import CoxPHFitter

    rng = np.random.default_rng(42)
    n = 600
    clusters = np.repeat(np.arange(30), 20)
    cl_shock = rng.normal(0.0, 0.9, size=30)[clusters]
    age = rng.uniform(45.0, 80.0, size=n)
    sex = rng.binomial(1, 0.5, size=n).astype(float)
    axes_mat = rng.normal(0.0, 1.5, size=(n, 5)) + 0.6 * cl_shock[:, None]
    dage = axes_mat.sum(axis=1)
    lin = 0.06 * (age - 60.0) - 0.25 * sex + 0.12 * dage + cl_shock
    t = rng.exponential(np.exp(-lin))
    e = rng.binomial(1, 0.7, size=n)

    df = pd.DataFrame(
        {
            "t": t,
            "e": e,
            "age": age,
            "sex_female": sex,
            "cluster": clusters,
            "resolv_delta_age": dage,
            "resolv_reviewable": True,
        }
    )
    for j, ax in enumerate(AXES):
        df[f"resolv_delta_{ax}"] = axes_mat[:, j]
        df[f"ici_{ax}"] = 0.85

    res_cl = laws.test_common_currency(df, "Clustered", cluster_col="cluster", robust=True)
    res_naive = laws.test_common_currency(df, "Naive", cluster_col=None, robust=False)
    assert res_cl["summary"]["covariance_type"] == "cluster_sandwich"
    assert not np.allclose(res_cl["per_axis"]["se"], res_naive["per_axis"]["se"])
    assert res_cl["summary"]["wald_equal_rates"] != pytest.approx(res_naive["summary"]["wald_equal_rates"])

    # Direct check against lifelines.CoxPHFitter.standard_errors_
    ax_cols = [f"resolv_delta_{ax}" for ax in AXES]
    cph = CoxPHFitter(penalizer=1e-6).fit(
        df[["t", "e", *ax_cols, "age", "sex_female", "cluster"]],
        duration_col="t",
        event_col="e",
        cluster_col="cluster",
        robust=True,
    )
    np.testing.assert_allclose(
        res_cl["per_axis"]["se"].to_numpy(),
        cph.standard_errors_[ax_cols].to_numpy(),
        rtol=1e-12,
        atol=1e-14,
    )

    # Check non-converged warning and filtering in pool_common_currency
    bad_rows = res_naive["per_axis"].assign(cohort="BadCohort", converged=False)
    combined = pd.concat([res_cl["per_axis"], bad_rows], ignore_index=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pooled = laws.pool_common_currency(combined, exclude_nhanes=False, require_converged=True)
    assert any(issubclass(w.category, RuntimeWarning) for w in caught)
    assert (pooled["cohorts"] == 1).all()
    assert pooled.attrs["diagnostics"]["nonconverged_cohorts"] == ["BadCohort"]


def test_l2_strictly_nested_null_and_alternative_counterexamples():
    # 1. Null-interaction counterexample: identical ΔAge slope (0.18) across causes,
    # zero composition effect, but strongly opposing age/sex slopes across causes!
    rng = np.random.default_rng(12345)
    n = 2400
    age = rng.uniform(40.0, 80.0, size=n)
    sex = rng.binomial(1, 0.5, size=n).astype(float)
    age10 = (age - 55.0) / 10.0
    axes_mat = rng.normal(0.0, 1.5, size=(n, 5)) + 0.25 * age10[:, None]
    dage = axes_mat.sum(axis=1)
    h1 = 0.03 * np.exp(1.2 * age10 - 0.9 * sex + 0.18 * dage)
    h2 = 0.03 * np.exp(-0.4 * age10 + 0.9 * sex + 0.18 * dage)
    t1, t2 = rng.exponential(1.0 / h1), rng.exponential(1.0 / h2)
    tc = rng.uniform(5.0, 15.0, size=n)
    t_obs = np.minimum.reduce([t1, t2, tc])
    ev = (np.minimum(t1, t2) <= tc).astype(int)
    cause = np.where(ev == 0, None, np.where(t1 < t2, "C1", "C2"))

    df_null = pd.DataFrame(
        {
            "t": t_obs,
            "e": ev,
            "cause": cause,
            "age": age,
            "sex_female": sex,
            "resolv_delta_age": dage,
            "resolv_reviewable": True,
            "cluster": np.repeat(np.arange(40), n // 40),
        }
    )
    for j, ax in enumerate(AXES):
        df_null[f"resolv_delta_{ax}"] = axes_mat[:, j]

    out_null = laws.double_dissociation_time_to_event(df_null, "NullCheck", axes=AXES, n_folds=0, n_boot=0)
    assert out_null["converged"].all()
    assert out_null.attrs["diagnostics"]["converged"] is True
    how_mag_null = float(out_null.loc[(out_null.question == "How (cause heterogeneity)") & (out_null.term == "Magnitude (ΔAge)"), "chi2"].iloc[0])
    how_cmp_null = float(out_null.loc[(out_null.question == "How (cause heterogeneity)") & (out_null.term == "Composition | ΔAge"), "chi2"].iloc[0])
    # Must NOT blow up from covariate confounding (previously > 70; under chi2_1 / chi2_4 null both stay modest)
    assert how_mag_null < 10.0 and how_cmp_null < 15.0

    # 2. Alternative: strong organ-specific cause divergence at equal ΔAge slope
    n2 = 1000
    ax2 = rng.normal(0.0, 1.5, size=(n2, 5))
    d2 = ax2.sum(axis=1)
    a2 = rng.uniform(40.0, 80.0, size=n2)
    s2 = rng.binomial(1, 0.5, size=n2).astype(float)
    g1 = np.exp(-4.1 + 0.05 * (a2 - 55.0) + 0.12 * d2 + 0.40 * (ax2[:, 0] - ax2.mean(axis=1)))
    g2 = np.exp(-4.1 + 0.05 * (a2 - 55.0) + 0.12 * d2 + 0.40 * (ax2[:, 2] - ax2.mean(axis=1)))
    g3 = np.exp(-4.2 + 0.05 * (a2 - 55.0) + 0.12 * d2)
    u1, u2, u3 = rng.exponential(1.0 / g1), rng.exponential(1.0 / g2), rng.exponential(1.0 / g3)
    uc = rng.uniform(4.0, 12.0, size=n2)
    t_alt = np.minimum.reduce([u1, u2, u3, uc])
    e_alt = (t_alt < uc).astype(int)
    c_alt = np.where(e_alt == 0, np.nan, np.argmin(np.vstack([u1, u2, u3]), axis=0) + 1)
    df_alt = pd.DataFrame(
        {
            "t": t_alt,
            "e": e_alt,
            "cause": c_alt,
            "age": a2,
            "sex_female": s2,
            "resolv_delta_age": d2,
            "resolv_reviewable": True,
            "cluster": np.repeat(np.arange(25), n2 // 25),
        }
    )
    for j, ax in enumerate(AXES):
        df_alt[f"resolv_delta_{ax}"] = ax2[:, j]
    out_alt = laws.double_dissociation_time_to_event(
        df_alt,
        "AltCheck",
        cause_map={1: "C1", 2: "C2", 3: "C3"},
        cluster_col="cluster",
        axes=AXES,
        min_cause_events=20,
        n_folds=5,
        n_boot=6,
        seed=51231,
    )
    assert list(out_alt["df"]) == [1, 4, 2, 8]
    assert (out_alt["n_boot_valid"] == 6).all()
    how_comp_alt = out_alt.loc[(out_alt.question == "How (cause heterogeneity)") & (out_alt.term == "Composition | ΔAge")].iloc[0]
    assert how_comp_alt["share_excess"] > 0.5 and how_comp_alt["oof_delta_ll"] > 0


def test_longitudinal_edge_cases(engine, complete):
    # 1. Single paired participant (n_valid = 1): raw pace computed, cohort EB shrinkage safely NaN
    w0_1 = complete.iloc[:1].assign(sid=[101], calendar=[2020.0])
    w1_1 = w0_1.copy().assign(age=w0_1["age"] + 4.0, calendar=[2024.0], sbp=w0_1["sbp"] + 6.0)
    p_single = engine.compute_longitudinal_pace(w0_1, w1_1)
    assert len(p_single) == 1
    assert np.isfinite(p_single["pace_raw_yr_per_yr"].iloc[0])
    assert np.isnan(p_single["pace_eb_yr_per_yr"].iloc[0])
    assert p_single.attrs["diagnostics"]["shrinkage_estimated"] is False

    # 2. Disjoint non-overlapping panels across participants (no single marker >= 50% shared)
    w0_s = pd.DataFrame(
        [
            {"sid": 1, "calendar": 2020.0, "age": 55, "sex_female": 1, "wbc": 6.0, "mcv": 90.0},
            {"sid": 2, "calendar": 2020.0, "age": 62, "sex_female": 0, "albumin": 43.0, "glucose": 5.2},
            {"sid": 3, "calendar": 2020.0, "age": 70, "sex_female": 1, "sbp": 130.0, "bmi": 25.0},
        ]
    )
    w1_s = w0_s.copy()
    w1_s["age"] += 3.0
    w1_s["calendar"] += 3.0
    p_sparse = engine.compute_longitudinal_pace(w0_s, w1_s)
    assert np.isfinite(p_sparse["sigma2_tech_yr2"]).all()
    assert np.isfinite(p_sparse["pace_eb_yr_per_yr"]).all()


@pytest.mark.parametrize("name", ["RESOLVAge_Model.json", "RESOLVAge_Conformal.json"])
def test_model_assets_verified_on_load(engine, tmp_path, name):
    import resolvage

    source = Path(resolvage.__file__).parent / "models"
    for p in source.glob("*.json"):
        shutil.copyfile(p, tmp_path / p.name)
    with (tmp_path / name).open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError, match="integrity mismatch"):
        RESOLVAgeEngine.load(tmp_path / "RESOLVAge_Model.json")


def test_offline_calculator_javascript_parity(engine, complete):
    calc_html = REPO_ROOT / "calculator/RESOLVAge.html"
    if not calc_html.is_file():
        pytest.skip("Calculator HTML not present in standalone test tree.")
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js runtime not available on PATH.")

    rng = np.random.default_rng(51231)
    samples = [
        {"row": {"age": 62, "sex_female": 0}, "allow": True},
        {"row": {"age": 62, "sex_female": 0, **{k: float(complete.loc[0, k]) for k in adapt.START_CBC6}}, "allow": True},
        {"row": {"age": 62, "sex_female": 0, **{k: float(complete.loc[0, k]) for k in adapt.START_TRIAGE}}, "allow": True},
    ]
    for i in range(24):
        r = complete.iloc[i]
        marks = list(rng.choice(FEATURES, 1 + (i % len(FEATURES)), replace=False))
        samples.append({"row": {"age": float(r.age), "sex_female": float(r.sex_female), **{m: float(r[m]) for m in marks}}, "allow": True})
    for label in ("Without Renal", "9 markers"):
        marks = [m for m, b in zip(FEATURES, BITS) if NAMED_MASKS[label] & b]
        for sex in (0, 1):
            for age in (48, 68):
                for crp in (1.2, 6.5):
                    base = {m: float(complete.loc[1, m]) for m in FEATURES}
                    base.update(age=float(age), sex_female=float(sex), crp=float(crp))
                    samples.append({"row": {k: base[k] for k in ["age", "sex_female", *marks]}, "allow": False})

    # Include an off-policy partial clinical bundle case to test onPolicy parity
    off_policy_row = {"age": 62.0, "sex_female": 0.0, **{k: float(complete.loc[2, k]) for k in adapt.START_TRIAGE}, "albumin": 42.5}

    js_harness = r"""
const fs = require('fs');
const vm = require('vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const m = html.match(/<script id="resolvage-engine">([\s\S]*?)<\/script>/);
if (!m) throw new Error('Missing resolvage-engine script');
const ctx = { Math, Number, String, Array, Object, Set, Float64Array, JSON, isFinite, isNaN, parseFloat };
ctx.globalThis = ctx;
vm.createContext(ctx);
vm.runInContext(m[1] + '\nglobalThis.RESOLVAGE = RESOLVAGE;', ctx);
const payload = JSON.parse(fs.readFileSync(0, 'utf8'));
const preds = payload.samples.map(s => ctx.RESOLVAGE.score(s.row, s.allow));
const adapts = [1, 2].map(idx => ({
  idx,
  single: ctx.RESOLVAGE.adapt(payload.samples[idx].row, [5], 'single', true),
  clinical: ctx.RESOLVAGE.adapt(payload.samples[idx].row, [-5, 5], 'clinical', true),
}));
const triageStart = ['wbc','lymph_pct','mcv','rdw_cv','hemoglobin','platelets','sbp','bmi','whtr'];
const onPolStart = ctx.RESOLVAGE.onPolicy(payload.samples[2].row, triageStart, [5], 'clinical', true);
const onPolHalfBundle = ctx.RESOLVAGE.onPolicy(payload.off_policy_row, triageStart, [5], 'clinical', true);
process.stdout.write(JSON.stringify({ preds, adapts, onPolStart, onPolHalfBundle }));
"""
    proc = subprocess.run(
        [node, "-e", js_harness, str(calc_html)],
        input=json.dumps({"samples": samples, "off_policy_row": off_policy_row}),
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=30,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["onPolStart"] is True
    assert out["onPolHalfBundle"] is False

    for item, actual in zip(samples, out["preds"], strict=True):
        expected = engine.predict(
            pd.DataFrame([item["row"]]),
            horizons_years=(5.0, 10.0),
            allow_leukocyte_conservation=item["allow"],
        ).iloc[0]
        if pd.isna(expected.resolv_age):
            assert actual is None
            continue
        for k, v in actual["scores"].items():
            if isinstance(v, (str, bool)):
                assert expected[k] == v
            else:
                tol = 1e-13 if k in {"resolv_age", "resolv_delta_age", "resolv_age_ci95_low", "resolv_age_ci95_high"} else 1e-11
                assert abs(float(expected[k]) - float(v)) < tol, (k, expected[k], v)

    for ad in out["adapts"]:
        row = samples[ad["idx"]]["row"]
        py_s = adapt.recommend_for_patient(engine, row, target=adapt.DecisionTarget("delta_age", (5.0,)), units=adapt.SINGLE_ANALYTES)
        py_c = adapt.recommend_for_patient(engine, row, target=adapt.DecisionTarget("delta_age", (-5.0, 5.0)), units=adapt.CLINICAL_UNITS)
        assert abs(py_s["p_flip"] - ad["single"]["pflip"]) < 1e-14
        assert abs(py_c["p_flip"] - ad["clinical"]["pflip"]) < 1e-14
        assert list(py_s["recommendations"].unit) == [r["unit"] for r in ad["single"]["recommendations"]]
        assert list(py_c["recommendations"].unit) == [r["unit"] for r in ad["clinical"]["recommendations"]]


def test_vignette_python_chunks_execute():
    qmd = REPO_ROOT / "vignettes/RESOLVAge.qmd"
    if not qmd.is_file():
        pytest.skip("Vignette file not present in standalone test tree.")
    text = qmd.read_text(encoding="utf-8")
    chunks = re.findall(r"```\{python\}\n(.*?)```", text, flags=re.S)
    assert len(chunks) >= 6
    ns = {}
    for chunk in chunks:
        cleaned = "\n".join(line for line in chunk.splitlines() if not line.startswith("#|"))
        exec(compile(cleaned, str(qmd), "exec"), ns)
    assert "scores" in ns and "decision" in ns and "pace" in ns


def test_no_legacy_path_imports():
    import resolvage

    root = Path(resolvage.__file__).parent
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "sys.path" not in text, path
