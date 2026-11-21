"""Supported-axis survival and composition analyses.

Functions compare total physiological age acceleration with organ composition,
pool axis-specific associations and assess multisystem breadth. Unsupported
axes are combined into an unresolved contribution before model comparison.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import norm, qmc

from .engine import AXES, BITS, FEATURES, SPECS, folded, hazard_integral

AXCOLS: List[str] = [f"resolv_delta_{a}" for a in AXES]
Z975 = 1.959963984540054


# ---------------------------------------------------------------------------
# Conditional Student-t (nu=5, variance-floored, [-6, 6]-clipped) axis draws
# ---------------------------------------------------------------------------
def _allocate(engine, h: np.ndarray, drift: np.ndarray, age: np.ndarray, sex: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Replicate RESOLVAgeEngine.score_arrays axis allocation for complete-z draws."""
    m = engine.model
    prior_sd = np.sqrt(np.diag(m.sigma))
    pn, nn, _, _ = folded(drift, np.broadcast_to(prior_sd, drift.shape))
    diff = (h - (m.pos * pn + m.neg * nn)) @ engine.axis_members
    lp = m.age_rate * (age - 45.0) + m.male_coef * (1.0 - sex) + h.sum(axis=1)
    delta = engine.age_for(lp, sex) - age
    total = diff.sum(axis=1)
    ratio = np.divide(delta, total, out=np.zeros_like(delta), where=np.abs(total) > 1e-10)
    ax = np.where((np.abs(total) > 1e-10)[:, None], diff * ratio[:, None], diff / m.age_rate)
    mag = np.abs(ax)
    share = np.divide(
        mag,
        mag.sum(axis=1)[:, None],
        out=np.full_like(ax, 1.0 / len(AXES)),
        where=mag.sum(axis=1)[:, None] > 0,
    )
    ax += share * (delta - ax.sum(axis=1))[:, None]
    return ax, delta


def axis_posterior_draws(
    engine,
    y: np.ndarray,
    age: np.ndarray,
    sex: np.ndarray,
    n_draws: int = 128,
    seed: int = 51231,
    student_t: bool = True,
) -> np.ndarray:
    """Return `(n, n_draws, 5)` conditional draws of organ-axis contributions in years.

    When `student_t=True` and at least one assay is observed (`k_obs > 0`), missing
    standardized coordinates are simulated from a conditional multivariate Student-t
    reference (`nu = 5`) with Mahalanobis dispersion inflation for `d_O > k_obs`,
    a conservative variance floor at `d_O <= k_obs`, and domain clipping to `[-6, 6]`.
    """
    if n_draws < 2 or (n_draws & (n_draws - 1)) != 0:
        raise ValueError("n_draws must be a power of two >= 2 for scrambled Sobol draws.")
    z, drift = engine.normal(y, age, sex)
    codes = np.isfinite(z) @ BITS
    n, P = z.shape
    grid = qmc.Sobol(d=P + 1, scramble=True, seed=seed).random_base2(int(np.log2(n_draws)))
    eps = np.finfo(float).eps
    grid = np.clip(grid, eps, 1.0 - eps)
    G = norm.ppf(grid[:, :P])
    nu = float(getattr(engine, "student_t_df", 5.0))
    out = np.full((n, n_draws, len(AXES)), np.nan)
    m = engine.model
    for code in np.unique(codes):
        if code == 0:
            continue
        rows = np.flatnonzero(codes == code)
        obs, miss, _, _, V, _, _ = engine.pattern(int(code))
        mu, _, d2 = engine.posterior(z[rows], drift[rows], int(code))
        Z = np.repeat(mu[:, None, :], n_draws, axis=1)
        if len(miss):
            L = np.linalg.cholesky(V + 1e-10 * np.eye(len(miss)))
            shock = G[:, : len(miss)] @ L.T
            k_obs = len(obs)
            if student_t and k_obs > 0:
                chi_scale = np.sqrt((nu + k_obs) / stats.chi2.ppf(grid[:, -1], nu + k_obs))[:, None]
                infl = np.maximum(1.0, (nu - 2.0 + d2) / (nu + k_obs - 2.0))
                t_scale = np.sqrt(infl * (nu + k_obs - 2.0) / (nu + k_obs))[:, None, None]
                Z[:, :, miss] = np.clip(mu[:, None, miss] + t_scale * (shock * chi_scale)[None, :, :], -6.0, 6.0)
            else:
                Z[:, :, miss] = np.clip(mu[:, None, miss] + shock[None, :, :], -6.0, 6.0)
        h = np.maximum(Z, 0.0) * m.pos + np.maximum(-Z, 0.0) * m.neg
        k_rows = len(rows)
        ax, _ = _allocate(
            engine,
            h.reshape(k_rows * n_draws, P),
            np.repeat(drift[rows], n_draws, axis=0),
            np.repeat(age[rows], n_draws),
            np.repeat(sex[rows], n_draws),
        )
        out[rows] = ax.reshape(k_rows, n_draws, len(AXES))
    return out


def breadth_functionals(axis_years: np.ndarray, threshold: float = 1.5) -> Dict[str, np.ndarray]:
    """Compute positive-burden breadth indices for `(..., 5)` axis years."""
    b = np.maximum(axis_years, 0.0)
    s1, s2 = b.sum(-1), (b ** 2).sum(-1)
    n_eff = np.divide(s1 ** 2, s2, out=np.zeros_like(s1), where=s2 > 0)
    top = np.divide(b.max(-1), s1, out=np.zeros_like(s1), where=s1 > 0)
    return dict(
        n_eff=n_eff,
        n_over=(axis_years >= threshold).sum(-1).astype(float),
        top_share=top,
        positive_burden=s1,
    )


def posterior_breadth(draws: np.ndarray, threshold: float = 1.5) -> pd.DataFrame:
    """Compute posterior mean and SD of each nonlinear breadth functional."""
    f = breadth_functionals(draws, threshold)
    return pd.DataFrame(
        {
            **{f"E_{k}": v.mean(axis=1) for k, v in f.items()},
            **{f"SD_{k}": v.std(axis=1) for k, v in f.items()},
        }
    )


# ---------------------------------------------------------------------------
# Supported-axis conditioning & survival helpers
# ---------------------------------------------------------------------------
def prepare_supported_axes(
    df: pd.DataFrame,
    axis_gate: float = 0.40,
    min_cohort_availability: float = 0.50,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Filter to dual-gated rows where all cohort-supported axes are directly supported.

    Unsupported axes are folded into `resolv_delta_unresolved` so they never enter
    multivariable models as collinear surrogates of observed anthropometric traits.
    """
    d = df.copy()
    if "resolv_reviewable" in d.columns:
        d = d[d["resolv_reviewable"].astype(bool)].copy()
    if d.empty:
        return d, [], []

    has_any_raw = any(m in d.columns for m in FEATURES)
    supported_axes: List[str] = []
    ok_masks: Dict[str, pd.Series] = {}

    for a in AXES:
        ici_col = f"ici_{a}"
        ici_ok = d[ici_col].ge(axis_gate) if ici_col in d.columns else pd.Series(True, index=d.index)
        if has_any_raw:
            ms = [m for m, sp in zip(FEATURES, SPECS) if sp.axis == a and m in d.columns]
            direct_ok = d[ms].notna().any(axis=1) if ms else pd.Series(False, index=d.index)
            ok_a = ici_ok & direct_ok
        else:
            ok_a = ici_ok
        if float(ok_a.mean()) >= min_cohort_availability:
            supported_axes.append(a)
            ok_masks[a] = ok_a

    if not supported_axes:
        return d.iloc[0:0].copy(), [], []

    row_ok = pd.Series(True, index=d.index)
    for a in supported_axes:
        row_ok &= ok_masks[a]
    d = d.loc[row_ok].copy()

    extra_unres: List[str] = []
    if len(supported_axes) < len(AXES):
        supp_cols = [f"resolv_delta_{a}" for a in supported_axes]
        d["resolv_delta_unresolved"] = d["resolv_delta_age"] - d[supp_cols].sum(axis=1)
        if len(d) > 1 and float(d["resolv_delta_unresolved"].std(ddof=0)) > 1e-4:
            extra_unres = ["resolv_delta_unresolved"]

    return d, supported_axes, extra_unres


def _cox(
    df: pd.DataFrame,
    cols: Sequence[str],
    t: str = "t",
    e: str = "e",
    w: Optional[str] = None,
    strata: Optional[str] = None,
    cluster_col: Optional[str] = None,
    robust: bool = True,
):
    from lifelines import CoxPHFitter

    keep = [t, e, *cols] + ([w] if w else []) + ([strata] if strata else []) + ([cluster_col] if cluster_col else [])
    keep = list(dict.fromkeys(keep))
    d = df[keep].dropna().copy()
    d = d[d[t] > 0]
    const = [c_ for c_ in cols if d[c_].nunique() <= 1]
    if const:
        d = d.drop(columns=const)
    c = CoxPHFitter(penalizer=1e-6)
    kw = dict(duration_col=t, event_col=e, weights_col=w, robust=robust, strata=strata)
    if cluster_col:
        kw["cluster_col"] = cluster_col
    c.fit(d, **kw)
    return c, d


def _cox_vcov(fitter, used_df: pd.DataFrame, cluster_col: Optional[str] = None, robust: bool = True) -> pd.DataFrame:
    """Return full parameter covariance matrix matching the CoxPHFitter variance specification.

    In `lifelines`, `fitter.variance_matrix_` retains the model-based inverse Hessian even
    when `robust=True` or `cluster_col` is supplied; robust/cluster sandwich variance is
    computed via `_compute_sandwich_estimator` on normalized covariates. This helper extracts
    the complete `(p x p)` sandwich covariance matrix so off-diagonal covariances and diagonal
    standard errors agree identically with `fitter.standard_errors_`.
    """
    if not (robust or cluster_col):
        return fitter.variance_matrix_.copy()
    m = getattr(fitter, "_model", fitter)
    X, Ts, E, weights, *_ = m._preprocess_dataframe(used_df)
    X_norm = (X - m._norm_mean) / m._norm_std
    V_arr = np.asarray(m._compute_sandwich_estimator(X_norm, Ts, E, weights), dtype=float)
    V_arr = 0.5 * (V_arr + V_arr.T)
    return pd.DataFrame(V_arr, index=fitter.params_.index, columns=fitter.params_.index)


def _lr(full, reduced) -> Tuple[float, int, float]:
    stat = max(0.0, float(2.0 * (full.log_likelihood_ - reduced.log_likelihood_)))
    df_diff = int(len(full.params_) - len(reduced.params_))
    return stat, df_diff, float(stats.chi2.sf(stat, df_diff)) if df_diff > 0 else np.nan


def _efron_partial_loglik(t: np.ndarray, e: np.ndarray, lp: np.ndarray) -> float:
    """Compute held-out Efron Cox partial log-likelihood for linear predictor `lp`."""
    t = np.asarray(t, float)
    e = np.asarray(e, float) > 0
    lp = np.asarray(lp, float)
    if not np.any(e):
        return 0.0
    order = np.argsort(-t, kind="mergesort")
    ts = t[order]
    es = e[order]
    lps = lp[order]
    shift = float(np.max(lps))
    exps = np.exp(np.clip(lps - shift, -50.0, 50.0))
    cum_risk = np.cumsum(exps)

    n = len(ts)
    starts = np.r_[0, np.flatnonzero(ts[1:] != ts[:-1]) + 1]
    ends = np.r_[starts[1:], n]
    ll = 0.0
    for s_idx, e_idx in zip(starts, ends):
        ev_mask = es[s_idx:e_idx]
        d_count = int(ev_mask.sum())
        if d_count == 0:
            continue
        sum_lp_d = float(lps[s_idx:e_idx][ev_mask].sum())
        sum_exp_r = float(cum_risk[e_idx - 1])
        sum_exp_d = float(exps[s_idx:e_idx][ev_mask].sum())
        ll += sum_lp_d - d_count * shift
        for r in range(d_count):
            denom = max(sum_exp_r - (r / d_count) * sum_exp_d, 1e-300)
            ll -= float(np.log(denom))
    return float(ll)


# ---------------------------------------------------------------------------
# Total age acceleration and axis-specific associations (L1)
# ---------------------------------------------------------------------------
def test_common_currency(
    df: pd.DataFrame,
    cohort: str,
    covars: Sequence[str] = ("age", "sex_female"),
    t: str = "t",
    e: str = "e",
    w: Optional[str] = None,
    cluster_col: Optional[str] = None,
    axis_gate: float = 0.40,
    min_cohort_availability: float = 0.50,
    robust: bool = True,
) -> Dict[str, object]:
    """Compare total age acceleration and directly supported axis contributions."""
    d_prep, supported_axes, extra_unres = prepare_supported_axes(
        df, axis_gate=axis_gate, min_cohort_availability=min_cohort_availability
    )
    if len(supported_axes) < 2:
        raise ValueError(f"{cohort}: requires >=2 supported axes, got {supported_axes}.")

    supp_cols = [f"resolv_delta_{a}" for a in supported_axes]
    req = [t, e, "resolv_delta_age", *supp_cols, *extra_unres, *covars]
    if w:
        req.append(w)
    if cluster_col and cluster_col in d_prep.columns:
        req.append(cluster_col)
    else:
        cluster_col = None
    d = d_prep[list(dict.fromkeys(req))].dropna().copy()
    d = d[d[t] > 0].copy()

    null, _ = _cox(d, list(covars), t, e, w=w, cluster_col=cluster_col, robust=robust)
    red, _ = _cox(d, ["resolv_delta_age", *covars], t, e, w=w, cluster_col=cluster_col, robust=robust)
    full, used = _cox(d, [*supp_cols, *extra_unres, *covars], t, e, w=w, cluster_col=cluster_col, robust=robust)

    b = full.params_[supp_cols].to_numpy(float)
    vcov_df = _cox_vcov(full, used, cluster_col=cluster_col, robust=robust)
    V = vcov_df.loc[supp_cols, supp_cols].to_numpy(float)
    k = len(supp_cols)
    C = np.hstack([np.ones((k - 1, 1)), -np.eye(k - 1)])
    diff = C @ b
    wald = float(diff @ np.linalg.solve(C @ V @ C.T, diff))
    wald_df = k - 1
    wald_p = float(stats.chi2.sf(wald, wald_df))

    chi2_mag, df_mag, p_mag = _lr(red, null)
    chi2_comp, df_comp, p_comp = _lr(full, red)
    excess_mag = max(0.0, chi2_mag - float(df_mag))
    excess_comp = max(0.0, chi2_comp - float(df_comp))
    mag_share_raw = float(chi2_mag / (chi2_mag + chi2_comp)) if (chi2_mag + chi2_comp) > 0 else np.nan
    mag_share_excess = float(excess_mag / (excess_mag + excess_comp)) if (excess_mag + excess_comp) > 0 else np.nan

    bt = float(red.params_["resolv_delta_age"])
    events = int(used[e].sum())
    reliable_ratio = bool(len(supported_axes) >= 4 and events >= 250)
    cov_kind = "cluster_sandwich" if cluster_col else ("robust_sandwich" if robust else "model_hessian")
    converged = bool(np.isfinite(b).all() and np.isfinite(V).all())

    rows = []
    for i, a in enumerate(supported_axes):
        se_i = float(np.sqrt(max(V[i, i], 0.0)))
        ex = float(b[i] / bt) if abs(bt) > 1e-12 else np.nan
        rows.append(
            dict(
                cohort=cohort,
                axis=a,
                log_hr_per_year=float(b[i]),
                se=se_i,
                hr_per_year=float(np.exp(b[i])),
                ci95_low=float(np.exp(b[i] - Z975 * se_i)),
                ci95_high=float(np.exp(b[i] + Z975 * se_i)),
                exchange_rate_vs_total=ex,
                exchange_rate_reported=ex if reliable_ratio else np.nan,
                reliable_exchange_ratio=reliable_ratio,
                n_supported_axes=k,
                events=events,
                covariance_type=cov_kind,
                converged=converged,
            )
        )

    return dict(
        per_axis=pd.DataFrame(rows),
        vcov_axes=pd.DataFrame(V, index=supported_axes, columns=supported_axes),
        summary=dict(
            cohort=cohort,
            n=len(used),
            events=events,
            n_supported_axes=k,
            supported_axes=",".join(supported_axes),
            log_hr_total_per_year=bt,
            hr_total_per_year=float(np.exp(bt)),
            wald_equal_rates=wald,
            wald_df=wald_df,
            wald_p=wald_p,
            chi2_mag=chi2_mag,
            chi2_comp=chi2_comp,
            df_comp=df_comp,
            excess_mag=excess_mag,
            excess_comp=excess_comp,
            mag_info_share_raw=mag_share_raw,
            mag_info_share_excess=mag_share_excess,
            lr_composition=chi2_comp,
            lr_df=df_comp,
            lr_p=p_comp,
            reliable_exchange_ratio=reliable_ratio,
            covariance_type=cov_kind,
            converged=converged,
        ),
    )


def _fit_interval_gompertz(
    X: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    death: np.ndarray,
    clusters: Optional[np.ndarray] = None,
    init_beta: Optional[np.ndarray] = None,
    init_gamma: float = 0.08,
    ridge: float = 1e-6,
) -> Dict[str, object]:
    """Multi-covariate interval-censored Gompertz MLE with cluster sandwich covariance."""
    n, p = X.shape
    death = np.asarray(death, bool)
    l = np.asarray(lower, float)
    u = np.where(death, np.asarray(upper, float), l)

    def _expm1_ratio(delta: np.ndarray) -> np.ndarray:
        out = np.zeros_like(delta, dtype=float)
        small = delta < 1e-6
        mid = (~small) & (delta <= 500.0)
        ds = delta[small]
        out[small] = 1.0 - 0.5 * ds + (ds * ds) / 12.0
        dm = delta[mid]
        out[mid] = dm / np.expm1(dm)
        return out

    def _inv_expm1(delta: np.ndarray) -> np.ndarray:
        d_clamped = np.maximum(delta, 1e-12)
        out = np.zeros_like(d_clamped, dtype=float)
        ok = d_clamped <= 500.0
        out[ok] = 1.0 / np.expm1(d_clamped[ok])
        return out

    def _score_and_ll(theta: np.ndarray, add_ridge: bool = True) -> Tuple[float, np.ndarray, np.ndarray]:
        beta = theta[:p]
        g = float(theta[p])
        lp = np.clip(X @ beta, -35.0, 15.0)
        h = np.exp(lp)
        Gl = hazard_integral(g, l)
        Gu = hazard_integral(g, u)
        Hl = h * Gl
        diff = np.maximum(h * (Gu - Gl), 1e-12)

        ll_i = -Hl.copy()
        ll_i[death] += np.log(-np.expm1(-diff[death]))

        d_eta = -Hl.copy()
        d_eta[death] += _expm1_ratio(diff[death])

        dGl = (l * np.exp(g * l) - Gl) / g
        dGu = np.where(death, (u * np.exp(g * u) - Gu) / g, dGl)
        d_g = -h * dGl
        d_g[death] += h[death] * (dGu[death] - dGl[death]) * _inv_expm1(diff[death])

        scores = np.column_stack([X * d_eta[:, None], d_g])
        nll = -float(ll_i.sum())
        grad = -scores.sum(axis=0)
        if add_ridge and p > 1:
            nll += 0.5 * ridge * float(np.sum(beta[1:] ** 2))
            grad[1:p] += ridge * beta[1:]
        return nll, grad, scores

    if init_beta is None:
        b0 = np.zeros(p, float)
        b0[0] = -6.0
    else:
        b0 = np.asarray(init_beta, float).copy()
    theta0 = np.r_[b0, float(np.clip(init_gamma, 0.002, 0.45))]
    bounds = [(-15.0, 2.0)] + [(-4.0, 4.0)] * (p - 1) + [(0.001, 0.5)]
    res = minimize(
        lambda th: _score_and_ll(th, add_ridge=True)[:2],
        theta0,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 500},
    )
    theta_hat = res.x
    nll_unpen, grad_pen, scores = _score_and_ll(theta_hat, add_ridge=False)

    q = p + 1
    H = np.zeros((q, q), float)
    eps_vec = np.array([1e-5] * p + [1e-5])
    for j in range(q):
        step = np.zeros(q, float)
        step[j] = eps_vec[j]
        _, gp, _ = _score_and_ll(theta_hat + step, add_ridge=True)
        _, gm, _ = _score_and_ll(theta_hat - step, add_ridge=True)
        H[:, j] = (gp - gm) / (2.0 * eps_vec[j])
    H = 0.5 * (H + H.T)

    if clusters is not None and pd.Series(clusters).nunique() >= 2:
        cl_df = pd.DataFrame(scores).groupby(np.asarray(clusters), sort=False).sum()
        G = len(cl_df)
        U = cl_df.to_numpy(float)
        M = (G / max(G - 1, 1)) * (U.T @ U)
    else:
        M = (n / max(n - 1, 1)) * (scores.T @ scores)

    H_reg = H + 1e-9 * np.eye(q)
    H_inv = np.linalg.inv(H_reg)
    cov = H_inv @ M @ H_inv
    return dict(
        beta=theta_hat[:p],
        gamma=float(theta_hat[p]),
        ll=-float(nll_unpen),
        cov_beta=cov[:p, :p],
        success=bool(res.success),
        message=str(res.message),
        max_grad_norm=float(np.max(np.abs(grad_pen))),
    )


def test_common_currency_interval(
    df: pd.DataFrame,
    cohort: str,
    covars: Sequence[str] = ("age", "sex_female"),
    lower: str = "lower",
    upper: str = "upper",
    death: str = "death",
    cluster_col: Optional[str] = "cluster",
    axis_gate: float = 0.40,
    min_cohort_availability: float = 0.50,
) -> Dict[str, object]:
    """Compare age acceleration and axis contributions with interval-censored follow-up."""
    d_prep, supported_axes, extra_unres = prepare_supported_axes(
        df, axis_gate=axis_gate, min_cohort_availability=min_cohort_availability
    )
    if len(supported_axes) < 2:
        raise ValueError(f"{cohort}: requires >=2 supported axes, got {supported_axes}.")

    supp_cols = [f"resolv_delta_{a}" for a in supported_axes]
    req = [lower, upper, death, "resolv_delta_age", *supp_cols, *extra_unres, *covars]
    if cluster_col and cluster_col in d_prep.columns:
        req.append(cluster_col)
    d = d_prep[list(dict.fromkeys(req))].dropna().copy()
    if "valid_followup" in df.columns:
        d = d.loc[df.loc[d.index, "valid_followup"].astype(bool)].copy()

    cov_cols = []
    for c_ in covars:
        if d[c_].nunique() <= 1:
            continue
        if c_ == "age":
            d["_age10_ic"] = (d["age"].to_numpy(float) - 50.0) / 10.0
            cov_cols.append("_age10_ic")
        else:
            cov_cols.append(c_)

    cl = d[cluster_col].to_numpy() if (cluster_col and cluster_col in d.columns) else None
    l_arr = d[lower].to_numpy(float)
    u_arr = d[upper].to_numpy(float)
    e_arr = d[death].to_numpy(bool)

    X0 = np.column_stack([np.ones(len(d)), d[cov_cols].to_numpy(float)])
    fit0 = _fit_interval_gompertz(X0, l_arr, u_arr, e_arr, clusters=cl)

    X1 = np.column_stack([np.ones(len(d)), d["resolv_delta_age"].to_numpy(float), d[cov_cols].to_numpy(float)])
    init1 = np.r_[fit0["beta"][0], 0.0, fit0["beta"][1:]]
    fit1 = _fit_interval_gompertz(X1, l_arr, u_arr, e_arr, clusters=cl, init_beta=init1, init_gamma=fit0["gamma"])

    bt = float(fit1["beta"][1])
    k = len(supp_cols)
    ax_cols_all = [*supp_cols, *extra_unres]
    X2 = np.column_stack([np.ones(len(d)), d[ax_cols_all].to_numpy(float), d[cov_cols].to_numpy(float)])
    init2 = np.r_[fit1["beta"][0], np.full(len(ax_cols_all), bt), fit1["beta"][2:]]
    fit2 = _fit_interval_gompertz(X2, l_arr, u_arr, e_arr, clusters=cl, init_beta=init2, init_gamma=fit1["gamma"])

    b = fit2["beta"][1 : 1 + k]
    V = fit2["cov_beta"][1 : 1 + k, 1 : 1 + k]
    C = np.hstack([np.ones((k - 1, 1)), -np.eye(k - 1)])
    diff = C @ b
    wald = float(diff @ np.linalg.solve(C @ V @ C.T, diff))
    wald_df = k - 1
    wald_p = float(stats.chi2.sf(wald, wald_df))

    chi2_mag = max(0.0, float(2.0 * (fit1["ll"] - fit0["ll"])))
    chi2_comp = max(0.0, float(2.0 * (fit2["ll"] - fit1["ll"])))
    df_comp = len(ax_cols_all) - 1
    excess_mag = max(0.0, chi2_mag - 1.0)
    excess_comp = max(0.0, chi2_comp - float(df_comp))
    mag_share_raw = float(chi2_mag / (chi2_mag + chi2_comp)) if (chi2_mag + chi2_comp) > 0 else np.nan
    mag_share_excess = float(excess_mag / (excess_mag + excess_comp)) if (excess_mag + excess_comp) > 0 else np.nan

    events = int(e_arr.sum())
    reliable_ratio = bool(len(supported_axes) >= 4 and events >= 250)
    converged = bool(fit0["success"] and fit1["success"] and fit2["success"])
    cov_kind = "cluster_sandwich" if (cl is not None and pd.Series(cl).nunique() >= 2) else "robust_sandwich"

    rows = []
    for i, a in enumerate(supported_axes):
        se_i = float(np.sqrt(max(V[i, i], 0.0)))
        ex = float(b[i] / bt) if abs(bt) > 1e-12 else np.nan
        rows.append(
            dict(
                cohort=cohort,
                axis=a,
                log_hr_per_year=float(b[i]),
                se=se_i,
                hr_per_year=float(np.exp(b[i])),
                ci95_low=float(np.exp(b[i] - Z975 * se_i)),
                ci95_high=float(np.exp(b[i] + Z975 * se_i)),
                exchange_rate_vs_total=ex,
                exchange_rate_reported=ex if reliable_ratio else np.nan,
                reliable_exchange_ratio=reliable_ratio,
                n_supported_axes=k,
                events=events,
                covariance_type=cov_kind,
                converged=converged,
            )
        )

    diagnostics = dict(
        fit0_converged=fit0["success"],
        fit1_converged=fit1["success"],
        fit2_converged=fit2["success"],
        all_converged=converged,
        messages=[fit0["message"], fit1["message"], fit2["message"]],
    )

    return dict(
        per_axis=pd.DataFrame(rows),
        vcov_axes=pd.DataFrame(V, index=supported_axes, columns=supported_axes),
        diagnostics=diagnostics,
        summary=dict(
            cohort=cohort,
            n=len(d),
            events=events,
            n_supported_axes=k,
            supported_axes=",".join(supported_axes),
            log_hr_total_per_year=bt,
            hr_total_per_year=float(np.exp(bt)),
            wald_equal_rates=wald,
            wald_df=wald_df,
            wald_p=wald_p,
            chi2_mag=chi2_mag,
            chi2_comp=chi2_comp,
            df_comp=df_comp,
            excess_mag=excess_mag,
            excess_comp=excess_comp,
            mag_info_share_raw=mag_share_raw,
            mag_info_share_excess=mag_share_excess,
            lr_composition=chi2_comp,
            lr_df=df_comp,
            lr_p=float(stats.chi2.sf(chi2_comp, df_comp)) if df_comp > 0 else np.nan,
            reliable_exchange_ratio=reliable_ratio,
            gamma=fit2["gamma"],
            covariance_type=cov_kind,
            converged=converged,
        ),
    )


def reml_hksj_meta(est: np.ndarray, se: np.ndarray) -> Dict[str, float]:
    """REML random-effects pooling with modified Hartung-Knapp-Sidik-Jonkman CI."""
    est = np.asarray(est, float)
    se = np.asarray(se, float)
    ok = np.isfinite(est) & np.isfinite(se) & (se > 0)
    est, se = est[ok], se[ok]
    k = len(est)
    if k == 0:
        return dict(estimate=np.nan, low=np.nan, high=np.nan, tau2=np.nan, I2=np.nan, Q=np.nan, k=0)
    if k == 1:
        half = Z975 * float(se[0])
        return dict(
            estimate=float(est[0]),
            low=float(est[0] - half),
            high=float(est[0] + half),
            tau2=0.0,
            I2=0.0,
            Q=0.0,
            k=1,
        )

    v = se ** 2

    def restricted(tau2: float) -> float:
        vv = v + tau2
        w = 1.0 / vv
        center = float(np.average(est, weights=w))
        return 0.5 * float(np.log(vv).sum() + np.log(w.sum()) + np.sum(w * (est - center) ** 2))

    opt = minimize_scalar(restricted, bounds=(0.0, 4.0), method="bounded")
    tau2 = 0.0 if restricted(0.0) <= opt.fun else float(opt.x)
    w = 1.0 / (v + tau2)
    mu = float(np.average(est, weights=w))
    factor = max(1.0, float(np.sum(w * (est - mu) ** 2) / (k - 1)))
    se_mu = float(np.sqrt(factor / np.sum(w)))
    half = float(stats.t.ppf(0.975, k - 1) * se_mu)

    w_fe = 1.0 / v
    mu_fe = float(np.average(est, weights=w_fe))
    q = float(np.sum(w_fe * (est - mu_fe) ** 2))
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0
    return dict(estimate=mu, low=mu - half, high=mu + half, tau2=tau2, I2=i2, Q=q, k=k)


random_effects = reml_hksj_meta


def pool_common_currency(
    per_axis: pd.DataFrame,
    exclude_nhanes: bool = True,
    require_converged: bool = True,
) -> pd.DataFrame:
    """Pool per-axis-year log-HRs across cohorts via REML + modified HKSJ."""
    src = per_axis.copy()
    if exclude_nhanes:
        src = src[~src["cohort"].astype(str).str.contains("NHANES", case=False, na=False)].copy()
    n_nonconverged = 0
    excluded_cohorts: List[str] = []
    if "converged" in src.columns:
        bad = ~src["converged"].fillna(True).astype(bool)
        n_nonconverged = int(bad.sum())
        if n_nonconverged > 0:
            excluded_cohorts = sorted(src.loc[bad, "cohort"].astype(str).unique().tolist())
            warnings.warn(
                f"{n_nonconverged} axis estimate(s) from non-converged fit(s) {excluded_cohorts} detected in pool_common_currency.",
                RuntimeWarning,
                stacklevel=2,
            )
            if require_converged:
                src = src.loc[~bad].copy()

    out = []
    for a, g in src.groupby("axis", sort=False):
        r = reml_hksj_meta(g["log_hr_per_year"].to_numpy(float), g["se"].to_numpy(float))
        out.append(
            dict(
                axis=a,
                cohorts=int(r["k"]),
                hr_per_year=float(np.exp(r["estimate"])) if np.isfinite(r["estimate"]) else np.nan,
                low=float(np.exp(r["low"])) if np.isfinite(r["low"]) else np.nan,
                high=float(np.exp(r["high"])) if np.isfinite(r["high"]) else np.nan,
                I2=r["I2"],
                tau2=r["tau2"],
                Q=r["Q"],
            )
        )
    res_df = pd.DataFrame(out)
    res_df.attrs["diagnostics"] = dict(
        n_nonconverged_rows=n_nonconverged,
        nonconverged_cohorts=excluded_cohorts,
        require_converged=require_converged,
    )
    return res_df


# ---------------------------------------------------------------------------
# Strictly nested competing-risks double dissociation (L2, Lunn-McNeil 1995)
# ---------------------------------------------------------------------------
def composition_coordinates(df: pd.DataFrame, axes: Sequence[str] = AXES) -> pd.DataFrame:
    """Zero-sum composition coordinates at fixed total over `axes` (standardized)."""
    cols_in = [f"resolv_delta_{a}" for a in axes]
    a = df[cols_in].to_numpy(float)
    c = a - a.mean(axis=1, keepdims=True)
    cols = [f"comp_{x}" for x in axes]
    out = pd.DataFrame(c, columns=cols, index=df.index)
    sd = out.std(ddof=0).replace(0.0, 1.0)
    return (out - out.mean()) / sd


def _assign_folds(
    df: pd.DataFrame,
    event_col: str,
    cause_col: str,
    cluster_col: Optional[str],
    n_folds: int,
    seed: int,
) -> np.ndarray:
    """Assign balanced cluster-grouped (or stratified) cross-validation folds."""
    rng = np.random.default_rng(seed)
    if cluster_col and cluster_col in df.columns and df[cluster_col].notna().all():
        cl_series = df[cluster_col].astype(str)
    elif {"cycle", "strata", "psu"}.issubset(df.columns):
        cl_series = df["cycle"].astype(str) + "|" + df["strata"].astype(str) + "|" + df["psu"].astype(str)
    else:
        folds = np.zeros(len(df), dtype=int)
        strata_key = np.where(df[event_col] == 1, df[cause_col].astype(str), "__cens__")
        for _, idx in pd.Series(np.arange(len(df))).groupby(strata_key):
            arr = idx.to_numpy().copy()
            rng.shuffle(arr)
            folds[arr] = np.arange(len(arr)) % n_folds
        return folds

    cl_codes, _ = pd.factorize(cl_series)
    n_cl = int(cl_codes.max()) + 1
    if n_cl < n_folds:
        raise ValueError(f"Only {n_cl} clusters available for {n_folds}-fold CV.")
    ev = df[event_col].to_numpy(int)
    cl_ev = np.bincount(cl_codes, weights=ev, minlength=n_cl)
    order = np.arange(n_cl)
    rng.shuffle(order)
    order = order[np.argsort(-cl_ev[order], kind="mergesort")]
    fold_ev = np.zeros(n_folds, dtype=float)
    cl_fold = np.zeros(n_cl, dtype=int)
    for cid in order:
        f_min = int(np.argmin(fold_ev))
        cl_fold[cid] = f_min
        fold_ev[f_min] += cl_ev[cid]
    return cl_fold[cl_codes]


def _prep_efron_stratum(t: np.ndarray, e: np.ndarray):
    """Precompute descending risk-set indices and Efron tie sub-steps for one cause stratum."""
    order = np.argsort(-t, kind="mergesort")
    ts = t[order]
    es = e[order] > 0
    n = len(ts)
    starts = np.r_[0, np.flatnonzero(ts[1:] != ts[:-1]) + 1]
    ends = np.r_[starts[1:], n]
    d_all = np.add.reduceat(es.astype(int), starts)
    ev_mask = d_all > 0
    end_idx = ends[ev_mask] - 1
    d_cnt = d_all[ev_mask]
    g_list, frac_list = [], []
    for idx_g, d_c in enumerate(d_cnt):
        for r in range(int(d_c)):
            g_list.append(idx_g)
            frac_list.append(r / float(d_c))
    return (
        order,
        es,
        starts,
        ev_mask,
        end_idx,
        np.asarray(g_list, dtype=int),
        np.asarray(frac_list, dtype=float),
    )


def _vec_efron_nll_grad(beta: np.ndarray, X_ord: np.ndarray, prep, l2: float = 1e-6) -> Tuple[float, np.ndarray]:
    """Vectorized Efron partial negative log-likelihood and gradient for one cause stratum."""
    _, es, starts, ev_mask, end_idx, g_arr, frac_arr = prep
    if not len(g_arr):
        return 0.5 * l2 * float(beta @ beta), l2 * beta
    lp = X_ord @ beta
    sh = float(np.max(lp))
    ex = np.exp(np.clip(lp - sh, -50.0, 50.0))
    cum_ex = np.cumsum(ex)
    cum_Xex = np.cumsum(X_ord * ex[:, None], axis=0)
    R_ex = cum_ex[end_idx]
    R_Xex = cum_Xex[end_idx]
    ev_ex = np.where(es, ex, 0.0)
    D_ex = np.add.reduceat(ev_ex, starts)[ev_mask]
    D_Xex = np.add.reduceat(X_ord * ev_ex[:, None], starts, axis=0)[ev_mask]
    den = np.maximum(R_ex[g_arr] - frac_arr * D_ex[g_arr], 1e-300)
    ll = float(lp[es].sum()) - float(es.sum()) * sh - float(np.log(den).sum())
    w_R = np.bincount(g_arr, weights=1.0 / den, minlength=len(R_ex))
    w_D = np.bincount(g_arr, weights=frac_arr / den, minlength=len(R_ex))
    grad = X_ord[es].sum(axis=0) - (w_R[:, None] * R_Xex - w_D[:, None] * D_Xex).sum(axis=0)
    return -ll + 0.5 * l2 * float(beta @ beta), -grad + l2 * beta


def _fit_stratified_lunn_mcneil_hierarchy(
    df_sub: pd.DataFrame,
    qualifying_causes: Sequence[str],
    keep_comp: Sequence[str],
    cov_model: Sequence[str],
    t: str,
    e: str,
    l2: float = 1e-6,
) -> Dict[str, object]:
    """Fit the 6 strictly nested cause-stratified Lunn-McNeil models with nested warm-starts:
      M_0           : cause-stratified h0c(t) + cause-specific cov_model
      M_W_mag       : M_0 + common scalar dage_z (+1 df)
      M_W_full      : M_W_mag + common (k-1) composition (+(k-1) df)
      M_H_mag       : M_0 + cause-specific dage_z (+(C-1) df over M_W_mag)
      M_H_mag_W_comp: M_H_mag + common (k-1) composition (+(k-1) df over M_H_mag; +(C-1) df over M_W_full)
      M_H_full      : M_H_mag_W_comp + cause-specific composition (+(C-1)*(k-1) df over M_H_mag_W_comp)
    """
    t_arr = df_sub[t].to_numpy(float)
    e_arr = df_sub[e].to_numpy(int)
    cg_arr = df_sub["cg"].to_numpy()
    p_cov = len(cov_model)
    p_cmp = len(keep_comp)
    C = len(qualifying_causes)

    X_cov = df_sub[list(cov_model)].to_numpy(float) if p_cov else np.zeros((len(df_sub), 0), float)
    X_mag = df_sub[["dage_z"]].to_numpy(float)
    X_cmp = df_sub[list(keep_comp)].to_numpy(float)

    strata = []
    for c_name in qualifying_causes:
        ek = ((e_arr == 1) & (cg_arr == c_name)).astype(int)
        pr = _prep_efron_stratum(t_arr, ek)
        ord_k = pr[0]
        strata.append((X_cov[ord_k], X_mag[ord_k], X_cmp[ord_k], pr))

    opt_opts = {"ftol": 1e-13, "gtol": 1e-7, "maxiter": 500}
    model_status: Dict[str, bool] = {}
    max_grad = 0.0

    def _fit_uncoupled(mode: str, init_per_cause: Optional[List[np.ndarray]] = None):
        nonlocal max_grad
        ll_tot = 0.0
        betas = []
        ok_all = True
        for k, (Xc, Xm, Xq, pr) in enumerate(strata):
            X = Xc if mode == "0" else (np.hstack([Xc, Xm]) if mode == "H_mag" else np.hstack([Xc, Xm, Xq]))
            if X.shape[1] == 0:
                ll_u, _ = _vec_efron_nll_grad(np.zeros(0), X, pr, l2=0.0)
                ll_tot += -ll_u
                betas.append(np.zeros(0))
                continue
            b_init = np.zeros(X.shape[1]) if init_per_cause is None else init_per_cause[k].copy()
            res = minimize(
                lambda b: _vec_efron_nll_grad(b, X, pr, l2=l2),
                b_init,
                jac=True,
                method="L-BFGS-B",
                options=opt_opts,
            )
            nll_u, g_pen = _vec_efron_nll_grad(res.x, X, pr, l2=l2)
            max_grad = max(max_grad, float(np.max(np.abs(g_pen))))
            if not (res.success or float(np.max(np.abs(g_pen))) < 1e-4):
                ok_all = False
            ll_u, _ = _vec_efron_nll_grad(res.x, X, pr, l2=0.0)
            ll_tot += -ll_u
            betas.append(res.x)
        model_status[f"M_{mode}"] = ok_all
        return ll_tot, betas

    def _fit_coupled(mode: str, theta_init: np.ndarray):
        nonlocal max_grad

        def _obj(theta: np.ndarray, pen: float = l2):
            nll = 0.0
            grad = np.zeros_like(theta)
            for k, (Xc, Xm, Xq, pr) in enumerate(strata):
                if mode == "W_mag":
                    idx = [*range(p_cov * k, p_cov * (k + 1)), p_cov * C]
                    X = np.hstack([Xc, Xm])
                elif mode == "W_full":
                    idx = [*range(p_cov * k, p_cov * (k + 1)), *range(p_cov * C, p_cov * C + 1 + p_cmp)]
                    X = np.hstack([Xc, Xm, Xq])
                else:
                    idx = [*range((p_cov + 1) * k, (p_cov + 1) * (k + 1)), *range((p_cov + 1) * C, (p_cov + 1) * C + p_cmp)]
                    X = np.hstack([Xc, Xm, Xq])
                nk, gk = _vec_efron_nll_grad(theta[idx], X, pr, l2=0.0)
                nll += nk
                grad[idx] += gk
            if pen > 0:
                nll += 0.5 * pen * float(theta @ theta)
                grad += pen * theta
            return nll, grad

        res = minimize(_obj, theta_init.copy(), jac=True, method="L-BFGS-B", options=opt_opts)
        _, g_pen = _obj(res.x, pen=l2)
        g_inf = float(np.max(np.abs(g_pen))) if len(g_pen) else 0.0
        max_grad = max(max_grad, g_inf)
        model_status[f"M_{mode}"] = bool(res.success or g_inf < 1e-4)
        nll_u, _ = _obj(res.x, pen=0.0)
        per_cause_betas = []
        for k in range(C):
            if mode == "W_mag":
                idx = [*range(p_cov * k, p_cov * (k + 1)), p_cov * C]
            elif mode == "W_full":
                idx = [*range(p_cov * k, p_cov * (k + 1)), *range(p_cov * C, p_cov * C + 1 + p_cmp)]
            else:
                idx = [*range((p_cov + 1) * k, (p_cov + 1) * (k + 1)), *range((p_cov + 1) * C, (p_cov + 1) * C + p_cmp)]
            per_cause_betas.append(res.x[idx])
        return -nll_u, per_cause_betas, res.x

    # Strictly nested warm-started optimization chain
    ll_0, b_0 = _fit_uncoupled("0")

    init_Wm = np.r_[np.concatenate(b_0) if p_cov else np.zeros(0), 0.0]
    ll_W_mag, b_W_mag, th_Wm = _fit_coupled("W_mag", init_Wm)

    init_Wf = np.r_[th_Wm, np.zeros(p_cmp)]
    ll_W_full, b_W_full, th_Wf = _fit_coupled("W_full", init_Wf)

    init_Hm = [b_W_mag[k].copy() for k in range(C)]
    ll_H_mag, b_H_mag = _fit_uncoupled("H_mag", init_per_cause=init_Hm)

    init_HmWc = np.r_[np.concatenate(b_H_mag), th_Wf[p_cov * C + 1 :]]
    ll_H_mag_W_comp, b_H_mag_W_comp, _ = _fit_coupled("H_mag_W_comp", init_HmWc)

    init_Hf = [b_H_mag_W_comp[k].copy() for k in range(C)]
    ll_H_full, b_H_full = _fit_uncoupled("H_full", init_per_cause=init_Hf)

    return dict(
        ll_0=ll_0,
        ll_W_mag=ll_W_mag,
        ll_W_full=ll_W_full,
        ll_H_mag=ll_H_mag,
        ll_H_mag_W_comp=ll_H_mag_W_comp,
        ll_H_full=ll_H_full,
        b_0=b_0,
        b_W_mag=b_W_mag,
        b_W_full=b_W_full,
        b_H_mag=b_H_mag,
        b_H_mag_W_comp=b_H_mag_W_comp,
        b_H_full=b_H_full,
        converged=all(model_status.values()),
        model_status=model_status,
        max_grad_norm=max_grad,
    )


def _l2_core_stats(
    elig: pd.DataFrame,
    qualifying_causes: Sequence[str],
    keep_comp: Sequence[str],
    cov_model: Sequence[str],
    t: str,
    e: str,
    folds: Optional[np.ndarray],
) -> Dict[str, object]:
    """Compute strictly nested full-sample and out-of-fold Lunn-McNeil Cox decomposition statistics."""
    fit = _fit_stratified_lunn_mcneil_hierarchy(elig, qualifying_causes, keep_comp, cov_model, t, e)

    when_mag = max(0.0, float(2.0 * (fit["ll_W_mag"] - fit["ll_0"])))
    when_comp = max(0.0, float(2.0 * (fit["ll_W_full"] - fit["ll_W_mag"])))
    how_mag = max(0.0, float(2.0 * (fit["ll_H_mag"] - fit["ll_W_mag"])))
    how_mag_cond = max(0.0, float(2.0 * (fit["ll_H_mag_W_comp"] - fit["ll_W_full"])))
    how_comp = max(0.0, float(2.0 * (fit["ll_H_full"] - fit["ll_H_mag_W_comp"])))

    oof_when_mag = np.nan
    oof_when_comp = np.nan
    oof_how_mag = np.nan
    oof_how_comp = np.nan
    oof_converged = True

    if folds is not None:
        oof_0 = oof_Wm = oof_Wf = oof_Hm = oof_HmWc = oof_Hf = 0.0
        for f_id in np.unique(folds):
            tr = folds != f_id
            va = folds == f_id
            d_tr = elig.loc[tr]
            d_va = elig.loc[va]
            f_tr = _fit_stratified_lunn_mcneil_hierarchy(d_tr, qualifying_causes, keep_comp, cov_model, t, e)
            oof_converged = oof_converged and bool(f_tr["converged"])

            t_va = d_va[t].to_numpy(float)
            e_va = d_va[e].to_numpy(int)
            cg_va = d_va["cg"].to_numpy()
            Xc_va = d_va[list(cov_model)].to_numpy(float) if len(cov_model) else np.zeros((len(d_va), 0), float)
            Xm_va = d_va[["dage_z"]].to_numpy(float)
            Xq_va = d_va[list(keep_comp)].to_numpy(float)

            for k, c_name in enumerate(qualifying_causes):
                ek_va = ((e_va == 1) & (cg_va == c_name)).astype(int)
                if not np.any(ek_va):
                    continue
                X0 = Xc_va
                X1 = np.hstack([Xc_va, Xm_va])
                X2 = np.hstack([Xc_va, Xm_va, Xq_va])
                oof_0 += _efron_partial_loglik(t_va, ek_va, X0 @ f_tr["b_0"][k] if X0.shape[1] else np.zeros(len(t_va)))
                oof_Wm += _efron_partial_loglik(t_va, ek_va, X1 @ f_tr["b_W_mag"][k])
                oof_Wf += _efron_partial_loglik(t_va, ek_va, X2 @ f_tr["b_W_full"][k])
                oof_Hm += _efron_partial_loglik(t_va, ek_va, X1 @ f_tr["b_H_mag"][k])
                oof_HmWc += _efron_partial_loglik(t_va, ek_va, X2 @ f_tr["b_H_mag_W_comp"][k])
                oof_Hf += _efron_partial_loglik(t_va, ek_va, X2 @ f_tr["b_H_full"][k])

        oof_when_mag = float(oof_Wm - oof_0)
        oof_when_comp = float(oof_Wf - oof_Wm)
        oof_how_mag = float(oof_Hm - oof_Wm)
        oof_how_comp = float(oof_Hf - oof_HmWc)

    return dict(
        when_mag=when_mag,
        when_comp=when_comp,
        how_mag=how_mag,
        how_mag_cond=how_mag_cond,
        how_comp=how_comp,
        oof_when_mag=oof_when_mag,
        oof_when_comp=oof_when_comp,
        oof_how_mag=oof_how_mag,
        oof_how_comp=oof_how_comp,
        converged=bool(fit["converged"] and oof_converged),
        model_status=fit["model_status"],
        max_grad_norm=float(fit["max_grad_norm"]),
    )


def double_dissociation_time_to_event(
    df: pd.DataFrame,
    cohort: str,
    cause_col: str = "cause",
    cause_map: Optional[Dict] = None,
    covars: Sequence[str] = ("age", "sex_female"),
    t: str = "t",
    e: str = "e",
    cluster_col: Optional[str] = None,
    min_cause_events: int = 40,
    axes: Optional[Sequence[str]] = None,
    n_folds: int = 5,
    n_boot: int = 0,
    seed: int = 51231,
) -> pd.DataFrame:
    """Strictly nested full-cohort Lunn-McNeil competing-risks decomposition.

    Every cause stratum `c in {1, ..., C}` has its own baseline hazard `h_0c(t)`
    and cause-specific demographic covariate slopes (`M_0`). Evaluates:
      - "When (all-cause timing)": `M_W_mag vs M_0` (1 df) and `M_W_full vs M_W_mag` (`k-1` df)
      - "How (cause heterogeneity)": `M_H_mag vs M_W_mag` (`C-1` df; also recording
        conditional `M_H_mag_W_comp vs M_W_full`) and `M_H_full vs M_H_mag_W_comp`
        (`(C-1)*(k-1)` df)
    Reports raw chi2 share, df-adjusted excess share `max(chi2 - df, 0)`,
    5-fold grouped out-of-fold partial log-likelihood increments (`oof_delta_ll`),
    optional cluster-bootstrap 95% CIs, and convergence diagnostics in `.attrs['diagnostics']`.
    """
    d = df.copy()
    if "resolv_reviewable" in d.columns:
        d = d[d["resolv_reviewable"].astype(bool)].copy()

    if axes is None:
        d_supp, supp_axes, _ = prepare_supported_axes(d)
        use_axes = tuple(supp_axes) if len(supp_axes) >= 2 else tuple(AXES)
        if len(supp_axes) >= 2:
            d = d_supp
    else:
        use_axes = tuple(axes)

    ax_cols = [f"resolv_delta_{a}" for a in use_axes]
    d = d.dropna(subset=[t, e, "resolv_delta_age", *ax_cols, *covars]).copy()
    d = d[d[t] > 0].copy()

    mapped = d[cause_col].map(cause_map) if cause_map is not None else d[cause_col]
    d["cg"] = pd.Series(mapped, index=d.index, dtype=object).where(d[e] == 1, "__censored__")
    vc = d.loc[d[e] == 1, "cg"].dropna().value_counts()
    qualifying_causes = sorted(vc[vc >= min_cause_events].index.tolist())
    if len(qualifying_causes) < 2:
        raise ValueError(f"{cohort}: fewer than 2 causes with >= {min_cause_events} events.")

    elig = d[(d[e] == 0) | d["cg"].isin(qualifying_causes)].copy().reset_index(drop=True)
    comp = composition_coordinates(elig, axes=use_axes)
    keep_comp = list(comp.columns[:-1])
    elig = elig.join(comp)
    dage_sd = float(elig["resolv_delta_age"].std(ddof=0))
    if not np.isfinite(dage_sd) or dage_sd <= 0.0:
        raise ValueError(f"{cohort}: resolv_delta_age has zero variance.")
    elig["dage_z"] = (elig["resolv_delta_age"] - elig["resolv_delta_age"].mean()) / dage_sd

    cov_model = []
    for c_ in covars:
        if elig[c_].nunique() <= 1:
            continue
        if c_ == "age":
            elig["_age10_l2"] = (elig["age"].to_numpy(float) - 55.0) / 10.0
            cov_model.append("_age10_l2")
        else:
            cov_model.append(c_)

    folds = _assign_folds(elig, e, "cg", cluster_col, n_folds, seed) if n_folds and n_folds >= 2 else None
    res = _l2_core_stats(elig, qualifying_causes, keep_comp, cov_model, t, e, folds)

    k_ax = len(use_axes)
    C = len(qualifying_causes)
    df_when_mag = 1
    df_when_comp = k_ax - 1
    df_how_mag = C - 1
    df_how_comp = (C - 1) * (k_ax - 1)

    ex_when_mag = max(0.0, res["when_mag"] - df_when_mag)
    ex_when_comp = max(0.0, res["when_comp"] - df_when_comp)
    ex_how_mag = max(0.0, res["how_mag"] - df_how_mag)
    ex_how_comp = max(0.0, res["how_comp"] - df_how_comp)

    boot_raw = {"when_comp": [], "how_comp": []}
    boot_exc = {"when_comp": [], "how_comp": []}
    n_boot_req = int(max(n_boot, 0))
    n_boot_valid = 0
    n_boot_nonconverged = 0

    if n_boot_req > 0:
        if cluster_col and cluster_col in elig.columns:
            cl_ids = elig[cluster_col].astype(str)
        elif {"cycle", "strata", "psu"}.issubset(elig.columns):
            cl_ids = elig["cycle"].astype(str) + "|" + elig["strata"].astype(str) + "|" + elig["psu"].astype(str)
        else:
            cl_ids = pd.Series(np.arange(len(elig)), index=elig.index)
        groups = [idx.to_numpy() for _, idx in elig.groupby(cl_ids, sort=False).groups.items()]
        rng = np.random.default_rng(seed + 17)
        for _ in range(n_boot_req):
            pick = rng.integers(0, len(groups), size=len(groups))
            ix = np.concatenate([groups[j] for j in pick])
            sub = elig.iloc[ix].reset_index(drop=True)
            sd_b = float(sub["resolv_delta_age"].std(ddof=0))
            if not np.isfinite(sd_b) or sd_b <= 0.0:
                n_boot_nonconverged += 1
                continue
            c_b = composition_coordinates(sub, axes=use_axes)
            for col in keep_comp:
                sub[col] = c_b[col]
            sub["dage_z"] = (sub["resolv_delta_age"] - sub["resolv_delta_age"].mean()) / sd_b
            rb = _l2_core_stats(sub, qualifying_causes, keep_comp, cov_model, t, e, folds=None)
            if not rb["converged"]:
                n_boot_nonconverged += 1
                continue
            n_boot_valid += 1
            w_tot = rb["when_mag"] + rb["when_comp"]
            h_tot = rb["how_mag"] + rb["how_comp"]
            boot_raw["when_comp"].append(rb["when_comp"] / w_tot if w_tot > 0 else np.nan)
            boot_raw["how_comp"].append(rb["how_comp"] / h_tot if h_tot > 0 else np.nan)
            ewm = max(0.0, rb["when_mag"] - df_when_mag)
            ewc = max(0.0, rb["when_comp"] - df_when_comp)
            ehm = max(0.0, rb["how_mag"] - df_how_mag)
            ehc = max(0.0, rb["how_comp"] - df_how_comp)
            boot_exc["when_comp"].append(ewc / (ewm + ewc) if (ewm + ewc) > 0 else np.nan)
            boot_exc["how_comp"].append(ehc / (ehm + ehc) if (ehm + ehc) > 0 else np.nan)

    def _ci(arr: List[float], complement: bool = False) -> Tuple[float, float]:
        if not arr:
            return np.nan, np.nan
        vals = np.asarray(arr, float)
        vals = vals[np.isfinite(vals)]
        if not len(vals):
            return np.nan, np.nan
        if complement:
            vals = 1.0 - vals
        return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))

    n_total = len(elig)
    n_dec = int(elig[e].sum())
    conv_flag = bool(res["converged"])
    rows = [
        dict(
            cohort=cohort,
            question="When (all-cause timing)",
            term="Magnitude (ΔAge)",
            chi2=res["when_mag"],
            df=df_when_mag,
            p=float(stats.chi2.sf(res["when_mag"], df_when_mag)),
            chi2_per_df=res["when_mag"] / df_when_mag,
            excess_chi2=ex_when_mag,
            share_raw=res["when_mag"] / (res["when_mag"] + res["when_comp"]) if (res["when_mag"] + res["when_comp"]) > 0 else np.nan,
            share_excess=ex_when_mag / (ex_when_mag + ex_when_comp) if (ex_when_mag + ex_when_comp) > 0 else np.nan,
            share_raw_ci95_low=_ci(boot_raw["when_comp"], complement=True)[0],
            share_raw_ci95_high=_ci(boot_raw["when_comp"], complement=True)[1],
            share_excess_ci95_low=_ci(boot_exc["when_comp"], complement=True)[0],
            share_excess_ci95_high=_ci(boot_exc["when_comp"], complement=True)[1],
            oof_delta_ll=res["oof_when_mag"],
            n=n_total,
            n_decedents=n_dec,
            causes=C,
            n_axes=k_ax,
            converged=conv_flag,
            n_boot_requested=n_boot_req,
            n_boot_valid=n_boot_valid,
        ),
        dict(
            cohort=cohort,
            question="When (all-cause timing)",
            term="Composition | ΔAge",
            chi2=res["when_comp"],
            df=df_when_comp,
            p=float(stats.chi2.sf(res["when_comp"], df_when_comp)),
            chi2_per_df=res["when_comp"] / df_when_comp,
            excess_chi2=ex_when_comp,
            share_raw=res["when_comp"] / (res["when_mag"] + res["when_comp"]) if (res["when_mag"] + res["when_comp"]) > 0 else np.nan,
            share_excess=ex_when_comp / (ex_when_mag + ex_when_comp) if (ex_when_mag + ex_when_comp) > 0 else np.nan,
            share_raw_ci95_low=_ci(boot_raw["when_comp"], complement=False)[0],
            share_raw_ci95_high=_ci(boot_raw["when_comp"], complement=False)[1],
            share_excess_ci95_low=_ci(boot_exc["when_comp"], complement=False)[0],
            share_excess_ci95_high=_ci(boot_exc["when_comp"], complement=False)[1],
            oof_delta_ll=res["oof_when_comp"],
            n=n_total,
            n_decedents=n_dec,
            causes=C,
            n_axes=k_ax,
            converged=conv_flag,
            n_boot_requested=n_boot_req,
            n_boot_valid=n_boot_valid,
        ),
        dict(
            cohort=cohort,
            question="How (cause heterogeneity)",
            term="Magnitude (ΔAge)",
            chi2=res["how_mag"],
            df=df_how_mag,
            p=float(stats.chi2.sf(res["how_mag"], df_how_mag)),
            chi2_per_df=res["how_mag"] / df_how_mag,
            excess_chi2=ex_how_mag,
            share_raw=res["how_mag"] / (res["how_mag"] + res["how_comp"]) if (res["how_mag"] + res["how_comp"]) > 0 else np.nan,
            share_excess=ex_how_mag / (ex_how_mag + ex_how_comp) if (ex_how_mag + ex_how_comp) > 0 else np.nan,
            share_raw_ci95_low=_ci(boot_raw["how_comp"], complement=True)[0],
            share_raw_ci95_high=_ci(boot_raw["how_comp"], complement=True)[1],
            share_excess_ci95_low=_ci(boot_exc["how_comp"], complement=True)[0],
            share_excess_ci95_high=_ci(boot_exc["how_comp"], complement=True)[1],
            oof_delta_ll=res["oof_how_mag"],
            n=n_total,
            n_decedents=n_dec,
            causes=C,
            n_axes=k_ax,
            converged=conv_flag,
            n_boot_requested=n_boot_req,
            n_boot_valid=n_boot_valid,
        ),
        dict(
            cohort=cohort,
            question="How (cause heterogeneity)",
            term="Composition | ΔAge",
            chi2=res["how_comp"],
            df=df_how_comp,
            p=float(stats.chi2.sf(res["how_comp"], df_how_comp)),
            chi2_per_df=res["how_comp"] / df_how_comp,
            excess_chi2=ex_how_comp,
            share_raw=res["how_comp"] / (res["how_mag"] + res["how_comp"]) if (res["how_mag"] + res["how_comp"]) > 0 else np.nan,
            share_excess=ex_how_comp / (ex_how_mag + ex_how_comp) if (ex_how_mag + ex_how_comp) > 0 else np.nan,
            share_raw_ci95_low=_ci(boot_raw["how_comp"], complement=False)[0],
            share_raw_ci95_high=_ci(boot_raw["how_comp"], complement=False)[1],
            share_excess_ci95_low=_ci(boot_exc["how_comp"], complement=False)[0],
            share_excess_ci95_high=_ci(boot_exc["how_comp"], complement=False)[1],
            oof_delta_ll=res["oof_how_comp"],
            n=n_total,
            n_decedents=n_dec,
            causes=C,
            n_axes=k_ax,
            converged=conv_flag,
            n_boot_requested=n_boot_req,
            n_boot_valid=n_boot_valid,
        ),
    ]
    out_df = pd.DataFrame(rows)
    out_df.attrs["diagnostics"] = dict(
        converged=conv_flag,
        model_status=res["model_status"],
        max_grad_norm=res["max_grad_norm"],
        how_mag_conditional_on_shared_comp_chi2=res["how_mag_cond"],
        n_boot_requested=n_boot_req,
        n_boot_valid=n_boot_valid,
        n_boot_nonconverged=n_boot_nonconverged,
        qualifying_causes=qualifying_causes,
        axes=list(use_axes),
    )
    return out_df


def double_dissociation_decedent_mnlogit(
    df: pd.DataFrame,
    cohort: str,
    cause_col: str = "cause",
    cause_map: Optional[Dict] = None,
    covars: Sequence[str] = ("age", "sex_female"),
    t: str = "t",
    e: str = "e",
    min_cause_events: int = 40,
    axes: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Decedent-only multinomial sensitivity analysis of cause composition."""
    import statsmodels.api as sm

    d = df.copy()
    if "resolv_reviewable" in d.columns:
        d = d[d["resolv_reviewable"].astype(bool)].copy()
    if axes is None:
        d_supp, supp_axes, _ = prepare_supported_axes(d)
        use_axes = tuple(supp_axes) if len(supp_axes) >= 2 else tuple(AXES)
        if len(supp_axes) >= 2:
            d = d_supp
    else:
        use_axes = tuple(axes)

    ax_cols = [f"resolv_delta_{a}" for a in use_axes]
    d = d.dropna(subset=[t, e, "resolv_delta_age", *ax_cols, *covars]).copy()
    d = d[d[t] > 0].copy()

    comp = composition_coordinates(d, axes=use_axes)
    keep_comp = list(comp.columns[:-1])
    d = d.join(comp)
    d["dage_z"] = (d["resolv_delta_age"] - d["resolv_delta_age"].mean()) / d["resolv_delta_age"].std(ddof=0)

    rows = []
    base, _ = _cox(d, list(covars), t, e)
    mag, _ = _cox(d, ["dage_z", *covars], t, e)
    cmp_, _ = _cox(d, ["dage_z", *keep_comp, *covars], t, e)
    for label, f, r in [("Magnitude (ΔAge)", mag, base), ("Composition | ΔAge", cmp_, mag)]:
        s, k, p = _lr(f, r)
        rows.append(
            dict(
                cohort=cohort,
                question="When (all-cause timing)",
                term=label,
                chi2=s,
                df=k,
                p=p,
                chi2_per_df=s / k,
                excess_chi2=max(0.0, s - k),
                n_decedents=np.nan,
                causes=np.nan,
                converged=True,
            )
        )

    dec = d[(d[e] == 1) & d[cause_col].notna()].copy()
    dec["cg"] = dec[cause_col].map(cause_map) if cause_map else dec[cause_col]
    dec = dec[dec["cg"].notna()].copy()
    vc = dec["cg"].value_counts()
    qual = vc[vc >= min_cause_events].index
    if len(qual) < 2:
        raise ValueError(f"{cohort}: fewer than 2 decedent causes with >= {min_cause_events} events.")
    dec = dec[dec["cg"].isin(qual)].copy()
    y = pd.Categorical(dec["cg"]).codes

    def mnl(cols):
        X = sm.add_constant(dec[list(cols)].astype(float), has_constant="add")
        return sm.MNLogit(y, X).fit(disp=False, maxiter=500, method="bfgs")

    m0 = mnl(covars)
    m1 = mnl(["dage_z", *covars])
    m2 = mnl(["dage_z", *keep_comp, *covars])
    conv_mnl = bool(
        getattr(m0, "mle_retvals", {}).get("converged", True)
        and getattr(m1, "mle_retvals", {}).get("converged", True)
        and getattr(m2, "mle_retvals", {}).get("converged", True)
    )
    for label, f, r in [("Magnitude (ΔAge)", m1, m0), ("Composition | ΔAge", m2, m1)]:
        s = max(0.0, float(2.0 * (f.llf - r.llf)))
        k = int(f.params.size - r.params.size)
        rows.append(
            dict(
                cohort=cohort,
                question="What (cause among decedents, sensitivity)",
                term=label,
                chi2=s,
                df=k,
                p=float(stats.chi2.sf(s, k)),
                chi2_per_df=s / k,
                excess_chi2=max(0.0, s - k),
                n_decedents=len(dec),
                causes=int(len(qual)),
                converged=conv_mnl,
            )
        )
    return pd.DataFrame(rows)


double_dissociation = double_dissociation_time_to_event


# ---------------------------------------------------------------------------
# Multisystem breadth at equal age acceleration (L3)
# ---------------------------------------------------------------------------
def test_breadth(
    df: pd.DataFrame,
    cohort: str,
    breadth_col: str = "E_n_eff",
    covars: Sequence[str] = ("age", "sex_female"),
    t: str = "t",
    e: str = "e",
    w: Optional[str] = None,
    cluster_col: Optional[str] = None,
    binary_outcomes: Sequence[str] = (),
) -> pd.DataFrame:
    """Test breadth main effect and ΔAge x breadth interaction at equal ΔAge."""
    import statsmodels.api as sm

    d = df.copy()
    d["breadth_z"] = (d[breadth_col] - d[breadth_col].mean()) / d[breadth_col].std(ddof=0)
    d["dage_z"] = (d["resolv_delta_age"] - d["resolv_delta_age"].mean()) / d["resolv_delta_age"].std(ddof=0)
    d["dage_x_breadth"] = d["dage_z"] * d["breadth_z"]
    use_cl = cluster_col if (cluster_col and cluster_col in d.columns) else None
    rows = []
    if t in d.columns and e in d.columns:
        c1, used = _cox(d, ["dage_z", "breadth_z", *covars], t, e, w=w, cluster_col=use_cl)
        c2, _ = _cox(d, ["dage_z", "breadth_z", "dage_x_breadth", *covars], t, e, w=w, cluster_col=use_cl)
        for term, c in [("breadth_z", c1), ("dage_x_breadth", c2)]:
            s = c.summary.loc[term]
            rows.append(
                dict(
                    cohort=cohort,
                    outcome="All-cause mortality",
                    term=term,
                    n=len(used),
                    events=int(used[e].sum()),
                    estimate=float(np.exp(s["coef"])),
                    low=float(np.exp(s["coef lower 95%"])),
                    high=float(np.exp(s["coef upper 95%"])),
                    p=float(s["p"]),
                    scale="HR per SD",
                )
            )
    for out in binary_outcomes:
        req_cols = [out, "dage_z", "breadth_z", *covars] + ([use_cl] if use_cl else [])
        sub = d.dropna(subset=list(dict.fromkeys(req_cols)))
        X = sm.add_constant(sub[["dage_z", "breadth_z", *covars]].astype(float))
        if use_cl and sub[use_cl].nunique() >= 2:
            f = sm.GLM(sub[out].astype(float), X, family=sm.families.Binomial()).fit(
                cov_type="cluster", cov_kwds={"groups": sub[use_cl].to_numpy()}
            )
        else:
            f = sm.GLM(sub[out].astype(float), X, family=sm.families.Binomial()).fit(cov_type="HC1")
        ci = f.conf_int().loc["breadth_z"]
        rows.append(
            dict(
                cohort=cohort,
                outcome=out,
                term="breadth_z",
                n=len(sub),
                events=int(sub[out].sum()),
                estimate=float(np.exp(f.params["breadth_z"])),
                low=float(np.exp(ci[0])),
                high=float(np.exp(ci[1])),
                p=float(f.pvalues["breadth_z"]),
                scale="OR per SD",
            )
        )
    return pd.DataFrame(rows)


def matched_breadth_contrast(
    df: pd.DataFrame,
    breadth_col: str = "E_n_eff",
    bins: int = 10,
    t: str = "t",
    e: str = "e",
    cluster_col: Optional[str] = None,
) -> Dict[str, float]:
    """Stratified matched breadth contrast controlling within-stratum residual ΔAge."""
    req = [t, e, "resolv_delta_age", breadth_col, "age", "sex_female"]
    use_cl = cluster_col if (cluster_col and cluster_col in df.columns) else None
    if use_cl:
        req.append(use_cl)
    d = df.dropna(subset=list(dict.fromkeys(req))).copy()
    d = d[d[t] > 0].copy()
    d["dage_bin"] = pd.qcut(d["resolv_delta_age"], bins, labels=False, duplicates="drop")
    d["age_bin"] = (d["age"] // 5).astype(int)
    d["stratum"] = d["dage_bin"].astype(str) + "|" + d["sex_female"].astype(int).astype(str) + "|" + d["age_bin"].astype(str)
    d["tert"] = d.groupby("dage_bin")[breadth_col].transform(
        lambda s: pd.qcut(s.rank(method="first"), 3, labels=False)
    )
    d = d[d["tert"].isin([0, 2])].copy()
    d["broad"] = (d["tert"] == 2).astype(float)
    d["strat_id"] = pd.factorize(d["stratum"])[0]

    c_unadj, used = _cox(d, ["broad"], t, e, strata="strat_id", cluster_col=use_cl)
    c_adj, _ = _cox(d, ["broad", "resolv_delta_age"], t, e, strata="strat_id", cluster_col=use_cl)
    su = c_unadj.summary.loc["broad"]
    sa = c_adj.summary.loc["broad"]
    return dict(
        n=len(used),
        events=int(used[e].sum()),
        hr_broad_vs_focal=float(np.exp(sa["coef"])),
        low=float(np.exp(sa["coef lower 95%"])),
        high=float(np.exp(sa["coef upper 95%"])),
        p=float(sa["p"]),
        hr_broad_vs_focal_unadjusted=float(np.exp(su["coef"])),
        low_unadjusted=float(np.exp(su["coef lower 95%"])),
        high_unadjusted=float(np.exp(su["coef upper 95%"])),
        p_unadjusted=float(su["p"]),
        mean_dage_broad=float(d.loc[d["broad"] == 1, "resolv_delta_age"].mean()),
        mean_dage_focal=float(d.loc[d["broad"] == 0, "resolv_delta_age"].mean()),
    )
