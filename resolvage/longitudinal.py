"""Intersection-locked trajectories with a profiled random-slope REML fit."""

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .specs import DEFAULT_ASSAY_CVS, harmonize_physiological_identities


def fitted_random_slopes(cat, id_col):
    groups = []
    for length, frame in cat.groupby(cat.groupby(id_col)[id_col].transform("size"), sort=True):
        at = frame.copy()
        y = at.delta_age.to_numpy().reshape(-1, length)
        time = at.time.to_numpy().reshape(-1, length)
        ones = np.ones_like(time)
        z = np.stack([ones, time], axis=-1)
        design = np.stack(
            [
                ones,
                time,
                at.age_c.to_numpy().reshape(-1, length),
                at.sex_female.to_numpy().reshape(-1, length),
            ],
            axis=-1,
        )
        groups.append((y, z, design, at[id_col].to_numpy().reshape(-1, length)[:, 0]))
    n = len(cat)
    eye = {z.shape[1]: np.eye(z.shape[1]) for _, z, _, _ in groups}

    def profile(theta, details=False):
        L = np.array([[np.exp(theta[0]), 0.0], [theta[1], np.exp(theta[2])]])
        G = L @ L.T
        sigma2 = np.exp(2 * theta[3])
        nll = 0.0
        fixed, xy = np.zeros((4, 4)), np.zeros(4)
        stacks = []
        for y, z, x, ids in groups:
            V = z @ G @ z.transpose(0, 2, 1) + sigma2 * eye[z.shape[1]]
            inv = np.linalg.inv(V)
            vx = inv @ x
            vy = (inv @ y[..., None])[..., 0]
            fixed += (x.transpose(0, 2, 1) @ vx).sum(axis=0)
            xy += np.einsum("nki,nk->i", x, vy)
            nll += np.linalg.slogdet(V)[1].sum() + np.sum(y * vy)
            stacks.append((z, x, vy, vx, ids))
        beta = np.linalg.solve(fixed, xy)
        nll += np.linalg.slogdet(fixed)[1] - xy @ beta
        if not details:
            return 0.5 * nll / n
        pred = {}
        for z, x, vy, vx, ids in stacks:
            q = vy - (vx @ beta)
            posterior = np.einsum("nki,nk->ni", z, q) @ G
            pred.update(zip(ids, beta[1] + posterior[:, 1], strict=True))
        return pred, G, sigma2, beta

    sx = cat.delta_age.std(ddof=0)
    init = [np.log(max(0.5, sx * 0.8)), 0.0, np.log(0.2), np.log(max(0.5, sx * 0.3))]
    boundaries = [(-7.0, 5.0), (-30.0, 30.0), (-9.0, 3.0), (-7.0, 5.0)]
    opt = minimize(profile, init, method="L-BFGS-B", bounds=boundaries, options={"ftol": 1e-12, "maxiter": 250})
    if not opt.success:
        opt = minimize(profile, opt.x, method="Powell", bounds=boundaries, options={"ftol": 1e-10, "maxiter": 200})
    if not opt.success:
        return {}, dict(status="REML unavailable", converged=False, message=str(opt.message))
    pred, G, resid, beta = profile(opt.x, True)
    eps = float(np.linalg.eigvalsh(G).min())
    status = "REML near covariance boundary" if eps < 1e-4 else "Converged profiled REML"
    return pred, dict(
        status=status,
        converged=bool(eps >= 1e-4),
        objective=float(opt.fun),
        intercept_variance=float(G[0, 0]),
        slope_variance=float(G[1, 1]),
        intercept_slope_covariance=float(G[0, 1]),
        residual_variance=float(resid),
        fixed_slope=float(beta[1]),
        min_eigenvalue=eps,
    )


def multiwave(engine, frame, id_col, time_col, min_waves):
    cols = [id_col, time_col, "age", "sex_female"]
    w = frame.dropna(subset=cols).drop_duplicates([id_col, time_col]).sort_values([id_col, time_col]).reset_index(drop=True)
    markers = engine._transform_biomarkers(w)
    valid = np.ones(len(w), dtype=bool)
    for indices in w.groupby(id_col, sort=False).indices.values():
        if len(indices) < min_waves or w[time_col].iloc[indices[-1]] - w[time_col].iloc[indices[0]] <= 0.25:
            valid[indices] = False
            continue
        common = np.isfinite(markers[indices]).all(axis=0)
        if not common.any():
            valid[indices] = False
        markers[indices[:, None], np.flatnonzero(~common)] = np.nan
    cat = w.loc[valid, cols].copy()
    result_cols = [
        id_col,
        "n_waves",
        "dt_span_years",
        "shared_biomarker_count",
        "shared_ici",
        "delta_age_baseline",
        "pace_ols_yr_per_yr",
        "pace_lme_blup_yr_per_yr",
    ]
    if cat.empty:
        empty = pd.DataFrame(columns=result_cols)
        empty.attrs["fit"] = dict(status="No eligible multiwave trajectories", converged=False)
        return empty
    score = engine.score_arrays(markers[valid], cat.age.to_numpy(), cat.sex_female.to_numpy())
    cat["delta_age"] = score["resolv_delta_age"]
    cat["ici"] = score["resolv_ici"]
    cat["marks"] = score["resolv_observed_count"]
    grp = cat.groupby(id_col, sort=False)
    cat["time"] = cat[time_col] - grp[time_col].transform("first")
    cat["age_c"] = (grp.age.transform("first") - 60.0) / 10
    observed = []
    for pid, g in grp:
        t, z = g.time.to_numpy(), g.delta_age.to_numpy()
        b = ((t - t.mean()) @ (z - z.mean())) / ((t - t.mean()) @ (t - t.mean()))
        observed.append(
            {
                id_col: pid,
                "n_waves": len(g),
                "dt_span_years": t.max(),
                "shared_biomarker_count": g.marks.iat[0],
                "shared_ici": g.ici.iat[0],
                "delta_age_baseline": z[0],
                "pace_ols_yr_per_yr": b,
            }
        )
    out = pd.DataFrame(observed)
    empirical, info = fitted_random_slopes(cat, id_col)
    out["pace_lme_blup_yr_per_yr"] = out[id_col].map(empirical)
    out.attrs["fit"] = info
    return out[result_cols]


class LongitudinalMixin:
    def estimate_technical_error_variance(
        self,
        df_reference: pd.DataFrame,
        panel_biomarkers: Sequence[str],
        assay_cvs: Optional[Dict[str, float]] = None,
        n_mc_repeats: int = 16,
        seed: int = 202611,
    ) -> float:
        """Estimate panel-specific measurement-error variance in squared years.

        Multiplicative assay perturbations use the supplied coefficients of variation.
        With fewer than 20 complete reference observations or an empty assay list,
        a conservative fallback variance of 0.75 squared years is returned.
        """
        cvs = DEFAULT_ASSAY_CVS if assay_cvs is None else assay_cvs
        cols = [c for c in panel_biomarkers if c in self.feature_names and c in df_reference.columns]
        if not cols or "age" not in df_reference.columns or "sex_female" not in df_reference.columns:
            return 0.75
        sub = df_reference[["age", "sex_female", *cols]].copy()
        sub["age"] = pd.to_numeric(sub["age"], errors="coerce")
        sub["sex_female"] = pd.to_numeric(sub["sex_female"], errors="coerce")
        for c in cols:
            sub[c] = pd.to_numeric(sub[c], errors="coerce")
        sub = sub.dropna().loc[lambda d: d["sex_female"].isin([0.0, 1.0])].head(1000).reset_index(drop=True)
        if len(sub) < 20:
            return 0.75
        base_da = self.predict(
            sub[["age", "sex_female", *cols]],
            horizons_years=(),
            uncertainty_mode="exact_second_moment",
        )["resolv_delta_age"].to_numpy()
        ok = np.isfinite(base_da)
        if int(ok.sum()) < 20:
            return 0.75
        sub = sub.loc[ok].reset_index(drop=True)
        base_da = base_da[ok]
        rng = np.random.default_rng(seed)
        diffs = []
        for _ in range(n_mc_repeats):
            noisy = sub[["age", "sex_female", *cols]].copy()
            for c in cols:
                cv = float(cvs.get(c, 0.05))
                noisy[c] = noisy[c] * np.exp(rng.normal(0.0, cv, size=len(noisy)) - 0.5 * (cv ** 2))
            noisy_da = self.predict(
                noisy,
                horizons_years=(),
                uncertainty_mode="exact_second_moment",
            )["resolv_delta_age"].to_numpy()
            pair_ok = np.isfinite(noisy_da)
            if pair_ok.any():
                diffs.append(noisy_da[pair_ok] - base_da[pair_ok])
        if not diffs:
            return 0.75
        val = float(np.var(np.concatenate(diffs)))
        return val if np.isfinite(val) and val > 0.0 else 0.75

    def compute_longitudinal_pace(
        self,
        df_wave0: pd.DataFrame,
        df_wave1: pd.DataFrame,
        id_col: str = "sid",
        time_col: str = "calendar",
        assay_cvs: Optional[Dict[str, float]] = None,
    ) -> pd.DataFrame:
        """Estimate two-visit change using each person's shared assay panel.

        Raw change is accompanied by assay-CV empirical-Bayes and Blomqvist
        adjustments when at least two valid paired observations are available.
        Pace is change in age acceleration per calendar year.
        """
        w0 = harmonize_physiological_identities(df_wave0).set_index(id_col)
        w1 = harmonize_physiological_identities(df_wave1).set_index(id_col)
        shared_ids = w0.index.intersection(w1.index)
        w0 = w0.loc[shared_ids].copy()
        w1 = w1.loc[shared_ids].copy()

        out_cols = [
            id_col,
            "dt_years",
            "shared_biomarker_count",
            "shared_ici",
            "shared_reviewable",
            "delta_age_wave0",
            "delta_age_wave1",
            "pace_raw_yr_per_yr",
            "pace_eb_yr_per_yr",
            "pace_blomqvist_yr_per_yr",
            "sigma2_tech_yr2",
            "r_technical",
            "eb_shrinkage_lambda",
        ]
        if len(shared_ids) == 0:
            empty = pd.DataFrame(columns=out_cols)
            empty.attrs["diagnostics"] = dict(
                n_shared_ids=0,
                n_valid_pairs=0,
                modal_panel=[],
                shrinkage_estimated=False,
            )
            return empty

        Y0 = self._transform_biomarkers(w0)
        Y1 = self._transform_biomarkers(w1)
        both_obs = (~np.isnan(Y0)) & (~np.isnan(Y1))
        shared_counts = both_obs.sum(axis=1)

        w0_int = w0[["age", "sex_female"]].copy()
        w1_int = w1[["age", "sex_female"]].copy()
        for j, fname in enumerate(self.feature_names):
            c0 = pd.to_numeric(w0.get(fname, np.nan), errors="coerce")
            c1 = pd.to_numeric(w1.get(fname, np.nan), errors="coerce")
            keep_j = both_obs[:, j]
            w0_int[fname] = np.where(keep_j, c0, np.nan)
            w1_int[fname] = np.where(keep_j, c1, np.nan)

        p0 = self.predict(w0_int, horizons_years=(), uncertainty_mode="exact_second_moment")
        p1 = self.predict(w1_int, horizons_years=(), uncertainty_mode="exact_second_moment")

        dt = pd.to_numeric(w1[time_col], errors="coerce") - pd.to_numeric(w0[time_col], errors="coerce")
        raw_change = p1["resolv_delta_age"] - p0["resolv_delta_age"]
        valid = dt.gt(0.25) & raw_change.notna() & p0["resolv_delta_age"].notna()
        n_valid = int(valid.sum())

        obs_pool = both_obs[valid.to_numpy()] if n_valid > 0 else both_obs[shared_counts > 0]
        modal_cols = [self.feature_names[j] for j in range(self.P) if len(obs_pool) and obs_pool[:, j].mean() >= 0.5]
        if not modal_cols and len(obs_pool):
            bits = 1 << np.arange(self.P, dtype=np.int64)
            codes = obs_pool.astype(np.int64) @ bits
            nz = codes[codes > 0]
            if len(nz):
                vals, cnts = np.unique(nz, return_counts=True)
                top_code = int(vals[int(np.argmax(cnts))])
                modal_cols = [self.feature_names[j] for j in range(self.P) if top_code & (1 << j)]

        sigma2_tech = self.estimate_technical_error_variance(w0.reset_index(), modal_cols, assay_cvs=assay_cvs)

        var_base_raw = float(p0.loc[valid, "resolv_delta_age"].var(ddof=1)) if n_valid >= 2 else np.nan
        var_diff_raw = float(raw_change.loc[valid].var(ddof=1)) if n_valid >= 2 else np.nan
        can_shrink = bool(n_valid >= 2 and np.isfinite(var_base_raw) and np.isfinite(var_diff_raw))

        out = pd.DataFrame(index=shared_ids)
        out["dt_years"] = dt
        out["shared_biomarker_count"] = shared_counts
        out["shared_ici"] = p0["resolv_ici"]
        out["shared_reviewable"] = (p0["resolv_reviewable"].fillna(False) & p1["resolv_reviewable"].fillna(False)).astype(bool)
        out["delta_age_wave0"] = p0["resolv_delta_age"]
        out["delta_age_wave1"] = p1["resolv_delta_age"]
        out["pace_raw_yr_per_yr"] = (raw_change / dt).where(valid)

        if can_shrink:
            var_base = max(var_base_raw, 1e-6)
            var_diff = max(var_diff_raw, 1e-6)
            r_tech = float(np.clip(1.0 - sigma2_tech / var_base, 0.50, 0.995))
            lam_eb = float(np.clip(1.0 - 2.0 * sigma2_tech / var_diff, 0.10, 0.995))
            age_bands = pd.cut(pd.to_numeric(w0["age"], errors="coerce"), [18, 40, 50, 60, 70, 80, 120], right=False)
            age_mean_change = raw_change.where(valid).groupby(age_bands, observed=True).transform("mean")
            age_mean_change = age_mean_change.fillna(float(raw_change.loc[valid].mean()))
            out["pace_eb_yr_per_yr"] = ((age_mean_change + lam_eb * (raw_change - age_mean_change)) / dt).where(valid)
            out["pace_blomqvist_yr_per_yr"] = (
                out["pace_raw_yr_per_yr"]
                + (1.0 - r_tech) * (p0["resolv_delta_age"] - float(p0.loc[valid, "resolv_delta_age"].mean())) / dt
            ).where(valid)
        else:
            r_tech = np.nan
            lam_eb = np.nan
            out["pace_eb_yr_per_yr"] = np.nan
            out["pace_blomqvist_yr_per_yr"] = np.nan

        out["sigma2_tech_yr2"] = sigma2_tech
        out["r_technical"] = r_tech
        out["eb_shrinkage_lambda"] = lam_eb
        res = out.reset_index()[out_cols]
        res.attrs["diagnostics"] = dict(
            n_shared_ids=int(len(shared_ids)),
            n_valid_pairs=n_valid,
            modal_panel=modal_cols,
            shrinkage_estimated=can_shrink,
        )
        return res
