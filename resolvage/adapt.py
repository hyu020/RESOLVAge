"""Patient-specific assay selection and cluster-aware stopping calibration.

Conditional Student-t sampling estimates disagreement with a complete-panel
decision. Fixed-sequence Learn-then-Test selects a stopping threshold from
held-out calibration data. Calibration applies strictly to the evaluated policy,
starting panel, decision target and sampling configuration; performance in a
new population requires separate evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.stats import beta, binom, chi2, norm, qmc, t as student_t

from .engine import BITS, FEATURES, FULL, folded, hazard_integral, transforms
from .model_integrity import MODEL_SHA256

FEAT_INDEX: Dict[str, int] = {name: j for j, name in enumerate(FEATURES)}

SINGLE_ANALYTES: Dict[str, Tuple[str, ...]] = {m: (m,) for m in FEATURES}
CLINICAL_UNITS: Dict[str, Tuple[str, ...]] = {
    "CBC-6": ("wbc", "lymph_pct", "rdw_cv", "mcv", "hemoglobin", "platelets"),
    "Vitals": ("sbp", "bmi", "whtr"),
    "Basic chemistry": ("albumin", "creatinine", "glucose", "alp"),
    "Lipids": ("hdl", "triglycerides"),
    "hsCRP": ("crp",),
}
DEFAULT_UNIT_COST: Dict[str, float] = {"Vitals": 0.1}
START_CBC6: Tuple[str, ...] = ("wbc", "lymph_pct", "rdw_cv", "mcv", "hemoglobin", "platelets")
START_TRIAGE: Tuple[str, ...] = (*START_CBC6, "sbp", "bmi", "whtr")


def _code(names: Sequence[str]) -> int:
    return int(sum(int(BITS[FEAT_INDEX[m]]) for m in names))


def _members(code: int) -> np.ndarray:
    return np.flatnonzero(np.asarray(code & BITS, dtype=bool))


CBC6_CODE: int = _code(START_CBC6)
TRIAGE_CODE: int = _code(START_TRIAGE)

# Locked NHANES III 25-cluster (n = 3,430 complete panels) Learn-then-Test
# stopping thresholds (alpha = 0.05, delta = 0.05, n_draws = 256, seed = 51231, student_t = True).
CALIBRATED_POLICIES: Dict[Tuple[str, str, str, str], float] = {
    ("triage", "single", "binary", "decision"): 0.210,
    ("triage", "single", "binary", "mse"): 0.210,
    ("triage", "single", "binary", "schur"): 0.200,
    ("triage", "single", "binary", "random"): 0.215,
    ("triage", "single", "three_class", "decision"): 0.060,
    ("triage", "single", "three_class", "mse"): 0.060,
    ("triage", "single", "three_class", "schur"): 0.065,
    ("triage", "single", "three_class", "random"): 0.060,
    ("triage", "clinical", "binary", "decision"): 0.230,
    ("triage", "clinical", "binary", "mse"): 0.230,
    ("triage", "clinical", "binary", "schur"): 0.235,
    ("triage", "clinical", "binary", "random"): 0.250,
    ("triage", "clinical", "three_class", "decision"): 0.085,
    ("triage", "clinical", "three_class", "mse"): 0.080,
    ("triage", "clinical", "three_class", "schur"): 0.085,
    ("triage", "clinical", "three_class", "random"): 0.080,
    ("cbc6", "single", "binary", "decision"): 0.120,
    ("cbc6", "single", "binary", "mse"): 0.120,
    ("cbc6", "single", "binary", "schur"): 0.150,
    ("cbc6", "single", "binary", "random"): 0.140,
    ("cbc6", "single", "three_class", "decision"): 0.055,
    ("cbc6", "single", "three_class", "mse"): 0.055,
    ("cbc6", "single", "three_class", "schur"): 0.070,
    ("cbc6", "single", "three_class", "random"): 0.070,
    ("cbc6", "clinical", "binary", "decision"): 0.155,
    ("cbc6", "clinical", "binary", "mse"): 0.165,
    ("cbc6", "clinical", "binary", "schur"): 0.170,
    ("cbc6", "clinical", "binary", "random"): 0.155,
    ("cbc6", "clinical", "three_class", "decision"): 0.080,
    ("cbc6", "clinical", "three_class", "mse"): 0.075,
    ("cbc6", "clinical", "three_class", "schur"): 0.080,
    ("cbc6", "clinical", "three_class", "random"): 0.090,
}


@dataclass(frozen=True)
class DecisionTarget:
    """Classification threshold(s) for adaptive sequential evaluation."""

    kind: str = "delta_age"
    thresholds: Tuple[float, ...] = (5.0,)
    horizon: float = 10.0

    def __post_init__(self) -> None:
        if self.kind not in ("delta_age", "risk"):
            raise ValueError(f"DecisionTarget.kind must be 'delta_age' or 'risk', got {self.kind!r}.")
        th = tuple(float(x) for x in self.thresholds)
        if len(th) == 0 or not all(np.isfinite(th)):
            raise ValueError("DecisionTarget.thresholds must contain at least one finite number.")
        if any(th[i] >= th[i + 1] for i in range(len(th) - 1)):
            raise ValueError("DecisionTarget.thresholds must be strictly increasing.")
        hz = float(self.horizon)
        if not np.isfinite(hz) or hz <= 0.0:
            raise ValueError("DecisionTarget.horizon must be a positive finite number.")
        if self.kind == "risk" and any(x <= 0.0 or x >= 1.0 for x in th):
            raise ValueError("Risk thresholds must lie strictly between 0 and 1.")
        object.__setattr__(self, "thresholds", th)
        object.__setattr__(self, "horizon", hz)

    def classify(self, value: np.ndarray) -> np.ndarray:
        return np.digitize(value, np.asarray(self.thresholds, float))


@dataclass
class AdaptiveTester:
    engine: object
    units: Dict[str, Tuple[str, ...]] = field(default_factory=lambda: dict(SINGLE_ANALYTES))
    costs: Dict[str, float] = field(default_factory=dict)
    target: DecisionTarget = field(default_factory=DecisionTarget)
    n_draws: int = 256
    seed: int = 51231
    chunk: int = 256
    selector: str = "decision"  # decision | mse | schur | random
    student_t: bool = True

    def __post_init__(self) -> None:
        if self.selector not in ("decision", "mse", "schur", "random"):
            raise ValueError(f"selector must be one of ('decision', 'mse', 'schur', 'random'), got {self.selector!r}.")
        P = len(FEATURES)
        if self.n_draws < 2 or (self.n_draws & (self.n_draws - 1)) != 0:
            raise ValueError("n_draws must be a power of two >= 2 for scrambled Sobol draws.")
        m = int(np.log2(self.n_draws))
        grid = qmc.Sobol(d=P + 1, scramble=True, seed=self.seed).random_base2(m)
        eps = np.finfo(float).eps
        grid = np.clip(grid, eps, 1.0 - eps)
        self.G = norm.ppf(grid[:, :P])
        nu = float(getattr(self.engine, "student_t_df", 5.0))
        self.chi = {k: np.sqrt((nu + k) / chi2.ppf(grid[:, -1], nu + k)) for k in range(1, P)}
        self.unit_codes = {k: _code(v) for k, v in self.units.items()}
        for k in self.units:
            c_val = self._cost(k)
            if not np.isfinite(c_val) or c_val <= 0.0:
                raise ValueError(f"Cost for unit {k!r} must be positive.")
        self.rng = np.random.default_rng(self.seed + 1)
        if self.selector == "schur":
            self._schur_cache: Dict[int, Optional[str]] = {}

    # ------------------------------------------------------------------ scoring
    def _value_from_lp(self, lp: np.ndarray, age: np.ndarray, sex: np.ndarray) -> np.ndarray:
        e = self.engine
        if self.target.kind == "risk":
            m = e.model
            off = float(getattr(e, "baseline_log_hazard_offset", 0.0))
            eta = np.clip(m.log_h45 + off + lp, -30.0, 12.0)
            return -np.expm1(-np.exp(eta) * hazard_integral(m.age_rate, self.target.horizon))
        shape = lp.shape
        pa = e.age_for(lp.ravel(), np.broadcast_to(sex, shape).ravel()).reshape(shape)
        return pa - age

    def _base(self, age: np.ndarray, sex: np.ndarray) -> np.ndarray:
        m = self.engine.model
        return m.age_rate * (age - 45.0) + m.male_coef * (1.0 - sex)

    def _terms(self, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
        ep, en, _, _ = folded(mu, np.broadcast_to(sd, mu.shape))
        m = self.engine.model
        return ep * m.pos + en * m.neg

    def _exact_terms(self, z: np.ndarray) -> np.ndarray:
        m = self.engine.model
        return np.maximum(z, 0.0) * m.pos + np.maximum(-z, 0.0) * m.neg

    def _exact_terms_sub(self, z: np.ndarray, idx: np.ndarray) -> np.ndarray:
        m = self.engine.model
        return np.maximum(z, 0.0) * m.pos[idx] + np.maximum(-z, 0.0) * m.neg[idx]

    def _folded_sub(self, mu: np.ndarray, sd: np.ndarray, idx: np.ndarray) -> np.ndarray:
        m = self.engine.model
        ep, en, _, _ = folded(mu, np.broadcast_to(sd, mu.shape))
        return ep * m.pos[idx] + en * m.neg[idx]

    # ---------------------------------------------------------- group planner
    def plan_group(
        self,
        z: np.ndarray,
        drift: np.ndarray,
        age: np.ndarray,
        sex: np.ndarray,
        code: int,
        candidates: List[str],
    ) -> Dict[str, np.ndarray]:
        """Compute current decision value, `pflip`, and expected post-test `pflip` / MSE."""
        e = self.engine
        obs, miss, _, _, V, _, _ = e.pattern(int(code))
        mu, sd, d2 = e.posterior(z, drift, int(code))
        n = len(mu)
        base = self._base(age, sex)
        lp_now = base + self._terms(mu, sd).sum(axis=1)
        v_now = self._value_from_lp(lp_now, age, sex)
        c_now = self.target.classify(v_now)
        out: Dict[str, np.ndarray] = {
            "value": v_now,
            "cls": c_now,
            "pflip": np.zeros(n),
            "mse_now": np.zeros(n),
        }
        for k in candidates:
            out[f"pflip|{k}"] = np.zeros(n)
            out[f"mse|{k}"] = np.zeros(n)
        if len(miss) == 0:
            return out

        L = np.linalg.cholesky(V + 1e-10 * np.eye(len(miss)))
        k_obs = len(obs)
        if self.student_t and k_obs > 0:
            nu = float(getattr(e, "student_t_df", 5.0))
            shock = (self.G[:, : len(miss)] @ L.T) * self.chi[k_obs][:, None]
            infl = np.maximum(1.0, (nu - 2.0 + d2) / (nu + k_obs - 2.0))
            t_scale = np.sqrt(infl * (nu + k_obs - 2.0) / (nu + k_obs))
        else:
            shock = self.G[:, : len(miss)] @ L.T
            t_scale = None

        pos_in_miss = {j: i for i, j in enumerate(miss)}
        cand_mats = {}
        for k in candidates:
            B = [pos_in_miss[j] for j in _members(self.unit_codes[k]) if j in pos_in_miss]
            if not B:
                continue
            R = [i for i in range(len(miss)) if i not in B]
            VBB = V[np.ix_(B, B)]
            VBR = V[np.ix_(B, R)]
            K = np.linalg.solve(VBB + 1e-10 * np.eye(len(B)), VBR) if R else np.zeros((len(B), 0))
            vR = np.diag(V[np.ix_(R, R)] - VBR.T @ K) if R else np.zeros(0)
            cand_mats[k] = (np.array(B, int), np.array(R, int), K, np.sqrt(np.maximum(vR, 0.0)))

        obs_terms = self._exact_terms_sub(mu[:, obs], obs).sum(axis=1) if k_obs else np.zeros(n)
        for s0 in range(0, n, self.chunk):
            sl = slice(s0, min(n, s0 + self.chunk))
            mM = mu[sl][:, miss]
            if t_scale is not None:
                zM = mM[:, None, :] + t_scale[sl, None, None] * shock[None, :, :]
            else:
                zM = mM[:, None, :] + shock[None, :, :]
            zM = np.clip(zM, -6.0, 6.0)
            lp_full = (base[sl] + obs_terms[sl])[:, None] + self._exact_terms_sub(zM, miss).sum(axis=2)
            a_c, s_c = age[sl][:, None], sex[sl][:, None]
            v_full = self._value_from_lp(lp_full, np.broadcast_to(a_c, lp_full.shape), s_c)
            c_full = self.target.classify(v_full)
            out["pflip"][sl] = (c_full != c_now[sl][:, None]).mean(axis=1)
            out["mse_now"][sl] = ((v_full - v_now[sl][:, None]) ** 2).mean(axis=1)
            for k, (B, R, K, sdR) in cand_mats.items():
                zB = zM[:, :, B]
                t_B = self._exact_terms_sub(zB, miss[B]).sum(axis=2)
                if len(R):
                    mR = mM[:, None, R] + (zB - mM[:, None, B]) @ K
                    t_R = self._folded_sub(mR, sdR, miss[R]).sum(axis=2)
                else:
                    t_R = 0.0
                lp_B = (base[sl] + obs_terms[sl])[:, None] + t_B + t_R
                v_B = self._value_from_lp(lp_B, np.broadcast_to(a_c, lp_B.shape), s_c)
                out[f"pflip|{k}"][sl] = (self.target.classify(v_B) != c_full).mean(axis=1)
                out[f"mse|{k}"][sl] = ((v_B - v_full) ** 2).mean(axis=1)
        return out

    # -------------------------------------------------------------- selection
    def _cost(self, k: str) -> float:
        return float(self.costs.get(k, DEFAULT_UNIT_COST.get(k, len(self.units[k]))))

    def _choose(self, plan: Dict[str, np.ndarray], code: int, candidates: List[str], n: int) -> np.ndarray:
        if not candidates:
            return np.full(n, None, dtype=object)
        if self.selector == "random":
            return np.array([candidates[i] for i in self.rng.integers(0, len(candidates), n)], dtype=object)
        if self.selector == "schur":
            if code not in self._schur_cache:
                have = [FEATURES[j] for j in _members(code)]
                ranks = self.engine.rank_candidate_bundles_voi(
                    have,
                    {k: self.units[k] for k in candidates},
                    {k: self._cost(k) for k in candidates},
                )
                self._schur_cache[code] = ranks[0]["option"] if ranks else candidates[0]
            return np.full(n, self._schur_cache[code], dtype=object)
        key = "pflip" if self.selector == "decision" else "mse_now"
        now = plan[key]
        gains = np.column_stack(
            [(now - plan[f"{'pflip' if key == 'pflip' else 'mse'}|{k}"]) / self._cost(k) for k in candidates]
        )
        if self.selector == "decision":
            tb = np.column_stack([(plan["mse_now"] - plan[f"mse|{k}"]) / self._cost(k) for k in candidates])
            gains = gains + 1e-6 * tb / (np.abs(tb).max(axis=1, keepdims=True) + 1e-12)
        return np.array(candidates, dtype=object)[np.argmax(gains, axis=1)]

    # ------------------------------------------------------------- trajectory
    def trajectories(
        self,
        y_full: np.ndarray,
        age: np.ndarray,
        sex: np.ndarray,
        start: Sequence[str] = START_TRIAGE,
        max_steps: int = 32,
    ) -> pd.DataFrame:
        """Run greedy adaptive testing to completion so any threshold `lam` can be replayed."""
        e = self.engine
        n = len(y_full)
        z_all, drift_all = e.normal(y_full, age, sex)
        truth_lp = self._base(age, sex) + self._exact_terms(np.clip(z_all, -6.0, 6.0)).sum(axis=1)
        truth_val = self._value_from_lp(truth_lp, age, sex)
        truth_cls = self.target.classify(truth_val)
        code = np.full(n, _code(start), dtype=np.int64)
        cost = np.zeros(n)
        rows = []
        for step in range(max_steps):
            active = np.flatnonzero(code != -1)
            if not len(active):
                break
            snapshot = code[active].copy()
            for c in np.unique(snapshot):
                g = active[snapshot == c]
                c = int(c)
                remaining = [k for k, uc in self.unit_codes.items() if (uc & ~c) & FULL]
                zg = np.where(np.asarray(c & BITS, bool)[None, :], z_all[g], np.nan)
                plan = self.plan_group(zg, drift_all[g], age[g], sex[g], c, remaining)
                choice = self._choose(plan, c, remaining, len(g)) if remaining else np.full(len(g), None, object)
                rows.append(
                    pd.DataFrame(
                        {
                            "pid": g,
                            "step": step,
                            "code": c,
                            "n_assays": bin(c).count("1"),
                            "cost": cost[g],
                            "value": plan["value"],
                            "cls": plan["cls"],
                            "pflip": plan["pflip"],
                            "rmse_model": np.sqrt(plan["mse_now"]),
                            "truth_value": truth_val[g],
                            "truth_cls": truth_cls[g],
                            "next_unit": choice,
                        }
                    )
                )
                if not remaining:
                    code[g] = -1
                    continue
                for k in np.unique(choice):
                    sel = g[choice == k]
                    code[sel] = code[sel] | self.unit_codes[k]
                    cost[sel] += self._cost(k)
        return pd.concat(rows, ignore_index=True).sort_values(["pid", "step"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Stopping, cluster-aware Learn-then-Test certification, and evaluation
# ---------------------------------------------------------------------------
def stop_at(traj: pd.DataFrame, lam: float, strict: bool = True) -> pd.DataFrame:
    """First step at which `pflip <= lam` (complete panels have `pflip == 0`)."""
    if lam is None or not np.isfinite(lam) or lam < 0.0:
        raise ValueError(f"Stopping threshold lam must be a non-negative finite float, got {lam!r}.")
    sorted_traj = traj.sort_values(["pid", "step"])
    all_pids = sorted_traj["pid"].unique()
    ok = sorted_traj[sorted_traj["pflip"] <= float(lam) + 1e-12]
    stopped = ok.groupby("pid", sort=True).head(1).set_index("pid")
    if len(stopped) < len(all_pids):
        if strict:
            missing_n = len(all_pids) - len(stopped)
            raise ValueError(
                f"{missing_n} trajectory participant(s) never reached pflip <= {lam:g}; "
                "ensure trajectories reach complete panels."
            )
        fallback = sorted_traj.groupby("pid", sort=True).tail(1).set_index("pid")
        missing_pids = np.setdiff1d(all_pids, stopped.index.to_numpy())
        stopped = pd.concat([stopped, fallback.loc[missing_pids]]).sort_index()
    return stopped


def learn_then_test(
    traj: pd.DataFrame,
    alpha: float = 0.05,
    delta: float = 0.05,
    clusters: Optional[Sequence] = None,
    lambdas: Optional[Sequence[float]] = None,
) -> Dict[str, object]:
    """Cluster-aware fixed-sequence Learn-then-Test (Bates et al., 2021; Angelopoulos et al., 2025).

    Tests `H_lam: R(lam) >= alpha` sequentially along an increasing threshold grid using
    `p_LTT(lam) = max(p_exact_binom(lam), p_cluster_t(lam)) <= delta`.
    If the first candidate threshold fails (`p_value > delta`), returns `certified=False`,
    `lam=None`, and `fallback_policy='full_16_marker_panel'`.
    """
    if not (0.0 < alpha < 1.0) or not (0.0 < delta < 1.0):
        raise ValueError("alpha and delta must lie strictly between 0 and 1.")
    grid = np.unique(np.r_[0.0, np.linspace(0.0, 0.5, 101)] if lambdas is None else np.asarray(lambdas, float))
    if len(grid) == 0 or np.any(~np.isfinite(grid)) or np.any(grid < 0.0):
        raise ValueError("lambdas must contain non-negative finite candidate thresholds.")

    chosen: Optional[float] = None
    certified = False
    path = []
    cl_arr = np.asarray(clusters) if clusters is not None else None
    for lam in grid:
        s = stop_at(traj, float(lam), strict=True)
        err = (s["cls"] != s["truth_cls"]).to_numpy(float)
        k = int(err.sum())
        n = len(err)
        p_binom = float(binom.cdf(k, n, alpha))
        p_cluster = np.nan
        p_val = p_binom
        if cl_arr is not None:
            cl = cl_arr[s.index.to_numpy()]
            if len(np.unique(cl)) >= 5:
                u_g = pd.Series(err - alpha).groupby(cl, sort=False).sum().to_numpy(float)
                G = len(u_g)
                mean_u = float(u_g.mean())
                se_u = float(u_g.std(ddof=1) / np.sqrt(G))
                p_cluster = float(student_t.cdf(mean_u / se_u, df=G - 1)) if se_u > 0 else (0.0 if mean_u < 0 else 1.0)
                p_val = max(p_binom, p_cluster)
        passed = bool(p_val <= delta)
        path.append(
            dict(
                lam=float(lam),
                n=n,
                discordant=k,
                risk=k / n if n else np.nan,
                p_binom=p_binom,
                p_cluster=p_cluster,
                p_value=p_val,
                certified_step=passed,
                mean_cost=float(s["cost"].mean()),
                mean_assays=float(s["n_assays"].mean()),
            )
        )
        if not passed:
            break
        chosen = float(lam)
        certified = True
    return dict(
        lam=chosen,
        certified=certified,
        fallback_policy=None if certified else "full_16_marker_panel",
        path=pd.DataFrame(path),
        alpha=float(alpha),
        delta=float(delta),
    )


def evaluate(traj: pd.DataFrame, lam: float, label: str) -> Dict[str, object]:
    """Evaluate stopping threshold `lam` on trajectory table `traj`."""
    s = stop_at(traj, lam, strict=True)
    start = traj.sort_values(["pid", "step"]).groupby("pid", sort=True).head(1).set_index("pid")
    return dict(
        policy=label,
        lam=float(lam),
        n=len(s),
        discordance=float((s["cls"] != s["truth_cls"]).mean()),
        mean_assays=float(s["n_assays"].mean()),
        median_assays=float(s["n_assays"].median()),
        mean_cost=float(s["cost"].mean()),
        stopped_at_start=float((s["step"] == 0).mean()),
        mae_vs_full=float(np.abs(s["value"] - s["truth_value"]).mean()),
        start_discordance=float((start["cls"] != start["truth_cls"]).mean()),
    )


def evaluate_full_panel(traj: pd.DataFrame, label: str = "full_16_marker_panel") -> Dict[str, object]:
    """Evaluate forced complete 16-assay measurement on trajectory table `traj`."""
    sorted_traj = traj.sort_values(["pid", "step"])
    all_pids = sorted_traj["pid"].unique()
    start = sorted_traj.groupby("pid", sort=True).head(1).set_index("pid")
    full_rows = sorted_traj[sorted_traj["n_assays"] == len(FEATURES)].groupby("pid", sort=True).head(1).set_index("pid")
    if len(full_rows) < len(all_pids):
        raise ValueError("Trajectory table does not contain complete 16-assay rows for all participants.")
    return dict(
        policy=label,
        lam=np.nan,
        n=len(full_rows),
        discordance=float((full_rows["cls"] != full_rows["truth_cls"]).mean()),
        mean_assays=float(full_rows["n_assays"].mean()),
        median_assays=float(full_rows["n_assays"].median()),
        mean_cost=float(full_rows["cost"].mean()),
        stopped_at_start=float((full_rows["step"] == 0).mean()),
        mae_vs_full=float(np.abs(full_rows["value"] - full_rows["truth_value"]).mean()),
        start_discordance=float((start["cls"] != start["truth_cls"]).mean()),
    )


def evaluate_subgroups(
    traj: pd.DataFrame,
    lam: float,
    meta_df: pd.DataFrame,
    group_cols: Sequence[str],
) -> pd.DataFrame:
    """Audit realized discordance and one-sided 95% Clopper-Pearson upper bound per subgroup."""
    s = stop_at(traj, lam, strict=True)
    meta = meta_df.reset_index(drop=True).loc[s.index]
    rows = []
    for col in group_cols:
        if col not in meta.columns:
            continue
        for val, g_idx in meta.groupby(col, dropna=True).groups.items():
            sub = s.loc[g_idx]
            n_g = len(sub)
            k_g = int((sub["cls"] != sub["truth_cls"]).sum())
            cp_up = float(beta.ppf(0.95, k_g + 1, n_g - k_g)) if k_g < n_g else 1.0
            rows.append(
                dict(
                    group_col=col,
                    group_val=str(val),
                    n=n_g,
                    discordant=k_g,
                    discordance=k_g / n_g if n_g else np.nan,
                    cp_upper95=cp_up,
                    mean_assays=float(sub["n_assays"].mean()),
                    median_assays=float(sub["n_assays"].median()),
                    stopped_at_start=float((sub["step"] == 0).mean()),
                )
            )
    return pd.DataFrame(rows)


def run_certified_comparison(
    engine,
    y_cal: np.ndarray,
    age_cal: np.ndarray,
    sex_cal: np.ndarray,
    y_test: np.ndarray,
    age_test: np.ndarray,
    sex_test: np.ndarray,
    target: DecisionTarget,
    units: Optional[Dict[str, Tuple[str, ...]]] = None,
    costs: Optional[Dict[str, float]] = None,
    start: Sequence[str] = START_TRIAGE,
    alpha: float = 0.05,
    delta: float = 0.05,
    selectors: Sequence[str] = ("decision", "mse", "schur", "random"),
    n_draws: int = 256,
    seed: int = 51231,
    cal_clusters: Optional[Sequence] = None,
    student_t: bool = True,
):
    """Calibrate `lambda` via cluster-aware LTT and evaluate Pareto frontier on test data."""
    units = dict(SINGLE_ANALYTES) if units is None else units
    summary, paths, test_traj = [], [], {}
    for sel in selectors:
        tester = AdaptiveTester(
            engine,
            units=units,
            costs=costs or {},
            target=target,
            n_draws=n_draws,
            seed=seed,
            selector=sel,
            student_t=student_t,
        )
        tc = tester.trajectories(y_cal, age_cal, sex_cal, start=start)
        ltt = learn_then_test(tc, alpha=alpha, delta=delta, clusters=cal_clusters)
        tt = tester.trajectories(y_test, age_test, sex_test, start=start)
        test_traj[sel] = tt
        paths.append(ltt["path"].assign(selector=sel, split="calibration ltt"))
        paths.append(frontier(tt).assign(selector=sel, split="test frontier"))
        if ltt["certified"] and ltt["lam"] is not None:
            summary.append({**evaluate(tt, float(ltt["lam"]), sel), "certified": True})
        else:
            summary.append(
                {
                    **evaluate_full_panel(tt, f"{sel} (uncalibrated fallback: full 16-marker panel)"),
                    "certified": False,
                }
            )
        zero_rows = ltt["path"].loc[np.isclose(ltt["path"]["lam"], 0.0)]
        zero_cert = bool(len(zero_rows) and zero_rows["certified_step"].iloc[0])
        summary.append({**evaluate(tt, 0.0, f"{sel} (lambda=0, zero estimated flip)"), "certified": zero_cert})
    if test_traj:
        first_tt = next(iter(test_traj.values()))
        summary.append(
            {
                **evaluate_full_panel(first_tt, "full_16_marker_panel (forced complete panel)"),
                "certified": True,
            }
        )
    return pd.DataFrame(summary), pd.concat(paths, ignore_index=True), test_traj


def frontier(traj: pd.DataFrame, lambdas: Optional[Sequence[float]] = None) -> pd.DataFrame:
    """Cost-discordance Pareto frontier over stopping thresholds `lam`."""
    lambdas = np.linspace(0.0, 0.5, 51) if lambdas is None else lambdas
    rows = []
    for lam in lambdas:
        s = stop_at(traj, float(lam), strict=True)
        rows.append(
            dict(
                lam=float(lam),
                n=len(s),
                risk=float((s["cls"] != s["truth_cls"]).mean()),
                mean_cost=float(s["cost"].mean()),
                mean_assays=float(s["n_assays"].mean()),
                stopped_at_start=float((s["step"] == 0).mean()),
            )
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Policy matching & patient-level assay recommendations
# ---------------------------------------------------------------------------
def _is_on_policy_trajectory(
    tester: AdaptiveTester,
    z: np.ndarray,
    drift: np.ndarray,
    age: np.ndarray,
    sex: np.ndarray,
    start_code: int,
    target_code: int,
) -> bool:
    """Verify that `target_code` is reachable from `start_code` along `tester`'s deterministic policy."""
    if (target_code & start_code) != start_code:
        return False
    if target_code == start_code:
        return True
    if tester.selector == "random":
        return False
    cur = int(start_code)
    for _ in range(len(FEATURES)):
        rem = [k for k, uc in tester.unit_codes.items() if (uc & ~cur) & FULL]
        if not rem:
            break
        z_cur = np.where(np.asarray(cur & BITS, bool)[None, :], z, np.nan)
        pl = tester.plan_group(z_cur, drift, age, sex, cur, rem)
        choice = str(tester._choose(pl, cur, rem, 1)[0])
        uc_next = int(tester.unit_codes[choice])
        if (uc_next & ~target_code) != 0:
            return False
        cur = int(cur | uc_next)
        if cur == target_code:
            return True
    return False


def _match_calibrated_policy(
    engine,
    tester: AdaptiveTester,
    z: np.ndarray,
    drift: np.ndarray,
    age: np.ndarray,
    sex: np.ndarray,
    code: int,
    start_panel: Optional[str],
) -> Tuple[Optional[str], Optional[float]]:
    if getattr(engine, "model_sha256", None) != MODEL_SHA256:
        return None, None
    if abs(float(getattr(engine, "baseline_log_hazard_offset", 0.0))) > 1e-12:
        return None, None
    if not (tester.n_draws == 256 and tester.seed == 51231 and tester.student_t is True):
        return None, None

    norm_units = {k: tuple(v) for k, v in tester.units.items()}
    if norm_units == SINGLE_ANALYTES:
        unit_kind = "single"
    elif norm_units == CLINICAL_UNITS:
        unit_kind = "clinical"
    else:
        return None, None

    for k, items in norm_units.items():
        expected_cost = float(DEFAULT_UNIT_COST.get(k, len(items)))
        if abs(tester._cost(k) - expected_cost) > 1e-12:
            return None, None

    if tester.target.kind == "delta_age" and tester.target.thresholds == (5.0,):
        target_kind = "binary"
    elif tester.target.kind == "delta_age" and tester.target.thresholds == (-5.0, 5.0):
        target_kind = "three_class"
    else:
        return None, None

    if start_panel is not None:
        if start_panel not in ("triage", "cbc6"):
            raise ValueError(f"start_panel must be 'triage', 'cbc6', or None, got {start_panel!r}.")
        candidates = (start_panel,)
    else:
        candidates = ("triage", "cbc6") if (code & TRIAGE_CODE) == TRIAGE_CODE else ("cbc6",)

    for sp in candidates:
        s_code = TRIAGE_CODE if sp == "triage" else CBC6_CODE
        key = (sp, unit_kind, target_kind, tester.selector)
        if key not in CALIBRATED_POLICIES:
            continue
        if _is_on_policy_trajectory(tester, z, drift, age, sex, s_code, code):
            pol_id = f"{sp}_{unit_kind}_{target_kind}_{tester.selector}"
            return pol_id, float(CALIBRATED_POLICIES[key])
    return None, None


def recommend_for_patient(
    engine,
    patient_row: Union[pd.DataFrame, pd.Series, Dict[str, float]],
    target: DecisionTarget = DecisionTarget("delta_age", (5.0,)),
    lam_certified: Optional[float] = None,
    units: Optional[Dict[str, Tuple[str, ...]]] = None,
    costs: Optional[Dict[str, float]] = None,
    n_draws: int = 256,
    seed: int = 51231,
    student_t: bool = True,
    selector: str = "decision",
    start_panel: Optional[str] = None,
) -> Dict[str, object]:
    """Return stopping status, policy-bound certification metadata and candidate assay rankings."""
    if isinstance(patient_row, pd.DataFrame):
        if len(patient_row) != 1:
            raise ValueError("patient_row DataFrame must contain exactly 1 row.")
        df_1 = patient_row.reset_index(drop=True)
    elif isinstance(patient_row, (pd.Series, dict)):
        df_1 = pd.DataFrame([dict(patient_row)])
    else:
        raise TypeError("patient_row must be a 1-row DataFrame, Series, or dict.")

    if "age" not in df_1.columns or "sex_female" not in df_1.columns:
        raise ValueError("patient_row must include 'age' and 'sex_female'.")

    age = pd.to_numeric(df_1["age"], errors="coerce").to_numpy(float)
    sex = pd.to_numeric(df_1["sex_female"], errors="coerce").to_numpy(float)
    if not (np.isfinite(age[0]) and sex[0] in (0.0, 1.0)):
        raise ValueError("Invalid 'age' or 'sex_female' in patient_row.")

    if lam_certified is not None:
        lam_arg = float(lam_certified)
        if not np.isfinite(lam_arg) or lam_arg < 0.0 or lam_arg > 1.0:
            raise ValueError("lam_certified must lie between 0 and 1 when supplied.")
    else:
        lam_arg = None

    rec_cols = [
        "unit",
        "added_assays",
        "n_added_assays",
        "cost",
        "current_pflip",
        "expected_pflip_after",
        "expected_pflip_reduction",
        "expected_pflip_reduction_per_cost",
        "current_rmse_years",
        "expected_rmse_after",
        "expected_mse_reduction_per_cost",
    ]

    y = transforms(df_1)
    z, drift = engine.normal(y, age, sex)
    code = int((np.isfinite(z) @ BITS)[0])

    if code == 0:
        return dict(
            status="insufficient_data",
            policy_id=None,
            is_certified_policy=False,
            resolv_age=np.nan,
            resolv_delta_age=np.nan,
            resolv_ici=np.nan,
            resolv_reviewable=False,
            observed_assays=[],
            decision_value=np.nan,
            decision_class=None,
            p_flip=np.nan,
            lam_certified=None,
            lam_threshold=lam_arg,
            certified_stop=False,
            advisory_stop=False,
            recommendations=pd.DataFrame(columns=rec_cols),
        )

    units_map = dict(SINGLE_ANALYTES) if units is None else dict(units)
    tester = AdaptiveTester(
        engine,
        units=units_map,
        costs=costs or {},
        target=target,
        n_draws=n_draws,
        seed=seed,
        selector=selector,
        student_t=student_t,
    )
    remaining = [k for k, uc in tester.unit_codes.items() if (uc & ~code) & FULL]
    plan = tester.plan_group(z, drift, age, sex, code, remaining)
    scored = engine.score_arrays(y, age, sex, horizons=(target.horizon,) if target.kind == "risk" else ())

    pflip_now = float(plan["pflip"][0])
    mse_now = float(plan["mse_now"][0])
    rmse_now = float(np.sqrt(mse_now))

    rec_rows = []
    for k in remaining:
        uc = tester.unit_codes[k]
        added = [FEATURES[j] for j in _members(uc & ~code)]
        cost_k = tester._cost(k)
        pflip_after = float(plan[f"pflip|{k}"][0])
        mse_after = float(plan[f"mse|{k}"][0])
        dp = pflip_now - pflip_after
        dm = mse_now - mse_after
        rec_rows.append(
            dict(
                unit=k,
                added_assays=", ".join(added),
                n_added_assays=len(added),
                cost=cost_k,
                current_pflip=pflip_now,
                expected_pflip_after=pflip_after,
                expected_pflip_reduction=dp,
                expected_pflip_reduction_per_cost=dp / cost_k,
                current_rmse_years=rmse_now,
                expected_rmse_after=float(np.sqrt(max(mse_after, 0.0))),
                expected_mse_reduction_per_cost=dm / cost_k,
            )
        )
    rec_df = pd.DataFrame(rec_rows, columns=rec_cols)
    if not rec_df.empty:
        if selector == "mse":
            rec_df = rec_df.sort_values(
                ["expected_mse_reduction_per_cost", "expected_pflip_reduction_per_cost"],
                ascending=[False, False],
            ).reset_index(drop=True)
        elif selector == "schur":
            have = [FEATURES[j] for j in _members(code)]
            schur_order = [
                r["option"]
                for r in engine.rank_candidate_bundles_voi(
                    have,
                    {k: tester.units[k] for k in remaining},
                    {k: tester._cost(k) for k in remaining},
                )
            ]
            rank_map = {name: i for i, name in enumerate(schur_order)}
            rec_df = rec_df.sort_values(by="unit", key=lambda s: s.map(rank_map)).reset_index(drop=True)
        else:
            rec_df = rec_df.sort_values(
                ["expected_pflip_reduction_per_cost", "expected_mse_reduction_per_cost"],
                ascending=[False, False],
            ).reset_index(drop=True)

    pol_id, matched_lam = _match_calibrated_policy(engine, tester, z, drift, age, sex, code, start_panel)
    if pol_id is not None and matched_lam is not None and (lam_arg is None or abs(lam_arg - matched_lam) <= 1e-12):
        is_cert = True
        lam_cert_out: Optional[float] = matched_lam
        lam_thresh_out: Optional[float] = matched_lam
        cert_stop = bool(pflip_now <= matched_lam + 1e-12)
        adv_stop = cert_stop
        status = "certified_stop" if cert_stop else "certified_reflex"
    else:
        is_cert = False
        pol_id = None
        lam_cert_out = None
        cert_stop = False
        if lam_arg is not None:
            lam_thresh_out = lam_arg
            adv_stop = bool(pflip_now <= lam_arg + 1e-12)
            status = "uncalibrated_custom_stop" if adv_stop else "uncalibrated_custom_reflex"
        else:
            lam_thresh_out = None
            adv_stop = False
            status = "advisory_ranking_only"

    return dict(
        status=status,
        policy_id=pol_id,
        is_certified_policy=is_cert,
        resolv_age=float(scored["resolv_age"][0]),
        resolv_delta_age=float(scored["resolv_delta_age"][0]),
        resolv_ici=float(scored["resolv_ici"][0]),
        resolv_reviewable=bool(scored["resolv_reviewable"][0]),
        observed_assays=[FEATURES[j] for j in _members(code)],
        decision_value=float(plan["value"][0]),
        decision_class=int(plan["cls"][0]),
        p_flip=pflip_now,
        lam_certified=lam_cert_out,
        lam_threshold=lam_thresh_out,
        certified_stop=cert_stop,
        advisory_stop=adv_stop,
        recommendations=rec_df,
    )
