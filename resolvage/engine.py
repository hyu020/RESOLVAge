"""Folded-normal conditional prediction, organ information completeness, and assay selection."""

from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.special import ndtr

from .longitudinal import LongitudinalMixin
from .specs import AXES_ORDER, CLINICAL_BUNDLES, DEFAULT_BIOMARKER_SPECS, harmonize_physiological_identities

AXES = tuple(AXES_ORDER)
SPECS = DEFAULT_BIOMARKER_SPECS
FEATURES = tuple(spec.name for spec in SPECS)
AXIS_INDEX = np.array([AXES.index(spec.axis) for spec in SPECS])
BITS = 1 << np.arange(len(FEATURES))
FULL = (1 << len(FEATURES)) - 1
GLOBAL_GATE = 0.30
AXIS_GATE = 0.40
VALID_UNCERTAINTY_MODES = ("student_t_qmc", "exact_second_moment", "none")


def trajectory(age, male):
    age = np.asarray(age)
    dec = (age - 45.0) / 10.0
    return np.column_stack([dec, np.maximum(age - 55.0, 0.0) / 10.0, male, male * dec])


def folded(mu, sd):
    """The first two moments of the positive and negative parts."""
    r = np.divide(mu, sd, out=np.zeros_like(mu), where=sd > 0)
    phi = np.exp(-0.5 * r * r) / np.sqrt(2 * np.pi)
    p, n = ndtr(r), ndtr(-r)
    ep, en = mu * p + sd * phi, -mu * n + sd * phi
    m2 = mu * mu + sd * sd
    e2p, e2n = m2 * p + mu * sd * phi, m2 * n - mu * sd * phi
    return (
        np.where(sd > 0, ep, np.maximum(mu, 0)),
        np.where(sd > 0, en, np.maximum(-mu, 0)),
        np.where(sd > 0, e2p, np.maximum(mu, 0) ** 2),
        np.where(sd > 0, e2n, np.maximum(-mu, 0) ** 2),
    )


def transforms(frame, allow_proxy=True, *, crp_alignment=True):
    ready = harmonize_physiological_identities(frame, allow_leukocyte_conservation=allow_proxy)
    output = np.empty((len(ready), len(SPECS)))
    for j, spec in enumerate(SPECS):
        col = pd.to_numeric(ready.get(spec.name, pd.Series(np.nan, index=ready.index)), errors="coerce").to_numpy(float)
        observed = np.isfinite(col) & (col >= 0 if spec.name == "crp" else col > 0)
        x = np.clip(np.where(observed, col, np.nan), spec.clip_low, spec.clip_high)
        if spec.name == "crp" and crp_alignment:
            # Align high-sensitivity assays with the 3 mg/L detection limit of NHANES III.
            x = np.where(x < 3.0, 3.0 / np.sqrt(2.0), x)
        output[:, j] = np.log(x + spec.shift) if spec.transform in ("log", "log_shift") else x
    return output


def mask_groups(codes):
    if not len(codes):
        return iter(())
    order = np.argsort(codes, kind="stable")
    levels, starts = np.unique(codes[order], return_index=True)
    return zip(levels, np.split(order, starts[1:]), strict=True)


def hazard_integral(rate, duration):
    return np.expm1(rate * np.asarray(duration)) / rate


@dataclass(frozen=True)
class Model:
    anchors: np.ndarray
    scales: np.ndarray
    trajectory: np.ndarray
    sigma: np.ndarray
    pos: np.ndarray
    neg: np.ndarray
    age_rate: float
    male_coef: float
    log_h45: float
    l2_penalty: float
    covariance_shrinkage: float

    def save(self, path):
        parts = asdict(self)
        parts = {name: val.tolist() if isinstance(val, np.ndarray) else val for name, val in parts.items()}
        Path(path).write_text(json.dumps({"biomarkers": list(FEATURES), "model": parts}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data["biomarkers"] != list(FEATURES):
            raise ValueError("Model biomarker order differs from the scoring specification.")
        return cls(
            **{
                key: np.array(val, dtype=float) if isinstance(val, list) else val
                for key, val in data["model"].items()
            }
        )


class OrganAxisInformationIndex:
    """Fraction of fixed linear-projection variance explained by each observed panel."""

    def __init__(self, model):
        mu = trajectory([55.0, 55.0], np.array([0.0, 1.0])).mean(axis=0) @ model.trajectory
        sd = np.sqrt(np.diag(model.sigma))
        ep, en, e2p, e2n = folded(mu, sd)
        marginal = np.maximum(
            model.pos ** 2 * e2p + model.neg ** 2 * e2n - (model.pos * ep + model.neg * en) ** 2,
            0,
        )
        w = np.sqrt(marginal) / sd
        # Degenerate hazard projections have no scoring information.
        units = np.vstack([w, *[w * (AXIS_INDEX == j) for j in range(len(AXES))]])
        self.cov = model.sigma
        self.cross = model.sigma @ units.T
        self.prior_variance = (units.T * self.cross).sum(axis=0)

    def values(self, observed):
        """Handles a single index vector or batches with equal index lengths."""
        idx = np.asarray(observed, dtype=int)
        if not idx.shape[-1]:
            return np.zeros(idx.shape[:-1] + (1 + len(AXES),))
        cross = self.cross[idx]
        cov = self.cov[idx[..., :, None], idx[..., None, :]]
        fit = np.linalg.solve(cov, cross)
        info = (cross * fit).sum(axis=-2)
        den = self.prior_variance
        return np.clip(np.divide(info, den, out=np.zeros_like(info), where=den > 0), 0, 1)

    def support(self, info, observed):
        observed = np.asarray(observed)
        direct = np.stack([np.any(AXIS_INDEX[observed] == j, axis=-1) for j in range(len(AXES))], axis=-1)
        return (info[..., 1:] >= AXIS_GATE) & direct

    @staticmethod
    def tier(info, support):
        n = support.sum(axis=-1)
        return np.select(
            [(info[..., 0] >= 0.65) & (n >= 4), (info[..., 0] >= GLOBAL_GATE) & (n >= 2)],
            ["High", "Standard"],
            default="Screening-Only",
        )


class _FoldedEngine(LongitudinalMixin):
    """Frozen folded-normal hazard head; no biomarker refitting."""

    def __init__(self, model, calibrator=None):
        self.specs = tuple(SPECS)
        self.feature_names = list(FEATURES)
        self.P = len(SPECS)
        self.l2_penalty = model.l2_penalty
        self.cov_shrinkage = model.covariance_shrinkage
        self.student_t_df = 5.0
        self.baseline_log_hazard_offset = 0.0
        self.model = model
        self.calibrator = calibrator
        self.model_sha256: Optional[str] = None
        self.calibration_sha256: Optional[str] = None
        self.info = OrganAxisInformationIndex(model)
        self.age_grid = np.linspace(18.0, 110.0, 921)
        self.age_curves = []
        for sex in range(2):
            male = np.full(len(self.age_grid), 1.0 - sex)
            mu = trajectory(self.age_grid, male) @ model.trajectory
            ep, en, _, _ = folded(mu, np.broadcast_to(np.sqrt(np.diag(model.sigma)), mu.shape))
            lp = model.age_rate * (self.age_grid - 45.0) + model.male_coef * male + ep @ model.pos + en @ model.neg
            self.age_curves.append(np.maximum.accumulate(lp))
        self.axis_members = (AXIS_INDEX[:, None] == np.arange(len(AXES))).astype(float)

    @classmethod
    def load(cls, path, calibration_path=None):
        engine = cls(Model.load(path))
        if calibration_path is not None:
            from .conformal import AxisAwareConformalCalibrator

            engine.calibrator = AxisAwareConformalCalibrator.load(calibration_path, engine)
        return engine

    def _transform_biomarkers(self, df):
        return transforms(df)

    def normal(self, y, age, sex_female):
        sex = sex_female.astype(int)
        z = np.clip((y - self.model.anchors[sex]) / self.model.scales[sex], -6.0, 6.0)
        drift = trajectory(age, 1.0 - sex_female) @ self.model.trajectory
        return z, drift

    @lru_cache(maxsize=4096)
    def pattern(self, code):
        obs = np.flatnonzero(code & BITS)
        miss = np.flatnonzero(~(np.asarray(code & BITS, dtype=bool)))
        s = self.model.sigma
        info = self.info.values(obs)
        support = self.info.support(info, obs)
        if len(obs):
            factor = cho_factor(s[np.ix_(obs, obs)], lower=True)
            smo = s[np.ix_(miss, obs)]
            gain = cho_solve(factor, smo.T)
            v = s[np.ix_(miss, miss)] - smo @ gain
        else:
            factor, gain = None, np.empty((0, len(miss)))
            v = s.copy()
        return obs, miss, factor, gain, (v + v.T) / 2.0, info, support

    def age_for(self, lp, sex_female):
        out = np.empty_like(lp)
        for sex, reference in enumerate(self.age_curves):
            chosen = sex_female == sex
            out[chosen] = np.interp(lp[chosen], reference, self.age_grid)
        return out

    def posterior(self, z, drift, code):
        obs, miss, factor, gain, cov, info, support = self.pattern(code)
        mu = drift.copy()
        sd = np.zeros(z.shape[1])
        d2 = np.zeros(len(z))
        if len(obs):
            resid = z[:, obs] - drift[:, obs]
            mu[:, obs] = z[:, obs]
            d2 = np.einsum("ij,ij->i", resid, cho_solve(factor, resid.T).T)
            mu[:, miss] += resid @ gain
        sd[miss] = np.sqrt(np.maximum(np.diag(cov), 0))
        return mu, sd, d2

    def point(self, mu, sd, age, sex):
        ep, en, e2p, e2n = folded(mu, np.broadcast_to(sd, mu.shape))
        h = ep * self.model.pos + en * self.model.neg
        pm = self.model
        base = pm.age_rate * (age - 45.0) + pm.male_coef * (1.0 - sex)
        lp = base + h.sum(axis=1)
        var = np.maximum(pm.pos ** 2 * e2p + pm.neg ** 2 * e2n - h ** 2, 0.0).sum(axis=1)
        return self.age_for(lp, sex), lp, h, var

    def score_arrays(
        self,
        y,
        age,
        sex,
        horizons=(),
        raw_interval=False,
        interval=False,
        baseline_log_hazard_offset: Optional[float] = None,
    ):
        """Score transformed native data. Callers enforce age and sex eligibility."""
        offset = float(self.baseline_log_hazard_offset if baseline_log_hazard_offset is None else baseline_log_hazard_offset)
        if not np.isfinite(offset):
            raise ValueError("baseline_log_hazard_offset must be a finite number.")
        horizons = tuple(float(h) for h in horizons)
        if any(not np.isfinite(h) or h <= 0.0 for h in horizons):
            raise ValueError("All risk horizons must be positive finite numbers.")

        z, drift = self.normal(y, age, sex)
        codes = np.isfinite(z) @ BITS
        n = len(y)
        k15 = np.full(n, np.nan)
        numeric = [
            "resolv_age",
            "resolv_delta_age",
            "resolv_lp",
            "resolv_mahalanobis_d2",
            "resolv_ici",
            "resolv_organ_dispersion",
            "resolv_age_ci95_low",
            "resolv_age_ci95_high",
            "resolv_sd_years",
        ]
        numeric += [f"resolv_delta_{ax}" for ax in AXES] + [f"ici_{ax}" for ax in AXES]
        numeric += [f"resolv_risk_{h:g}y" for h in horizons]
        out = {key: k15.copy() for key in numeric}
        out["resolv_observed_count"] = np.isfinite(y).sum(axis=1)
        out["n_supported_axes"] = np.zeros(n, dtype=int)
        out["resolv_reviewable"] = np.zeros(n, dtype=bool)
        for key in ("resolv_ici_tier", "resolv_dominant_ageotype", "unresolved_axes"):
            out[key] = np.full(n, None, dtype=object)
        if raw_interval:
            out["raw_halfwidth"] = k15.copy()
        model = self.model
        prior_sd = np.sqrt(np.diag(model.sigma))
        for code, rows in mask_groups(codes):
            if not code:
                continue
            obs, miss, _, _, cov, info, support = self.pattern(int(code))
            a, s = age[rows], sex[rows]
            mu, sd, d2 = self.posterior(z[rows], drift[rows], int(code))
            pa, lp, h, var = self.point(mu, sd, a, s)
            pn, nn, _, _ = folded(drift[rows], np.broadcast_to(prior_sd, mu.shape))
            difference = (h - (model.pos * pn + model.neg * nn)) @ self.axis_members
            delta = pa - a
            total = difference.sum(axis=1)
            fallback = difference / model.age_rate
            ratio = np.divide(delta, total, out=np.zeros_like(delta), where=np.abs(total) > 1e-10)
            axis = np.where((np.abs(total) > 1e-10)[:, None], difference * ratio[:, None], fallback)
            # Allocate numerical age-grid residuals proportional to attributed magnitude.
            magnitude = np.abs(axis)
            share = np.divide(
                magnitude,
                magnitude.sum(axis=1)[:, None],
                out=np.full_like(axis, 1 / len(AXES)),
                where=magnitude.sum(axis=1)[:, None] > 0,
            )
            axis += share * (delta - axis.sum(axis=1))[:, None]
            tier = str(self.info.tier(info, support))
            leads = np.argmax(axis, axis=1)
            labels = np.array([f"{ax}-Ageotype" for ax in AXES], dtype=object)[leads]
            labels = np.where(axis[np.arange(len(rows)), leads] >= 1.5, labels, "Balanced")
            labels = np.where(support[leads], labels, "Unresolved-Axis")
            fields = dict(
                resolv_age=pa,
                resolv_delta_age=delta,
                resolv_lp=lp,
                resolv_mahalanobis_d2=d2,
                resolv_ici=info[0],
                n_supported_axes=support.sum(),
                resolv_reviewable=tier != "Screening-Only",
                resolv_ici_tier=tier,
                resolv_dominant_ageotype=labels,
                resolv_organ_dispersion=axis.std(axis=1),
                unresolved_axes=", ".join(np.array(AXES)[~support]),
            )
            for j, ax in enumerate(AXES):
                fields[f"resolv_delta_{ax}"] = axis[:, j]
                fields[f"ici_{ax}"] = info[j + 1]
            for years in horizons:
                fields[f"resolv_risk_{years:g}y"] = -np.expm1(
                    -np.exp(np.clip(model.log_h45 + offset + lp, -30.0, 12.0)) * hazard_integral(model.age_rate, years)
                )
            if raw_interval or interval:
                if self.calibrator is None:
                    raise RuntimeError("Load a trained conformal calibrator for the interval.")
                hw = self.calibrator.raw_halfwidth(mu, cov, obs, miss, d2, a, s)
                width = self.calibrator.width(int(code), d2, hw) if interval else hw
                fields.update(
                    resolv_age_ci95_low=np.maximum(self.age_grid[0], pa - width),
                    resolv_age_ci95_high=np.minimum(self.age_grid[-1], pa + width),
                )
                fields["resolv_sd_years"] = (fields["resolv_age_ci95_high"] - fields["resolv_age_ci95_low"]) / 3.92
                if raw_interval:
                    fields["raw_halfwidth"] = hw
            for key, value in fields.items():
                out[key][rows] = value
        return out

    def predict(
        self,
        df,
        age_col="age",
        sex_female_col="sex_female",
        min_observed_biomarkers=1,
        horizons_years=(4.0, 5.0, 10.0),
        uncertainty_mode="student_t_qmc",
        allow_leukocyte_conservation=True,
        baseline_log_hazard_offset: Optional[float] = None,
    ):
        if uncertainty_mode not in VALID_UNCERTAINTY_MODES:
            raise ValueError(
                f"uncertainty_mode must be one of {VALID_UNCERTAINTY_MODES}, got {uncertainty_mode!r}."
            )
        if int(min_observed_biomarkers) < 1:
            raise ValueError("min_observed_biomarkers must be >= 1.")
        horizons_tuple = tuple(float(h) for h in horizons_years)
        if any(not np.isfinite(h) or h <= 0.0 for h in horizons_tuple):
            raise ValueError("All values in horizons_years must be positive finite numbers.")

        age = pd.to_numeric(df[age_col], errors="coerce").to_numpy(float)
        sex = pd.to_numeric(df[sex_female_col], errors="coerce").to_numpy(float)
        y = transforms(df, allow_leukocyte_conservation)
        valid = np.isfinite(age) & np.isin(sex, [0, 1]) & (np.isfinite(y).sum(axis=1) >= int(min_observed_biomarkers))
        y[~valid] = np.nan
        age, s = np.where(valid, age, 45.0), np.where(valid, sex, 0.0)
        return pd.DataFrame(
            self.score_arrays(
                y,
                age,
                s,
                horizons_tuple,
                interval=uncertainty_mode == "student_t_qmc",
                baseline_log_hazard_offset=baseline_log_hazard_offset,
            ),
            index=df.index,
        )

    def fit_baseline_hazard_offset(
        self,
        df: pd.DataFrame,
        duration_col: str = "t",
        event_col: str = "e",
        age_col: str = "age",
        sex_female_col: str = "sex_female",
        weights_col: Optional[str] = None,
        allow_leukocyte_conservation: bool = True,
        inplace: bool = False,
    ) -> Dict[str, float]:
        """Estimate the 1-df local baseline log-hazard offset without refitting biomarker weights.

        Under the locked proportional-hazards Gompertz model, shifting the log baseline
        hazard by `delta_0` scales cumulative hazards by `exp(delta_0)` while preserving
        all physiological age estimates, organ attributions and risk rankings.
        """
        scored = self.predict(
            df,
            age_col=age_col,
            sex_female_col=sex_female_col,
            horizons_years=(),
            uncertainty_mode="exact_second_moment",
            allow_leukocyte_conservation=allow_leukocyte_conservation,
        )
        t = pd.to_numeric(df[duration_col], errors="coerce").to_numpy(float)
        e = pd.to_numeric(df[event_col], errors="coerce").to_numpy(float)
        lp = scored["resolv_lp"].to_numpy(float)
        w = (
            pd.to_numeric(df[weights_col], errors="coerce").to_numpy(float)
            if weights_col is not None
            else np.ones(len(df), dtype=float)
        )
        ok = np.isfinite(t) & (t > 0.0) & np.isin(e, [0.0, 1.0]) & np.isfinite(lp) & np.isfinite(w) & (w > 0.0)
        if not ok.any():
            raise ValueError("No valid survival observations with positive follow-up and scoreable biomarkers.")
        obs_events = float(np.sum(w[ok] * e[ok]))
        if obs_events <= 0.0:
            raise ValueError("At least one observed event is required to calibrate baseline_log_hazard_offset.")
        cum_h0 = np.exp(np.clip(self.model.log_h45 + lp[ok], -30.0, 12.0)) * hazard_integral(self.model.age_rate, t[ok])
        exp_events = float(np.sum(w[ok] * cum_h0))
        offset = float(np.log(obs_events / exp_events))
        se = float(1.0 / np.sqrt(obs_events))
        if inplace:
            self.baseline_log_hazard_offset = offset
        return dict(
            baseline_log_hazard_offset=offset,
            se=se,
            n=int(ok.sum()),
            observed_events=obs_events,
            expected_events_frozen=exp_events,
            eo_ratio_frozen=exp_events / obs_events,
        )

    def rank_candidate_bundles_voi(self, observed, bundles, costs=None):
        """Joint Schur information gain per proposed lab or supplied unit cost."""
        measured = set(observed)
        code = sum(BITS[j] for j, name in enumerate(FEATURES) if name in measured)
        *_, before, _ = self.pattern(int(code))
        result = []
        for name, items in bundles.items():
            add = tuple(dict.fromkeys(n for n in items if n in FEATURES and n not in measured))
            if not add:
                continue
            next_code = int(code) | sum(BITS[FEATURES.index(m)] for m in add)
            *_, after, support = self.pattern(int(next_code))
            gain = np.maximum(after - before, 0)
            cost = float(costs[name]) if costs is not None and name in costs else len(add)
            if not np.isfinite(cost) or cost <= 0:
                raise ValueError(f"Cost for {name} must be positive.")
            result.append(
                dict(
                    option=name,
                    added_biomarkers=", ".join(add),
                    n_added_assays=len(add),
                    current_ici=before[0],
                    projected_ici=after[0],
                    delta_ici_gain=gain[0],
                    delta_ici_per_assay=gain[0] / len(add),
                    cost=cost,
                    ici_per_unit_cost=gain[0] / cost,
                    supported_after=int(support.sum()),
                    **{f"gain_{ax}": gain[j + 1] for j, ax in enumerate(AXES)},
                )
            )
        return sorted(result, key=lambda row: row["ici_per_unit_cost"], reverse=True)

    def compute_multiwave_lme_pace(self, df_long, id_col="sid", time_col="calendar", min_waves=2):
        from .longitudinal import multiwave

        return multiwave(self, df_long, id_col, time_col, min_waves)


from .conformal import NAMED_MASKS

PANELS = ("Without Renal", "9 markers")
MASKS = {p: NAMED_MASKS[p] for p in PANELS}
METHODS = ("Symmetric residual", "Signed residual", "Signed by CRP", "Signed by CRP and age")
AGE_SPLIT = 60
CRP_IDX = FEATURES.index("crp")
CRP_SPEC = SPECS[CRP_IDX]
CRP_FLOOR = 3 / np.sqrt(2)
CRP_FLOOR_TRANSFORMED = np.log(CRP_FLOOR + CRP_SPEC.shift)
ALPHA = 0.05
MIN_EXPECTED_TAIL = 5


def near_detection_limit(transformed):
    """An aligned CRP of 3/sqrt(2) denotes the common sub-3 mg/L category."""
    return np.isclose(transformed[:, CRP_IDX], CRP_FLOOR_TRANSFORMED, rtol=0, atol=1e-12)


def strata(method, high, crp_floor, age):
    distance = np.where(high, "High", "Typical")
    floor = np.where(crp_floor, "CRP <3", "CRP >=3")
    if method == "Signed by CRP":
        return (floor,)
    if method == "Signed by CRP and age":
        age_class = np.where(age < AGE_SPLIT, "20–59", "60+")
        return (floor, np.char.add(np.char.add(floor, " / "), age_class))
    return (distance,)


def order_statistic(scores, tail):
    n = len(scores)
    rank = int(np.ceil((n + 1) * (1 - tail)))
    if n * tail < MIN_EXPECTED_TAIL or rank > n:
        return None, rank
    return float(np.partition(scores, rank - 1)[rank - 1]), rank


def rank_factors(method, residual, high, crp_floor, age):
    symmetric = method == "Symmetric residual"
    tail = ALPHA if symmetric else ALPHA / 2
    lo = np.abs(residual) if symmetric else -residual
    hi = np.abs(residual) if symmetric else residual
    groups = [("All", np.ones(len(residual), bool))]
    for level in strata(method, high, crp_floor, age):
        groups.extend((label, level == label) for label in np.unique(level))
    factors = {}
    fit = []
    for label, include in groups:
        a, rank = order_statistic(lo[include], tail)
        b, _ = order_statistic(hi[include], tail)
        if a is not None:
            factors[label] = [max(a, 0), max(b, 0)]
        fit.append(
            dict(
                group=label,
                n=int(include.sum()),
                rank=rank,
                tail_probability=tail,
                lower_multiplier=factors.get(label, [None, None])[0],
                upper_multiplier=factors.get(label, [None, None])[1],
            )
        )
    if "All" not in factors:
        raise ValueError("Too few complete records for pooled split calibration.")
    return factors, fit


def offsets(rule, distance_high, crp_floor, age, raw):
    config = rule["factors"]
    weights = np.broadcast_to(config["All"], (len(raw), 2)).copy()
    for level in strata(rule["method"], distance_high, crp_floor, age):
        for label in np.unique(level):
            if label in config:
                weights[level == label] = config[label]
    return weights * raw[:, None]


REAL_CBC_6: Tuple[str, ...] = ("wbc", "lymph_pct", "mcv", "rdw_cv", "hemoglobin", "platelets")


CLINICAL_ORDER_SETS: Dict[str, Tuple[str, ...]] = {
    "EDTA CBC (6-marker)": REAL_CBC_6,
    "Clinic Triage (CBC-6 + Vitals)": (*REAL_CBC_6, "sbp", "bmi", "whtr"),
    "Primary Care (CBC-6 + Alb + Cr + Glu)": (*REAL_CBC_6, "albumin", "creatinine", "glucose"),
    "CBC + Chemistry + hs-CRP": ("wbc", "lymph_pct", "mcv", "rdw_cv", "albumin", "creatinine", "glucose", "alp", "crp"),
    "Cardiometabolic Panel": ("glucose", "triglycerides", "hdl", "creatinine", "sbp", "bmi", "whtr", "crp"),
    "Preoperative Assessment": ("hemoglobin", "platelets", "wbc", "mcv", "albumin", "creatinine", "glucose", "sbp"),
    "Complete 16-Marker Panel": tuple(FEATURES),
}


class RESOLVAgeEngine(_FoldedEngine):
    """Physiological age, organ contributions and calibrated reconstruction intervals."""

    exact_gompertz_risk = True
    rules = {}

    def score_arrays(
        self,
        y,
        age,
        sex,
        horizons=(),
        raw_interval=False,
        interval=False,
        baseline_log_hazard_offset: Optional[float] = None,
    ):
        result = super().score_arrays(
            y,
            age,
            sex,
            horizons,
            raw_interval or interval,
            interval,
            baseline_log_hazard_offset=baseline_log_hazard_offset,
        )
        if not interval:
            return result
        codes = np.isfinite(y) @ BITS
        for panel, rule in self.rules.items():
            code = MASKS[panel]
            rows = codes == code
            if not rows.any():
                continue
            high = result["resolv_mahalanobis_d2"][rows] > self.calibrator.d_threshold[code.bit_count()]
            widths = offsets(rule, high, near_detection_limit(y[rows]), age[rows], result["raw_halfwidth"][rows])
            center = result["resolv_age"][rows]
            lo = np.maximum(self.age_grid[0], center - widths[:, 0])
            hi = np.minimum(self.age_grid[-1], center + widths[:, 1])
            result["resolv_age_ci95_low"][rows] = lo
            result["resolv_age_ci95_high"][rows] = hi
            result["resolv_sd_years"][rows] = (hi - lo) / 3.92
        if not raw_interval:
            del result["raw_halfwidth"]
        return result

    def extract_native_homeostatic_curves(
        self,
        markers: Sequence[str] = ("bmi", "glucose", "hemoglobin", "albumin", "creatinine", "sbp"),
        reference_age: float = 55.0,
        n_grid: int = 200,
    ) -> pd.DataFrame:
        """
        Return native-unit bilateral hazard contributions and their age-scale
        equivalents by sex, relative to each displayed grid's minimum.
        """
        spec_map = {s.name: (idx, s) for idx, s in enumerate(SPECS)}
        rows = []
        ref_age = float(reference_age)
        for m_name in markers:
            if m_name not in spec_map:
                continue
            j, spec = spec_map[m_name]
            lo = float(spec.clip_low)
            hi = float(spec.clip_high)
            disp_bounds = {
                "bmi": (15.0, 48.0),
                "glucose": (3.0, 18.0),
                "hemoglobin": (8.0, 19.5),
                "albumin": (26.0, 52.0),
                "creatinine": (40.0, 300.0),
                "sbp": (90.0, 200.0),
            }
            glo, ghi = disp_bounds.get(m_name, (lo, hi))
            x_grid = np.linspace(glo, ghi, n_grid)
            if spec.transform in ("log", "log_shift"):
                y_grid = np.log(x_grid + spec.shift)
            else:
                y_grid = x_grid.copy()

            for sex_f, sex_label in [(0.0, "Men"), (1.0, "Women")]:
                s_idx = int(sex_f)
                z_grid = np.clip((y_grid - self.model.anchors[s_idx, j]) / self.model.scales[s_idx, j], -6.0, 6.0)
                mu_ref = float((trajectory(np.array([ref_age]), np.array([1.0 - sex_f])) @ self.model.trajectory)[0, j])
                hz_raw = np.maximum(z_grid, 0.0) * self.model.pos[j] + np.maximum(-z_grid, 0.0) * self.model.neg[j]
                hz_nadir = float(hz_raw.min())
                hz_rel = hz_raw - hz_nadir
                equiv_years = hz_rel / max(self.model.age_rate, 0.02)
                for xv, zv, hv, yv in zip(x_grid, z_grid, hz_rel, equiv_years):
                    rows.append(
                        {
                            "biomarker": m_name,
                            "axis": spec.axis,
                            "description": spec.description,
                            "sex": sex_label,
                            "reference_age": ref_age,
                            "native_value": float(xv),
                            "z_standardized": float(zv),
                            "normative_z_at_reference_age": mu_ref,
                            "log_hazard_above_nadir": float(hv),
                            "equivalent_age_years_above_nadir": float(yv),
                        }
                    )
        return pd.DataFrame(rows)

    @classmethod
    def load(cls, model_path=None, calibration_path=None):
        from .model_integrity import verify_locked_models

        root = Path(model_path).resolve().parent if model_path is not None else Path(__file__).parent / "models"
        resolved_model = root / "RESOLVAge_Model.json" if model_path is None else Path(model_path)
        resolved_cal = root / "RESOLVAge_Conformal.json" if calibration_path is None else Path(calibration_path)
        digests = verify_locked_models(
            root if (model_path is None and calibration_path is None) else None,
            resolved_model,
            resolved_cal,
        )
        obj = super().load(resolved_model, resolved_cal)
        obj.model_sha256 = digests["RESOLVAge_Model.json"]
        obj.calibration_sha256 = digests["RESOLVAge_Conformal.json"]
        obj.rules = json.loads(resolved_cal.read_text(encoding="utf-8")).get("panel_rules", {})
        return obj

    @classmethod
    def load_default(cls, model_path=None, calibration_path=None):
        return cls.load(model_path, calibration_path)

    def recommend_next_assays(self, observed_biomarkers=(), top_k=5, patient_row=None, **kwargs):
        if patient_row is None:
            rows = self.rank_candidate_bundles_voi(observed_biomarkers, {m: (m,) for m in FEATURES})
            return pd.DataFrame(rows[:top_k]).rename(columns={"option": "candidate_biomarker"})
        from .adapt import recommend_for_patient

        result = recommend_for_patient(self, patient_row, **kwargs)
        frame = result["recommendations"].head(top_k).copy().rename(columns={"unit": "candidate_biomarker"})
        frame.attrs.update({k: v for k, v in result.items() if k != "recommendations"})
        return frame

    def recommend_next_bundles(self, observed_biomarkers=(), bundles=None, patient_row=None, **kwargs):
        if patient_row is None:
            rows = self.rank_candidate_bundles_voi(
                observed_biomarkers, CLINICAL_BUNDLES if bundles is None else bundles
            )
            return pd.DataFrame(rows).rename(columns={"option": "clinical_bundle"})
        from .adapt import CLINICAL_UNITS, recommend_for_patient

        result = recommend_for_patient(
            self, patient_row, units=CLINICAL_UNITS if bundles is None else bundles, **kwargs
        )
        frame = result["recommendations"].copy().rename(columns={"unit": "clinical_bundle"})
        frame.attrs.update({k: v for k, v in result.items() if k != "recommendations"})
        return frame
