"""Frozen assay units, transformations and deterministic identities."""
from dataclasses import dataclass
from typing import Optional, Tuple, Dict
import numpy as np
import pandas as pd

DEFAULT_ASSAY_CVS: Dict[str, float] = {
    "wbc": 0.055,
    "lymph_pct": 0.060,
    "crp": 0.150,
    "rdw_cv": 0.025,
    "mcv": 0.015,
    "hemoglobin": 0.025,
    "platelets": 0.045,
    "albumin": 0.030,
    "glucose": 0.055,
    "alp": 0.045,
    "hdl": 0.045,
    "triglycerides": 0.120,
    "creatinine": 0.045,
    "sbp": 0.065,
    "bmi": 0.015,
    "whtr": 0.020,
}


CLINICAL_BUNDLES: Dict[str, Tuple[str, ...]] = {
    "Basic Metabolic (Cr + Glu)": ("creatinine", "glucose"),
    "Hepatic-Nutritional (Alb + ALP)": ("albumin", "alp"),
    "Lipid Panel (HDL + TG)": ("hdl", "triglycerides"),
    "Complete Blood Count (WBC + Lymph% + MCV + RDW + Hgb + Plt)": (
        "wbc", "lymph_pct", "mcv", "rdw_cv", "hemoglobin", "platelets"
    ),
    "hs-CRP Inflammation": ("crp",),
    "Vital & Anthropometry (SBP + BMI + WHtR)": ("sbp", "bmi", "whtr"),
}


@dataclass(frozen=True)
class BiomarkerSpec:
    name: str
    axis: str
    transform: str  # "linear" | "log" | "log_shift"
    shift: float = 0.0
    clip_low: Optional[float] = None
    clip_high: Optional[float] = None
    description: str = ""


DEFAULT_BIOMARKER_SPECS: Tuple[BiomarkerSpec, ...] = (
    BiomarkerSpec("wbc", "Imm", "log", 0.0, 0.8, 60.0, "White blood cell count (10^9/L)"),
    BiomarkerSpec("lymph_pct", "Imm", "linear", 0.0, 2.0, 85.0, "Lymphocyte percentage (%)"),
    BiomarkerSpec("crp", "Imm", "log_shift", 0.1, 0.0, 200.0, "C-reactive protein (mg/L)"),
    BiomarkerSpec("rdw_cv", "Heme", "log", 0.0, 9.5, 32.0, "Red cell distribution width CV (%)"),
    BiomarkerSpec("mcv", "Heme", "linear", 0.0, 55.0, 125.0, "Mean corpuscular volume (fL)"),
    BiomarkerSpec("hemoglobin", "Heme", "linear", 0.0, 6.0, 21.0, "Hemoglobin (g/dL)"),
    BiomarkerSpec("platelets", "Heme", "linear", 0.0, 30.0, 800.0, "Platelet count (10^9/L)"),
    BiomarkerSpec("albumin", "Metab", "linear", 0.0, 20.0, 58.0, "Serum albumin (g/L)"),
    BiomarkerSpec("glucose", "Metab", "log", 0.0, 2.2, 35.0, "Blood glucose (mmol/L)"),
    BiomarkerSpec("alp", "Metab", "log", 0.0, 15.0, 800.0, "Alkaline phosphatase (U/L)"),
    BiomarkerSpec("hdl", "Metab", "linear", 0.0, 0.3, 4.0, "HDL cholesterol (mmol/L)"),
    BiomarkerSpec("triglycerides", "Metab", "log", 0.0, 0.2, 20.0, "Triglycerides (mmol/L)"),
    BiomarkerSpec("creatinine", "Renal", "log", 0.0, 25.0, 1200.0, "Serum creatinine (umol/L)"),
    BiomarkerSpec("sbp", "Soma", "linear", 0.0, 75.0, 240.0, "Systolic blood pressure (mmHg)"),
    BiomarkerSpec("bmi", "Soma", "linear", 0.0, 13.0, 65.0, "Body mass index (kg/m^2)"),
    BiomarkerSpec("whtr", "Soma", "linear", 0.0, 0.30, 1.05, "Waist-to-height ratio"),
)


AXES_ORDER: Tuple[str, ...] = ("Imm", "Heme", "Metab", "Renal", "Soma")


def harmonize_physiological_identities(df: pd.DataFrame, allow_leukocyte_conservation: bool = True) -> pd.DataFrame:
    """
    Apply deterministic physical & hematological conservation laws prior to inference:
      1. Exact Wintrobe identity: MCV (fL) = 1000 * MCH (pg) / MCHC (g/L) when MCV missing.
      2. Exact BMI (kg/m^2) = weight_kg / height_m^2 when BMI missing.
      3. Exact WHtR = waist_cm / (100 * height_m) when WHtR missing.
      4. Optional leukocyte conservation: derive WBC & Lymph% from absolute Neut# and Lymph#
         when differential percentages are unrecorded (can be toggled off via
         `allow_leukocyte_conservation=False` for sensitivity analyses).
    """
    out = df.copy()
    num = lambda col: pd.to_numeric(out[col], errors="coerce") if col in out.columns else pd.Series(np.nan, index=out.index)

    mcv = num("mcv")
    if mcv.isna().any() and ("mch_pg" in out.columns) and ("mchc_g_l" in out.columns):
        mch = num("mch_pg")
        mchc = num("mchc_g_l")
        derived_mcv = np.where((mch > 0) & (mchc > 100), 1000.0 * mch / mchc, np.nan)
        out["mcv"] = mcv.fillna(pd.Series(derived_mcv, index=out.index))

    bmi = num("bmi")
    if bmi.isna().any() and ("weight_kg" in out.columns) and ("height_m" in out.columns):
        wt = num("weight_kg")
        ht = num("height_m")
        derived_bmi = np.where((wt > 20) & (ht > 1.1) & (ht < 2.3), wt / (ht ** 2), np.nan)
        out["bmi"] = bmi.fillna(pd.Series(derived_bmi, index=out.index))

    whtr = num("whtr")
    if whtr.isna().any() and ("waist_cm" in out.columns) and ("height_m" in out.columns):
        wc = num("waist_cm")
        ht = num("height_m")
        derived_whtr = np.where((wc > 40) & (wc < 200) & (ht > 1.1) & (ht < 2.3), wc / (100.0 * ht), np.nan)
        out["whtr"] = whtr.fillna(pd.Series(derived_whtr, index=out.index))

    if allow_leukocyte_conservation and ("neutrophil_abs" in out.columns) and ("lymphocyte_abs" in out.columns):
        wbc = num("wbc")
        ly_pct = num("lymph_pct")
        ne = num("neutrophil_abs")
        ly = num("lymphocyte_abs")
        mono = num("monocyte_abs")
        tot_est = np.where(mono.notna() & (mono >= 0), (ne + ly + mono) / 0.97, (ne + ly) / 0.91)
        valid = (ne > 0) & (ly > 0)
        out["wbc"] = wbc.fillna(pd.Series(np.where(valid, tot_est, np.nan), index=out.index))
        wbc_final = pd.to_numeric(out["wbc"], errors="coerce")
        out["lymph_pct"] = ly_pct.fillna(
            pd.Series(np.where(valid & (wbc_final > 0), 100.0 * ly / wbc_final, np.nan), index=out.index)
        )

    return out
