# Input specification

Each row represents one observation. `age` is chronological age in years and
`sex_female` is 1 for female or 0 for male, as encoded in the development model.
Both columns are required. Assay columns are optional; missing values are encoded
as `NaN` or by omitting a column. A row requires at least one usable assay for an
age estimate. Non-numeric assay entries are treated as missing.

| Column | Measurement | Unit | Axis | Model clipping range |
|---|---|---|---|---|
| `wbc` | White blood cell count | 10^9/L | Imm | 0.8-60 |
| `lymph_pct` | Lymphocytes | % of white cells | Imm | 2-85 |
| `crp` | C-reactive protein | mg/L | Imm | 0-200 |
| `rdw_cv` | Red cell distribution width, coefficient of variation | % | Heme | 9.5-32 |
| `mcv` | Mean corpuscular volume | fL | Heme | 55-125 |
| `hemoglobin` | Hemoglobin | g/dL | Heme | 6-21 |
| `platelets` | Platelet count | 10^9/L | Heme | 30-800 |
| `albumin` | Serum albumin | g/L | Metab | 20-58 |
| `glucose` | Blood glucose | mmol/L | Metab | 2.2-35 |
| `alp` | Alkaline phosphatase | U/L | Metab | 15-800 |
| `hdl` | HDL cholesterol | mmol/L | Metab | 0.3-4 |
| `triglycerides` | Triglycerides | mmol/L | Metab | 0.2-20 |
| `creatinine` | Serum creatinine | micromol/L | Renal | 25-1200 |
| `sbp` | Systolic blood pressure | mmHg | Soma | 75-240 |
| `bmi` | Body mass index | kg/m^2 | Soma | 13-65 |
| `whtr` | Waist-to-height ratio | dimensionless | Soma | 0.30-1.05 |

These are numerical clipping limits used by the fitted model, not reference
intervals or treatment targets. Positive values outside a limit are clipped;
zero and negative values are missing except that CRP can be zero. Missingness is
established before clipping. Units must be converted before calling the package.
For example, hemoglobin in g/L must be divided by 10, and albumin in g/dL must be
multiplied by 10.

CRP is historically aligned to the NHANES III detection limit: values below
3 mg/L are replaced by 3/sqrt(2) mg/L before transformation. Creatinine must use
the assay scale appropriate to the model; the package does not identify a
laboratory's calibration from the number alone.

## Optional derived measurements

`harmonize_physiological_identities` fills missing values only. A directly
recorded target value is retained.

| Optional columns | Derived column | Rule |
|---|---|---|
| `mch_pg`, `mchc_g_l` | `mcv` | 1000 * MCH / MCHC, with positive MCH and MCHC >100 g/L |
| `weight_kg`, `height_m` | `bmi` | weight / height^2, for weight >20 kg and 1.1 < height <2.3 m |
| `waist_cm`, `height_m` | `whtr` | waist / (100 * height), for 40 < waist <200 cm and 1.1 < height <2.3 m |
| `neutrophil_abs`, `lymphocyte_abs`, optional `monocyte_abs` | `wbc`, `lymph_pct` | Approximate leukocyte reconstruction, using absolute counts in 10^9/L |

The leukocyte rule uses (neutrophils + lymphocytes + monocytes)/0.97 when
monocytes are available and non-negative, otherwise
(neutrophils + lymphocytes)/0.91. Lymphocyte percentage is then 100 times the
absolute lymphocyte count divided by WBC. These fraction assumptions make the
leukocyte rule an approximation. Disable it with
`allow_leukocyte_conservation=False` in `predict` when direct counts are required.

## Longitudinal and outcome data

Longitudinal methods additionally require a participant identifier (`sid` by
default) and observation time (`calendar` by default), in years on a common
numeric scale. Two-visit data must have unique identifiers within each visit.
Multiwave data must have one row per participant and time.

Survival methods take positive follow-up time `t`, event indicator `e` (0 or 1),
and optional cluster, weight and cause columns. Keep the original assay columns
alongside score columns when evaluating direct organ support. Cluster identifiers
must represent the sampling or dependence structure of the analysis.
