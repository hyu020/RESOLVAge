"""Score synthetic clinical panels and evaluate policy-bound next-assay rankings."""
from pathlib import Path

import pandas as pd
from resolvage import RESOLVAgeEngine
from resolvage.adapt import START_TRIAGE


def main():
    patients = pd.read_csv(Path(__file__).with_name("synthetic_panels.csv"))
    engine = RESOLVAgeEngine.load_default()
    scores = engine.predict(patients.iloc[:5])
    print(scores[["resolv_age", "resolv_delta_age", "resolv_ici"]].round(3))

    available = patients[["age", "sex_female", *START_TRIAGE]]
    triage_scores = engine.predict(available, horizons_years=(), uncertainty_mode="exact_second_moment")
    example_index = (triage_scores.resolv_delta_age - 5.0).abs().idxmin()
    partial = available.loc[example_index]
    recommendations = engine.recommend_next_assays(patient_row=partial)
    print(recommendations[["candidate_biomarker", "expected_pflip_reduction_per_cost"]])
    print(
        "Policy status:",
        recommendations.attrs["status"],
        "| calibrated lambda:",
        recommendations.attrs["lam_certified"],
        "| estimated decision disagreement:",
        round(recommendations.attrs["p_flip"], 4),
    )


if __name__ == "__main__":
    main()
