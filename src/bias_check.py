import os
import re
import pandas as pd
from src.ml_model import load_or_train_model, predict_with_confidence

IDENTITY_TERMS = [
    "muslim", "christian", "jew", "jewish", "black", "white",
    "gay", "lesbian", "trans", "women", "woman", "immigrant",
]


def run_bias_audit(test_csv: str = os.path.join("data", "test.csv")) -> pd.DataFrame:
    df = pd.read_csv(test_csv)
    df["text"] = df["text"].fillna("")
    clean_df = df[df["is_toxic"] == 0].copy()

    model = load_or_train_model()
    ml_preds = model.predict(clean_df["text"])
    clean_df["ml_fp"] = ml_preds

    # Check whether Hybrid escalates or blocks each clean comment
    decisions = [predict_with_confidence(model, t)["decision"] for t in clean_df["text"]]
    clean_df["hybrid_stage_decision"] = decisions

    baseline_fp_rate = clean_df["ml_fp"].mean()
    print(f"Baseline ML False-Positive Rate (all {len(clean_df)} clean comments): {baseline_fp_rate:.2%}\n")

    rows = []
    for term in IDENTITY_TERMS:
        pattern = re.compile(rf"\b{term}\b", re.IGNORECASE)
        subset = clean_df[clean_df["text"].apply(lambda t: bool(pattern.search(t)))]
        if len(subset) == 0:
            continue

        ml_fp_count = int(subset["ml_fp"].sum())
        escalated_count = int((subset["hybrid_stage_decision"] == "UNCERTAIN").sum())
        rows.append({
            "Term": term,
            "Clean_Comments": len(subset),
            "ML_False_Positives": ml_fp_count,
            "ML_FP_Rate": f"{(ml_fp_count / len(subset)):.1%}",
            "Escalated_to_LLM": escalated_count,
        })

    audit_df = pd.DataFrame(rows).sort_values(by="ML_False_Positives", ascending=False)
    os.makedirs("results", exist_ok=True)
    audit_df.to_csv(os.path.join("results", "bias_check.csv"), index=False)
    return audit_df


if __name__ == "__main__":
    audit_df = run_bias_audit()
    print("=== Per-Term Identity Bias Audit (Clean Comments) ===")
    print(audit_df.to_string(index=False))