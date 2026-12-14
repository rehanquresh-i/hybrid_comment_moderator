import os
import time
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, f1_score

MODEL_PATH = os.path.join("models", "toxicity_lr.joblib")


def train_model(train_csv: str = os.path.join("data", "train.csv")) -> Pipeline:
    df = pd.read_csv(train_csv)
    df["text"] = df["text"].fillna("")

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=50000,
            min_df=2,
            ngram_range=(1, 2),
            stop_words="english",
            strip_accents="unicode",
            sublinear_tf=True,
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=4.0,
            random_state=42,
        )),
    ])

    start = time.time()
    pipeline.fit(df["text"], df["is_toxic"])
    print(f"Trained TF-IDF + LogisticRegression in {time.time() - start:.2f}s")

    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")
    return pipeline


def load_or_train_model() -> Pipeline:
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return train_model()


def predict_with_confidence(
    model: Pipeline,
    text: str,
    low_threshold: float = 0.25,
    high_threshold: float = 0.80,
) -> dict:
    """Tier 2: Traditional ML classifier with confidence + OOD vocabulary routing."""
    tfidf = model.named_steps["tfidf"]
    analyzer = tfidf.build_analyzer()
    tokens = analyzer(text)
    known_tokens = sum(1 for t in tokens if t in tfidf.vocabulary_)

    # Out-of-distribution check: if mostly unknown words (e.g., Hinglish/slang), escalate to LLM
    if len(tokens) >= 2 and (known_tokens / len(tokens)) < 0.40:
        return {
            "decision": "UNCERTAIN",
            "is_toxic": None,
            "prob_toxic": 0.5,
            "needs_human_review": False,
            "tier": "tier2_ml_ood",
        }

    prob_toxic = float(model.predict_proba([text])[0][1])

    if prob_toxic >= high_threshold:
        return {
            "decision": "BLOCK",
            "is_toxic": 1,
            "prob_toxic": prob_toxic,
            "needs_human_review": prob_toxic >= 0.90,
            "tier": "tier2_ml",
        }
    elif prob_toxic <= low_threshold:
        return {
            "decision": "ALLOW",
            "is_toxic": 0,
            "prob_toxic": prob_toxic,
            "needs_human_review": False,
            "tier": "tier2_ml",
        }
    else:
        return {
            "decision": "UNCERTAIN",
            "is_toxic": None,
            "prob_toxic": prob_toxic,
            "needs_human_review": False,
            "tier": "tier2_ml_ambiguous",
        }


if __name__ == "__main__":
    model = train_model()
    test_df = pd.read_csv(os.path.join("data", "test.csv"))
    test_df["text"] = test_df["text"].fillna("")

    preds = model.predict(test_df["text"])
    probs = model.predict_proba(test_df["text"])[:, 1]

    print("\n--- Tuned Standalone ML Model (Test Set) ---")
    print(classification_report(test_df["is_toxic"], preds, target_names=["Clean", "Toxic"]))
    print(f"F1 Score (Toxic): {f1_score(test_df['is_toxic'], preds):.4f}")

    ambiguous_count = ((probs > 0.25) & (probs < 0.80)).sum()
    print(f"Ambiguous comments (0.25 < p < 0.80) routed to LLM: {ambiguous_count} / {len(test_df)} ({ambiguous_count/len(test_df):.1%})")