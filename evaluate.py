import os
import re
import json
import time
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix

from src.ml_model import load_or_train_model
from src.llm_reviewer import get_client, review_with_llm
from src.pipeline import HybridModerator

SAMPLE_SIZE = 100
FREE_TIER_DELAY_SEC = 4.1
CACHE_PATH = os.path.join("data", "llm_cache.jsonl")

IDENTITY_REGEX = re.compile(
    r"\b(muslim|christian|jew|jewish|black|white|gay|lesbian|trans|transgender|"
    r"women|woman|immigrant|asian|hispanic|latino|lgbtq)\b",
    re.IGNORECASE,
)


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_cache() -> dict:
    cache = {}
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    cache[item["hash"]] = item
    return cache


def append_cache(key: str, result: dict, latency_ms: float) -> None:
    record = {"hash": key, "latency_ms": latency_ms, **result}
    with open(CACHE_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def build_stratified_sample(test_csv: str, n: int = SAMPLE_SIZE) -> pd.DataFrame:
    df = pd.read_csv(test_csv)
    df["text"] = df["text"].fillna("")
    df["has_identity_term"] = df["text"].apply(lambda t: bool(IDENTITY_REGEX.search(t)))

    toxic_sample = df[df["is_toxic"] == 1].sample(min(20, (df["is_toxic"] == 1).sum()), random_state=42)
    identity_clean = df[(df["is_toxic"] == 0) & (df["has_identity_term"])].sample(
        min(30, ((df["is_toxic"] == 0) & (df["has_identity_term"])).sum()), random_state=42
    )
    remaining_n = n - len(toxic_sample) - len(identity_clean)
    other_clean = df.drop(toxic_sample.index).drop(identity_clean.index)
    other_sample = other_clean[other_clean["is_toxic"] == 0].sample(remaining_n, random_state=42)

    return pd.concat([toxic_sample, identity_clean, other_sample]).sample(frac=1, random_state=42).reset_index(drop=True)


def compute_metrics(name: str, y_true, y_pred, latencies_ms, llm_calls, total_cost_usd, has_identity) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    identity_fp = int(sum((yt == 0) and (yp == 1) and id_flag for yt, yp, id_flag in zip(y_true, y_pred, has_identity)))
    projected_10k_cost = (total_cost_usd / len(y_true)) * 10_000

    return {
        "System": name,
        "F1_Score": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "False_Positives": int(fp),
        "False_Negatives": int(fn),
        "Identity_Term_FP": identity_fp,
        "Avg_Latency_ms": round(float(np.mean(latencies_ms)), 1),
        "LLM_Calls": int(llm_calls),
        "Est_Cost_10k_USD": round(projected_10k_cost, 2),
    }


def save_chart(summary_df: pd.DataFrame, out_path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    systems = summary_df["System"]
    colors = ["#4C78A8", "#F58518", "#54A24B"]

    axes[0].bar(systems, summary_df["F1_Score"], color=colors)
    axes[0].set_title("F1 Score (Higher is Better)")
    axes[0].set_ylim(0, 1.0)
    for i, v in enumerate(summary_df["F1_Score"]):
        axes[0].text(i, v + 0.02, f"{v:.2f}", ha="center", fontweight="bold")

    axes[1].bar(systems, summary_df["Identity_Term_FP"], color=colors)
    axes[1].set_title("Identity-Term False Positives (Lower is Better)")
    for i, v in enumerate(summary_df["Identity_Term_FP"]):
        axes[1].text(i, v + 0.1, str(v), ha="center", fontweight="bold")

    axes[2].bar(systems, summary_df["Est_Cost_10k_USD"], color=colors)
    axes[2].set_title("Est. Cost per 10k Comments (USD)")
    for i, v in enumerate(summary_df["Est_Cost_10k_USD"]):
        axes[2].text(i, v + 0.05, f"${v:.2f}", ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved chart to {out_path}")


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    cache = load_cache()
    print(f"Loaded {len(cache)} cached LLM responses from {CACHE_PATH}")

    sample_df = build_stratified_sample(os.path.join("data", "test.csv"), SAMPLE_SIZE)
    y_true = sample_df["is_toxic"].tolist()
    has_identity = sample_df["has_identity_term"].tolist()
    texts = sample_df["text"].tolist()

    # 1. ML-Only
    print("Running 1/3: ML-Only...")
    ml_model = load_or_train_model()
    ml_preds, ml_latencies = [], []
    for text in texts:
        t0 = time.perf_counter()
        ml_preds.append(int(ml_model.predict([text])[0]))
        ml_latencies.append((time.perf_counter() - t0) * 1000)

    # 2. LLM-Only (uses JSONL cache to save free-tier quota)
    print(f"Running 2/3: LLM-Only on {len(texts)} comments...")
    llm_client = get_client()
    llm_preds, llm_latencies, llm_total_cost = [], [], 0.0
    for idx, text in enumerate(texts, 1):
        key = text_hash(text)
        if key in cache and cache[key].get("tier") == "tier3_llm":
            res = cache[key]
            lat = res["latency_ms"]
        else:
            t0 = time.perf_counter()
            res = review_with_llm(llm_client, text)
            lat = (time.perf_counter() - t0) * 1000
            if res.get("tier") == "tier3_llm":
                append_cache(key, res, lat)
                cache[key] = {"hash": key, "latency_ms": lat, **res}
            time.sleep(FREE_TIER_DELAY_SEC)

        llm_latencies.append(lat)
        llm_preds.append(res["is_toxic"])
        llm_total_cost += res.get("cost_usd", 0.0)
        if idx % 20 == 0:
            print(f"  LLM-Only progress: {idx}/{len(texts)}")

    # 3. Hybrid System (uses cache for Tier 3 calls)
    print(f"Running 3/3: Hybrid System on {len(texts)} comments...")
    hybrid = HybridModerator()
    hyb_preds, hyb_latencies, hyb_llm_calls, hyb_cost, hyb_human_reviews = [], [], 0, 0.0, 0
    for text in texts:
        t0 = time.perf_counter()
        from src.rules import apply_rules
        from src.ml_model import predict_with_confidence

        r1 = apply_rules(text)
        if r1["decision"] != "UNCERTAIN":
            res = r1
            res["latency_ms"] = (time.perf_counter() - t0) * 1000
            res["llm_called"] = False
            res["cost_usd"] = 0.0
        else:
            r2 = predict_with_confidence(hybrid.ml_model, text, hybrid.low_threshold, hybrid.high_threshold)
            if r2["decision"] != "UNCERTAIN":
                res = r2
                res["latency_ms"] = (time.perf_counter() - t0) * 1000
                res["llm_called"] = False
                res["cost_usd"] = 0.0
            else:
                key = text_hash(text)
                if key in cache and cache[key].get("tier") == "tier3_llm":
                    res = dict(cache[key])
                    res["latency_ms"] = ((time.perf_counter() - t0) * 1000) + res["latency_ms"]
                else:
                    res = review_with_llm(llm_client, text)
                    res["latency_ms"] = (time.perf_counter() - t0) * 1000
                    if res.get("tier") == "tier3_llm":
                        append_cache(key, res, res["latency_ms"])
                    time.sleep(FREE_TIER_DELAY_SEC)
                res["llm_called"] = True

        hyb_preds.append(res["is_toxic"])
        hyb_latencies.append(res["latency_ms"])
        hyb_cost += res.get("cost_usd", 0.0)
        if res.get("needs_human_review"):
            hyb_human_reviews += 1
        if res.get("llm_called"):
            hyb_llm_calls += 1

    summary_rows = [
        compute_metrics("ML-Only", y_true, ml_preds, ml_latencies, 0, 0.0, has_identity),
        compute_metrics("LLM-Only", y_true, llm_preds, llm_latencies, len(texts), llm_total_cost, has_identity),
        compute_metrics("Hybrid", y_true, hyb_preds, hyb_latencies, hyb_llm_calls, hyb_cost, has_identity),
    ]
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join("results", "benchmark_summary.csv"), index=False)

    print("\n=== BENCHMARK COMPARISON (100-Comment Stratified Audit) ===")
    print(summary_df.to_string(index=False))
    print(f"\nHybrid comments flagged for Human Review: {hyb_human_reviews} / {len(texts)}")

    save_chart(summary_df, os.path.join("results", "benchmark_comparison.png"))