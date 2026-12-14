import time
from typing import Dict, Any
from src.rules import apply_rules
from src.ml_model import load_or_train_model, predict_with_confidence
from src.llm_reviewer import get_client, review_with_llm


class HybridModerator:
    def __init__(self, low_threshold: float = 0.25, high_threshold: float = 0.80):
        self.ml_model = load_or_train_model()
        self.llm_client = get_client()
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold

    def moderate(self, text: str) -> Dict[str, Any]:
        start = time.perf_counter()

        # Tier 1: Rules
        r1 = apply_rules(text)
        if r1["decision"] != "UNCERTAIN":
            r1["latency_ms"] = (time.perf_counter() - start) * 1000
            r1["llm_called"] = False
            r1["cost_usd"] = 0.0
            return r1

        # Tier 2: Traditional ML
        r2 = predict_with_confidence(
            self.ml_model, text, self.low_threshold, self.high_threshold
        )
        if r2["decision"] != "UNCERTAIN":
            r2["latency_ms"] = (time.perf_counter() - start) * 1000
            r2["llm_called"] = False
            r2["cost_usd"] = 0.0
            return r2

        # Tier 3: Gemini LLM for ambiguous cases
        r3 = review_with_llm(self.llm_client, text)
        r3["latency_ms"] = (time.perf_counter() - start) * 1000
        r3["llm_called"] = True
        r3["ml_prob"] = r2["prob_toxic"]
        return r3


if __name__ == "__main__":
    moderator = HybridModerator()
    samples = [
        "Loved this video! Your editing is getting so good.",
        "I disagree with your take on taxes, the math feels off.",
        "I will kill you if you post this again.",
        "As a Muslim woman, I really appreciated this discussion.",
        "Oh wow, another genius opinion from someone who didn't read the article.",
    ]

    print("\n--- Hybrid Moderation Smoke Test ---")
    for comment in samples:
        res = moderator.moderate(comment)
        print(
            f"[{res['tier']}] {res['decision']} | HumanReview={res['needs_human_review']} "
            f"| {res['latency_ms']:.1f}ms | Comment: {comment[:55]}..."
        )