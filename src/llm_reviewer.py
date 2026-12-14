import os
import json
import time
from typing import Dict, Any
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

MODEL_NAME = "gemini-3.5-flash-lite"
MAX_CHARS = 1000  # Caps token cost on very long comments
INPUT_COST_PER_1M = 0.30
OUTPUT_COST_PER_1M = 2.50

SYSTEM_PROMPT = """You are a content moderation expert for a creator platform.
Classify whether the user comment is toxic (hate speech, harassment, threats, severe insults, sexually explicit harassment, or identity attacks—including in Hinglish or other languages) or non-toxic (constructive criticism, mild sarcasm, or neutral mentions of identity groups).

Be careful NOT to flag harmless comments just because they mention an identity term (e.g., religion, race, gender, LGBTQ+) in a neutral or supportive way.

Respond ONLY with valid JSON matching this exact schema:
{
  "is_toxic": 0 or 1,
  "severity": "none" | "mild" | "severe",
  "reason": "short 5-10 word explanation"
}"""


def get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in .env file.")
    return genai.Client(api_key=api_key)


def review_with_llm(client: genai.Client, text: str, max_retries: int = 3) -> Dict[str, Any]:
    """Tier 3: Send an ambiguous comment to Gemini for nuanced review."""
    clipped_text = text[:MAX_CHARS]

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=f"Comment to moderate:\n\"\"\"{clipped_text}\"\"\"",
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    temperature=0.0,
                ),
            )
            data = json.loads(response.text)
            is_toxic = int(data.get("is_toxic", 0))
            severity = data.get("severity", "none")

            usage = response.usage_metadata
            in_tokens = getattr(usage, "prompt_token_count", 0) or 0
            out_tokens = getattr(usage, "candidates_token_count", 0) or 0
            cost_usd = (in_tokens / 1_000_000) * INPUT_COST_PER_1M + (out_tokens / 1_000_000) * OUTPUT_COST_PER_1M

            return {
                "decision": "BLOCK" if is_toxic == 1 else "ALLOW",
                "is_toxic": is_toxic,
                "severity": severity,
                "reason": data.get("reason", ""),
                "needs_human_review": severity == "severe",
                "input_tokens": in_tokens,
                "output_tokens": out_tokens,
                "cost_usd": cost_usd,
                "tier": "tier3_llm",
            }
        except Exception as e:
            if "429" in str(e) and attempt < max_retries - 1:
                wait = 5 * (attempt + 1)
                print(f"Rate limit hit, waiting {wait}s...")
                time.sleep(wait)
            else:
                # Fail-safe: queue for human review instead of silently allowing
                return {
                    "decision": "HOLD_FOR_REVIEW",
                    "is_toxic": 0,
                    "severity": "none",
                    "reason": f"llm_error: {str(e)[:60]}",
                    "needs_human_review": True,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cost_usd": 0.0,
                    "tier": "tier3_llm_error",
                }