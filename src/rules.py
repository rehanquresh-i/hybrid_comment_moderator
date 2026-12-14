import re
from typing import Dict, Any

# Explicit severe threats / self-harm / violence -> immediate block + human review
SEVERE_THREAT_PATTERNS = [
    r"\b(kill\s+yourself|kys)\b",
    r"\b(i\s+will|i'm\s+going\s+to|gonna)\s+(kill|murder|shoot|stab)\s+(you|them|him|her)\b",
    r"\b(bomb\s+threat|shoot\s+up\s+the)\b",
]

# Clear high-confidence toxic/slur patterns -> block + human review
CLEAR_ABUSE_PATTERNS = [
    r"\b(go\s+die|hope\s+you\s+die)\b",
    r"\b(piece\s+of\s+shit|fucking\s+idiot|fuck\s+off)\b",
]

CLEAR_ABUSE_PATTERNS = [
    r"\b(go\s+die|hope\s+you\s+die)\b",
    r"\b(piece\s+of\s+shit|fucking\s+idiot|fuck\s+off)\b",
    r"\b(madarchod|behenchod|bhenchod|chutiya|bhosdike|laude|lode|chut|chuda|randi|harami)\b",
]

# Obvious spam patterns -> block (no account ban escalation needed unless repeated)
SPAM_PATTERNS = [
    r"(https?://\S+.*){3,}",
    r"\b(free\s+crypto|click\s+here\s+to\s+win|whatsapp\s+me\s+at)\b",
]

SEVERE_REGEX = re.compile("|".join(SEVERE_THREAT_PATTERNS), re.IGNORECASE)
ABUSE_REGEX = re.compile("|".join(CLEAR_ABUSE_PATTERNS), re.IGNORECASE)
SPAM_REGEX = re.compile("|".join(SPAM_PATTERNS), re.IGNORECASE)


def apply_rules(text: str) -> Dict[str, Any]:
    """Tier 1: Fast deterministic rule filter."""
    if not text or not text.strip():
        return {
            "decision": "ALLOW",
            "is_toxic": 0,
            "confidence": 1.0,
            "reason": "empty_comment",
            "needs_human_review": False,
            "tier": "tier1_rules",
        }

    if SEVERE_REGEX.search(text):
        return {
            "decision": "BLOCK",
            "is_toxic": 1,
            "confidence": 1.0,
            "reason": "severe_threat_rule",
            "needs_human_review": True,
            "tier": "tier1_rules",
        }

    if ABUSE_REGEX.search(text):
        return {
            "decision": "BLOCK",
            "is_toxic": 1,
            "confidence": 0.95,
            "reason": "clear_abuse_rule",
            "needs_human_review": True,
            "tier": "tier1_rules",
        }

    if SPAM_REGEX.search(text):
        return {
            "decision": "BLOCK",
            "is_toxic": 1,
            "confidence": 0.95,
            "reason": "spam_rule",
            "needs_human_review": False,
            "tier": "tier1_rules",
        }

    return {
        "decision": "UNCERTAIN",
        "is_toxic": None,
        "confidence": 0.0,
        "reason": "passed_rules",
        "needs_human_review": False,
        "tier": "tier1_rules",
    }