# Hybrid AI Comment Moderation System

A cost-aware, 3-tier content moderation pipeline built to handle high-volume creator and community platforms (10,000+ comments/day) without sending every message to an expensive LLM or over-blocking harmless comments with brittle keyword filters.

---

## Why Hybrid Moderation?

At 10,000+ comments per day, single-method moderation breaks down:
- **Keyword / Rule Filters Alone:** Fast and free, but miss sarcasm, implicit harassment, and context—while falsely blocking harmless discussions.
- **Traditional ML Alone:** Handles clear cases in ~1 ms, but struggles with nuanced/sarcastic comments, fails on out-of-distribution (OOD) languages like Hinglish, and heavily over-flags harmless comments mentioning identity terms.
- **LLM-Only:** Accurate and context-aware, but slow (~1.16s/comment) and expensive at scale.

This project routes each comment through **three progressively stronger tiers**, escalating to the LLM *only* when faster local tiers are uncertain—and flagging severe violations for **human-in-the-loop review** before any account penalty is issued.

---

## System Architecture

```mermaid
flowchart LR
    A[Incoming Comment] --> B[Tier 1: Regex Rules]
    B -->|Threat / Spam / Hinglish Abuse| C[BLOCK + Human Review]
    B -->|Uncertain| D[Tier 2: TF-IDF + Logistic Regression]
    D -->|p >= 0.80| C
    D -->|p <= 0.25 & Known Vocab| E[ALLOW]
    D -->|0.25 < p < 0.80 or OOD Vocab| F[Tier 3: Gemini 3.5 Flash-Lite]
    F -->|Clean / Mild| E
    F -->|Toxic| G{Severe?}
    G -->|Yes| C
    G -->|No| H[BLOCK]
    F -->|API Error| I[HOLD_FOR_REVIEW]