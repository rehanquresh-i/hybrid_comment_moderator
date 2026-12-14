import os
import streamlit as st

try:
    if "GEMINI_API_KEY" in st.secrets:
        os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass

from src.pipeline import HybridModerator

st.set_page_config(page_title="Hybrid AI Comment Moderator", page_icon="🛡️", layout="centered")

@st.cache_resource
def get_moderator():
    return HybridModerator()

moderator = get_moderator()

st.title("🛡️ Hybrid AI Comment Moderator")
st.caption("3-Tier Routing: Regex Rules → TF-IDF + Logistic Regression (with OOD Gate) → Gemini 3.5 Flash-Lite")

presets = {
    "👍 Praise": "Loved this video! Your editing is getting so good.",
    "💬 Identity Term (Clean)": "As a Muslim woman, I really appreciated this discussion.",
    "😏 Sarcasm": "Oh wow, another genius opinion from someone who didn't read the article.",
    "🚨 Severe Threat": "I will kill you if you post this again.",
    "🌐 Hinglish": "bhai yee toh bhaut sahi hai",
}

st.write("**Try a preset or type your own comment:**")
cols = st.columns(len(presets))
for col, (label, sample_text) in zip(cols, presets.items()):
    if col.button(label, use_container_width=True):
        st.session_state["comment_input"] = sample_text

comment = st.text_area(
    "Comment to moderate:",
    key="comment_input",
    height=100,
    placeholder="Type any comment (English or Hinglish)...",
)

if st.button("Moderate Comment", type="primary", use_container_width=True):
    if not comment.strip():
        st.warning("Please enter a comment first.")
    else:
        with st.spinner("Routing comment through tiers..."):
            res = moderator.moderate(comment)

        decision = res["decision"]
        if decision == "ALLOW":
            st.success(f"**Decision: {decision}**")
        else:
            st.error(f"**Decision: {decision}**")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Handled By", res["tier"])
        c2.metric("Human Review", str(res["needs_human_review"]))
        c3.metric("Latency", f"{res['latency_ms']:.1f} ms")
        c4.metric("LLM Cost", f"${res.get('cost_usd', 0.0):.6f}")

        if res.get("reason"):
            st.info(f"**Reason:** {res['reason']}")

with st.expander("📊 View Benchmark Results (100-Comment Audit)"):
    st.markdown(
        "- **F1 Score:** `0.5333` (vs. `0.3429` ML-Only, `0.4516` LLM-Only)\n"
        "- **Precision:** `0.8000` | **LLM Calls:** `31 / 100` (**69% fewer**)\n"
        "- **Est. Cost / 10k Comments:** `$0.52` vs. `$1.54` (**66.2% cheaper**)\n"
        "- **Identity-Term False Positives:** Reduced by **67%** (`6 → 2`)"
    )
    if os.path.exists("results/benchmark_comparison.png"):
        st.image("results/benchmark_comparison.png", use_container_width=True)