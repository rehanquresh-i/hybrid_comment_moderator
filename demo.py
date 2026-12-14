from src.pipeline import HybridModerator

moderator = HybridModerator()
print("\n=== Hybrid Comment Moderator (Interactive Demo) ===")
print("Type a comment to test, or 'quit' to exit.\n")

while True:
    comment = input("Comment > ").strip()
    if comment.lower() in {"quit", "exit", "q"}:
        break
    if not comment:
        continue

    res = moderator.moderate(comment)
    print(f"  Decision     : {res['decision']}")
    print(f"  Handled By   : {res['tier']}")
    print(f"  Human Review : {res['needs_human_review']}")
    print(f"  Latency      : {res['latency_ms']:.1f} ms")
    print(f"  LLM Cost     : ${res.get('cost_usd', 0.0):.6f}")
    if res.get("reason"):
        print(f"  Reason       : {res['reason']}")
    print()