import os
import pandas as pd
from datasets import load_dataset

DATA_DIR = "data"
TRAIN_SIZE = 20000
TEST_SIZE = 2000


def fetch_and_save_split(split_name: str, limit: int, output_path: str) -> pd.DataFrame:
    print(f"Streaming {limit} rows from '{split_name}' split...")
    dataset = load_dataset("google/civil_comments", split=split_name, streaming=True)

    rows = []
    for i, row in enumerate(dataset):
        if i >= limit:
            break
        rows.append({
            "text": row["text"],
            "toxicity": row["toxicity"],
            "severe_toxicity": row["severe_toxicity"],
            "obscene": row["obscene"],
            "threat": row["threat"],
            "insult": row["insult"],
            "identity_attack": row["identity_attack"],
            "sexual_explicit": row["sexual_explicit"],
            # Binary ground-truth label: toxic if >= 50% of annotators flagged it
            "is_toxic": int(row["toxicity"] >= 0.5),
            # Flag for identity-term / identity-attack evaluation later
            "is_identity_attack": int(row["identity_attack"] >= 0.5),
            "is_threat": int(row["threat"] >= 0.5),
        })

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} rows to {output_path}")
    return df


def print_eda(df: pd.DataFrame, name: str) -> None:
    print(f"\n--- {name} Summary ---")
    print(f"Total comments: {len(df)}")
    print(f"Toxic comments (toxicity >= 0.5): {df['is_toxic'].sum()} ({df['is_toxic'].mean():.2%})")
    print(f"Threats: {df['is_threat'].sum()} | Identity attacks: {df['is_identity_attack'].sum()}")
    print("\nSample toxic comment:")
    toxic_sample = df[df["is_toxic"] == 1]["text"].iloc[0]
    print(f"  {toxic_sample[:150]}...")
    print("Sample non-toxic comment:")
    clean_sample = df[df["is_toxic"] == 0]["text"].iloc[0]
    print(f"  {clean_sample[:150]}...")


if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    train_df = fetch_and_save_split("train", TRAIN_SIZE, os.path.join(DATA_DIR, "train.csv"))
    test_df = fetch_and_save_split("validation", TEST_SIZE, os.path.join(DATA_DIR, "test.csv"))

    print_eda(train_df, "Train Set")
    print_eda(test_df, "Test Set")