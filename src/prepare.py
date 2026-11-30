"""Split data/raw/cancer.csv into data/processed/train.csv and test.csv.

The split uses the stable row id, not a random shuffle. A row is in the test set in EVERY data version,
so a model trained on v1 never sees rows that are in v2's test set (no leakage when comparing models).
"""

from pathlib import Path
import pandas as pd
import yaml

RAW = Path("data/raw/cancer.csv")
OUT_DIR = Path("data/processed")

def main() -> None:
    params = yaml.safe_load(open("params.yaml"))["prepare"]
    df = pd.read_csv(RAW)
    is_test = (df["id"] * 2654435761 % 2**32) / 2**32 < params["test_size"]  # deterministic hash of id
    train, test = df[~is_test].drop(columns="id"), df[is_test].drop(columns="id")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT_DIR / "train.csv", index=False)
    test.to_csv(OUT_DIR / "test.csv", index=False)
    print(f"train: {len(train):,} rows, test: {len(test):,} rows")

if __name__ == "__main__":
    main()
