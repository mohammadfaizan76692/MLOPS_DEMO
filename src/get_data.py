import argparse

from pathlib import Path

from sklearn.datasets import load_breast_cancer

## binary classification dataset
OUT = Path("data/raw/cancer.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fraction", type = float,default = 1.0, help ="share of rows")
    fraction = parser.parse_args().fraction
    data = load_breast_cancer(as_frame=True).frame
    data.insert(0, "id", range(len(data)))

    if fraction < 1.0:
        data = data.sample(frac=fraction, random_state=42)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUT, index=False)

    print(f"Total data rows: {len(data)}")
    print(f"Total columns: {len(data.columns)}")
    print(f"unique target: {data['target'].unique()}")

if __name__=='__main__':
    main()