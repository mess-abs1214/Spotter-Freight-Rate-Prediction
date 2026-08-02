from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def inspect_csv(filename: str) -> None:
    """Load a CSV file and print basic validation information."""

    file_path = DATA_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    dataframe = pd.read_csv(file_path)

    print("=" * 70)
    print(f"File: {filename}")
    print(f"Rows: {len(dataframe):,}")
    print(f"Columns: {len(dataframe.columns)}")
    print(f"Column names: {list(dataframe.columns)}")
    print(f"Total missing values: {dataframe.isna().sum().sum():,}")


def main() -> None:
    files = [
        "train_test.csv",
        "validation.csv",
        "validation_predictions_template.csv",
        "december_chart_inputs.csv",
    ]

    for filename in files:
        inspect_csv(filename)

    print("=" * 70)
    print("All assessment files were loaded successfully.")


if __name__ == "__main__":
    main()