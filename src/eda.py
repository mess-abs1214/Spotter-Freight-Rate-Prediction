from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA = PROJECT_ROOT / "data"

REPORT = PROJECT_ROOT / "reports"
FIGURES = REPORT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)


df = pd.read_csv(DATA / "train_test.csv")


print("=" * 80)
print("DATASET SHAPE")
print(df.shape)

print("=" * 80)
print("\nCOLUMN TYPES")
print(df.dtypes)

print("=" * 80)
print("\nFIRST FIVE ROWS")
print(df.head())

print("=" * 80)
print("\nMISSING VALUES")
print(df.isnull().sum())

print("=" * 80)
print("\nDESCRIPTIVE STATISTICS")
print(df.describe(include="all"))

print("=" * 80)
print("\nUNIQUE VALUES")

for col in ["pickup", "delivery", "equipment"]:
    print(f"{col}: {df[col].nunique()}")

print("=" * 80)
print("\nDATE RANGE")

df["date"] = pd.to_datetime(df["date"])

print(df["date"].min())
print(df["date"].max())


###########################################################################
# HISTOGRAM OF TARGET
###########################################################################

plt.figure(figsize=(8,5))
df["posted_rate"].hist(bins=50)

plt.title("Posted Rate Distribution")

plt.xlabel("Rate")

plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(FIGURES / "posted_rate_distribution.png")

plt.close()


###########################################################################
# DISTANCE VS RATE
###########################################################################

plt.figure(figsize=(8,6))

plt.scatter(
    df["distance"],
    df["posted_rate"],
    alpha=0.2,
    s=10
)

plt.xlabel("Distance")

plt.ylabel("Posted Rate")

plt.title("Distance vs Posted Rate")

plt.tight_layout()

plt.savefig(FIGURES / "distance_vs_rate.png")

plt.close()


###########################################################################
# EQUIPMENT COUNT
###########################################################################

plt.figure(figsize=(8,5))

df["equipment"].value_counts().plot(kind="bar")

plt.title("Equipment Distribution")

plt.tight_layout()

plt.savefig(FIGURES / "equipment_distribution.png")

plt.close()


###########################################################################
# CORRELATION
###########################################################################

numeric = df.select_dtypes(include="number")

corr = numeric.corr()

print("="*80)

print("\nCORRELATION WITH TARGET")

print(corr["posted_rate"].sort_values(ascending=False))