
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "datasets" / "Crop_recommendation.csv"

df = pd.read_csv(DATASET_PATH)

print("Dataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nCrop Distribution:")
print(df["Crop"].value_counts())

print("\nStatistical Summary:")
print(df.describe())


import matplotlib.pyplot as plt
import seaborn as sns

# 1. Crop distribution
plt.figure(figsize=(14, 6))
sns.countplot(data=df, x="Crop", order=df["Crop"].value_counts().index)
plt.xticks(rotation=90)
plt.title("Crop Class Distribution")
plt.tight_layout()
plt.show()

# 2. Feature distributions
df.hist(figsize=(14, 10), bins=20)
plt.suptitle("Feature Distributions")
plt.tight_layout()
plt.show()

# 3. Correlation heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(
    df.drop(columns=["Crop"]).corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.show()

# 4. Boxplots to identify outliers
plt.figure(figsize=(14, 7))
sns.boxplot(data=df.drop(columns=["Crop"]))
plt.xticks(rotation=45)
plt.title("Feature Outlier Analysis")
plt.tight_layout()
plt.show()

