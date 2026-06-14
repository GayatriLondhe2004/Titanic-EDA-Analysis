"""
TASK 3: Data Analysis & Exploratory Data Analysis (EDA)
=========================================================
This project demonstrates:
  1. Loading & cleaning a dataset
  2. Performing EDA with statistics
  3. Creating visualizations (matplotlib + seaborn)
  4. Identifying trends, patterns, and insights
  5. Generating an analytical report (text file)

Dataset: Titanic (built-in with seaborn — no download needed!)
You can swap this with any CSV dataset.

Requirements:
    pip install pandas numpy matplotlib seaborn

Run:
    python task3_eda.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────
# STEP 1: Load Dataset
# ─────────────────────────────────────────
print("\n" + "="*55)
print("  📊  STEP 1: Loading Dataset")
print("="*55)

# Using Titanic dataset (no CSV needed)
df = sns.load_dataset("titanic")
print(f"Dataset shape: {df.shape[0]} rows × {df.shape[1]} columns")
print("\nFirst 5 rows:")
print(df.head())

# ─────────────────────────────────────────
# STEP 2: Data Cleaning & Preprocessing
# ─────────────────────────────────────────
print("\n" + "="*55)
print("  🧹  STEP 2: Data Cleaning")
print("="*55)

print("\nMissing values:")
print(df.isnull().sum())

# Fill missing age with median
df["age"].fillna(df["age"].median(), inplace=True)

# Fill missing embarked with mode
df["embarked"].fillna(df["embarked"].mode()[0], inplace=True)

# Drop deck column (too many nulls)
df.drop(columns=["deck"], inplace=True)

# Drop remaining rows with nulls
df.dropna(inplace=True)

print(f"\n✅ After cleaning: {df.shape[0]} rows × {df.shape[1]} columns")
print("\nData types:")
print(df.dtypes)

# ─────────────────────────────────────────
# STEP 3: Statistical Summary (EDA)
# ─────────────────────────────────────────
print("\n" + "="*55)
print("  📈  STEP 3: Statistical Summary")
print("="*55)

print("\nDescriptive Statistics:")
print(df.describe())

print("\nCategorical Value Counts:")
for col in ["survived", "pclass", "sex", "embarked"]:
    print(f"\n--- {col} ---")
    print(df[col].value_counts())

# ─────────────────────────────────────────
# STEP 4: Visualizations
# ─────────────────────────────────────────
print("\n" + "="*55)
print("  🎨  STEP 4: Generating Visualizations")
print("="*55)

sns.set_style("whitegrid")
fig, axes = plt.subplots(3, 2, figsize=(14, 16))
fig.suptitle("Titanic EDA — Insights Dashboard", fontsize=16, fontweight="bold", y=1.01)

# 1. Survival Count
sns.countplot(x="survived", data=df, palette=["#e74c3c","#2ecc71"], ax=axes[0,0])
axes[0,0].set_title("1. Survival Count")
axes[0,0].set_xticklabels(["Not Survived (0)", "Survived (1)"])
axes[0,0].set_xlabel("")

# 2. Survival by Gender
sns.countplot(x="sex", hue="survived", data=df, palette=["#e74c3c","#2ecc71"], ax=axes[0,1])
axes[0,1].set_title("2. Survival by Gender")
axes[0,1].legend(["Not Survived", "Survived"])

# 3. Age Distribution
axes[1,0].hist(df["age"], bins=30, color="#3498db", edgecolor="white")
axes[1,0].set_title("3. Age Distribution")
axes[1,0].set_xlabel("Age")
axes[1,0].set_ylabel("Frequency")

# 4. Fare Distribution by Class
sns.boxplot(x="pclass", y="fare", data=df, palette="Set2", ax=axes[1,1])
axes[1,1].set_title("4. Fare by Passenger Class")
axes[1,1].set_xlabel("Passenger Class")

# 5. Survival Rate by Class
survival_by_class = df.groupby("pclass")["survived"].mean().reset_index()
sns.barplot(x="pclass", y="survived", data=survival_by_class,
            palette="viridis", ax=axes[2,0])
axes[2,0].set_title("5. Survival Rate by Class")
axes[2,0].set_ylabel("Survival Rate")
axes[2,0].set_ylim(0, 1)

# 6. Correlation Heatmap
num_cols = df.select_dtypes(include=[np.number])
corr = num_cols.corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, ax=axes[2,1], cbar_kws={"shrink": 0.8})
axes[2,1].set_title("6. Correlation Heatmap")

plt.tight_layout()
plt.savefig("task3_eda_report.png", dpi=150, bbox_inches="tight")
print("✅ Visualization saved: task3_eda_report.png")
plt.show()

# ─────────────────────────────────────────
# STEP 5: Insights & Analytical Report
# ─────────────────────────────────────────
print("\n" + "="*55)
print("  💡  STEP 5: Key Insights")
print("="*55)

total       = len(df)
survived    = df["survived"].sum()
survival_rt = survived / total * 100
female_surv = df[df["sex"]=="female"]["survived"].mean() * 100
male_surv   = df[df["sex"]=="male"]["survived"].mean() * 100
avg_age     = df["age"].mean()
avg_fare    = df["fare"].mean()

insights = f"""
==============================================
  TITANIC EDA — ANALYTICAL REPORT
==============================================

DATASET OVERVIEW
  Total passengers  : {total}
  Features analyzed : {df.shape[1]}

SURVIVAL ANALYSIS
  Overall survival rate  : {survival_rt:.1f}%
  Female survival rate   : {female_surv:.1f}%
  Male survival rate     : {male_surv:.1f}%

CLASS ANALYSIS
  1st Class survival rate : {df[df['pclass']==1]['survived'].mean()*100:.1f}%
  2nd Class survival rate : {df[df['pclass']==2]['survived'].mean()*100:.1f}%
  3rd Class survival rate : {df[df['pclass']==3]['survived'].mean()*100:.1f}%

DEMOGRAPHIC SUMMARY
  Average age    : {avg_age:.1f} years
  Average fare   : ₤{avg_fare:.2f}

KEY TRENDS & PATTERNS
  1. Women had ~{female_surv:.0f}% survival vs men at ~{male_surv:.0f}%
     → "Women and children first" evacuation policy confirmed.
  2. 1st class passengers survived at {df[df['pclass']==1]['survived'].mean()*100:.0f}%
     vs 3rd class at only {df[df['pclass']==3]['survived'].mean()*100:.0f}%
     → Economic status strongly correlated with survival.
  3. Fare and pclass are highly negatively correlated
     → Higher fare = better class = higher survival.

==============================================
"""

print(insights)

# Save report to file
with open("task3_report.txt", "w") as f:
    f.write(insights)
print("✅ Report saved: task3_report.txt")
