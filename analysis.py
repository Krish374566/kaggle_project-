import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Load dataset
df = pd.read_csv("world-happiness/2015.csv")

print("First 5 rows of dataset:")
print(df.head())

# Remove missing values
df = df.dropna()

print("\nDescriptive Statistics:")
print(df.describe())

# -----------------------------
# Visualization 1: Top 10 Happiest Countries
# -----------------------------
top10 = df.sort_values("Happiness Score", ascending=False).head(10)

plt.figure()
sns.barplot(x="Happiness Score", y="Country", data=top10)
plt.title("Top 10 Happiest Countries")
plt.show()

# -----------------------------
# Visualization 2: GDP vs Happiness
# -----------------------------
plt.figure()
sns.scatterplot(x="Economy (GDP per Capita)", y="Happiness Score", data=df)
plt.title("GDP vs Happiness Score")
plt.show()

# -----------------------------
# Hypothesis Test 1 (T-test)
# -----------------------------
median_gdp = df["Economy (GDP per Capita)"].median()

high_gdp = df[df["Economy (GDP per Capita)"] > median_gdp]["Happiness Score"]
low_gdp = df[df["Economy (GDP per Capita)"] <= median_gdp]["Happiness Score"]

t_stat, p_val = stats.ttest_ind(high_gdp, low_gdp)

print("\nT-Test Result:")
print("T-statistic:", t_stat)
print("P-value:", p_val)

# -----------------------------
# Hypothesis Test 2 (Chi-square)
# -----------------------------
df["GDP_Category"] = pd.cut(df["Economy (GDP per Capita)"], bins=3, labels=["Low","Medium","High"])
df["Happiness_Category"] = pd.cut(df["Happiness Score"], bins=3, labels=["Low","Medium","High"])

table = pd.crosstab(df["GDP_Category"], df["Happiness_Category"])

print("\nContingency Table:")
print(table)

chi2, p, dof, expected = stats.chi2_contingency(table)

print("\nChi-square Test Result:")
print("Chi-square value:", chi2)
print("P-value:", p)