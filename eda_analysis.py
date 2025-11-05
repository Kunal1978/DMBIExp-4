# ======================================================
# 🧾 EXPLORATORY DATA ANALYSIS (EDA) - GENERALIZED CODE
# ======================================================

# Step 1️⃣: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# For nice chart style
sns.set(style="whitegrid")

# Step 2️⃣: Load the Dataset
# ------------------------------------------------------
file_path = "./data/unclean_smartwatch_health_data.csv"
df = pd.read_csv(file_path)

print("✅ Dataset Loaded Successfully!")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print("\nFirst 5 rows of data:")
print(df.head())

# Step 3️⃣: Basic Information
# ------------------------------------------------------
print("\n📊 BASIC INFO:")
df.info()

print("\n📈 STATISTICAL SUMMARY (for numeric columns):")
print(df.describe())

print("\n🔍 Missing Values Count:")
print(df.isnull().sum())

print("\n📎 Duplicate Rows:", df.duplicated().sum())

# Step 4️⃣: Data Type Separation
# ------------------------------------------------------
numeric_cols = df.select_dtypes(include=[np.number]).columns
categorical_cols = df.select_dtypes(include=['object']).columns

print("\n🔢 Numeric Columns:", list(numeric_cols))
print("🔤 Categorical Columns:", list(categorical_cols))

# Step 5️⃣: Visualization Section
# ======================================================

# A) 📊 BAR PLOTS (for Categorical Columns)
for col in categorical_cols:
    plt.figure(figsize=(7, 4))
    df[col].value_counts().plot(kind='bar', color='goldenrod', edgecolor='black')
    plt.title(f"Bar Plot of {col}")
    plt.xlabel(col)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()

# B) 📈 HISTOGRAMS (for Numeric Columns)
for col in numeric_cols:
    plt.figure(figsize=(7, 4))
    sns.histplot(df[col], kde=True, bins=30, color='skyblue')
    plt.title(f"Histogram of {col}")
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()

# C) 📦 BOX PLOTS (for Outlier Detection)
for col in numeric_cols:
    plt.figure(figsize=(7, 4))
    sns.boxplot(x=df[col], color='lightcoral')
    plt.title(f"Box Plot of {col}")
    plt.xlabel(col)
    plt.tight_layout()
    plt.show()

# D) 🔹 SCATTER PLOTS (Pair of Numeric Columns)
if len(numeric_cols) >= 2:
    plt.figure(figsize=(7, 5))
    sns.scatterplot(x=numeric_cols[0], y=numeric_cols[1], data=df, color='mediumseagreen')
    plt.title(f"Scatter Plot between {numeric_cols[0]} and {numeric_cols[1]}")
    plt.xlabel(numeric_cols[0])
    plt.ylabel(numeric_cols[1])
    plt.tight_layout()
    plt.show()
else:
    print("\nNot enough numeric columns for scatter plot.")

# E) 🔥 HEATMAP (Correlation between Numeric Columns)
if len(numeric_cols) >= 2:
    plt.figure(figsize=(8, 6))
    sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Heatmap of Correlation between Numeric Columns")
    plt.tight_layout()
    plt.show()
else:
    print("\nNot enough numeric columns for heatmap.")

# Step 6️⃣: Summary
print("\n✅ EDA Completed Successfully!")
print(f"Final Shape of Dataset: {df.shape}")
print("All visualizations displayed successfully.")
