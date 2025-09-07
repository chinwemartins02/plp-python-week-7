# ---------------------------------------------
# Task: Data Loading, Exploration, Analysis, and Visualization
# Using the Iris Dataset
# ---------------------------------------------

# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# -----------------------------
# Task 1: Load and Explore the Dataset
# -----------------------------
try:
    # Load iris dataset from sklearn
    iris = load_iris(as_frame=True)
    df = iris.frame  # Convert to Pandas DataFrame
    df['species'] = iris.target_names[iris.target]  # Add species column

    print("✅ Dataset loaded successfully!")

    # Display first 5 rows
    print("\nFirst 5 rows of the dataset:")
    print(df.head())

    # Dataset info
    print("\nDataset Info:")
    print(df.info())

    # Check for missing values
    print("\nMissing values per column:")
    print(df.isnull().sum())

    # Cleaning: drop or fill missing values (if any)
    df = df.dropna()

except FileNotFoundError:
    print("❌ File not found. Please check the dataset path.")
except Exception as e:
    print(f"⚠️ An error occurred: {e}")

# -----------------------------
# Task 2: Basic Data Analysis
# -----------------------------
print("\nBasic Statistics of Numerical Columns:")
print(df.describe())

# Group by species and compute mean of numerical columns
print("\nMean values grouped by Species:")
print(df.groupby("species").mean())

# Observation example
print("\nObservations:")
print("- Setosa generally has the smallest sepal and petal sizes.")
print("- Virginica has the largest petal length and width.")
print("- Versicolor lies between Setosa and Virginica.")

# -----------------------------
# Task 3: Data Visualization
# -----------------------------

# Set Seaborn style
sns.set(style="whitegrid")

# 1. Line Chart (simulate trend over index for sepal length)
plt.figure(figsize=(8, 5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length", color="blue")
plt.title("Line Chart: Sepal Length Trend")
plt.xlabel("Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar Chart: Average petal length per species
plt.figure(figsize=(8, 5))
sns.barplot(x="species", y="petal length (cm)", data=df, ci=None, palette="viridis")
plt.title("Bar Chart: Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram: Distribution of sepal width
plt.figure(figsize=(8, 5))
plt.hist(df["sepal width (cm)"], bins=20, color="orange", edgecolor="black")
plt.title("Histogram: Sepal Width Distribution")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot: Sepal Length vs Petal Length
plt.figure(figsize=(8, 5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df, palette="deep")
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
