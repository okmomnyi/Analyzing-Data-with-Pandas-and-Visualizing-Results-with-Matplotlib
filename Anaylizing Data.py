# Task: Load, Analyze, and Visualize a Dataset

# Step 0: Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Task 1: Load and Explore the Dataset

try:
    # Load the Iris dataset from sklearn
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
    
    print("=== First 5 rows of the dataset ===")
    print(df.head())
    
    print("\n=== Dataset info ===")
    print(df.info())
    
    print("\n=== Check for missing values ===")
    print(df.isnull().sum())
    
    # No missing values in Iris, but if there were:
    # df_cleaned = df.dropna()  # Option 1
    # df_cleaned = df.fillna(df.mean())  # Option 2
    df_cleaned = df  # Cleaned dataset (no missing values)
    
except FileNotFoundError:
    print("✗ Error: Dataset file not found.")
except Exception as e:
    print(f"✗ An unexpected error occurred: {e}")

# Task 2: Basic Data Analysis

# Basic statistics
print("\n=== Basic statistics ===")
print(df_cleaned.describe())

# Grouping by species and calculating mean of numerical columns
print("\n=== Mean values grouped by species ===")
grouped = df_cleaned.groupby('species').mean()
print(grouped)

# Observations
print("\n=== Observations ===")
print("- Setosa has the smallest petal length and width.")
print("- Virginica has the largest sepal and petal dimensions.")
print("- Versicolor is in between for most features.")

# Task 3: Data Visualization

# Set Seaborn style
sns.set(style="whitegrid")

# 1. Line chart: Sepal length trend across samples
plt.figure(figsize=(8,5))
plt.plot(df_cleaned.index, df_cleaned['sepal length (cm)'], color='blue', marker='o', linestyle='-')
plt.title('Sepal Length Trend Across Samples')
plt.xlabel('Sample Index')
plt.ylabel('Sepal Length (cm)')
plt.grid(True)
plt.show()

# 2. Bar chart: Average petal length per species
plt.figure(figsize=(6,5))
sns.barplot(x=grouped.index, y=grouped['petal length (cm)'], palette='viridis')
plt.title('Average Petal Length per Species')
plt.xlabel('Species')
plt.ylabel('Petal Length (cm)')
plt.show()

# 3. Histogram: Distribution of Sepal Width
plt.figure(figsize=(6,5))
plt.hist(df_cleaned['sepal width (cm)'], bins=10, color='skyblue', edgecolor='black')
plt.title('Distribution of Sepal Width')
plt.xlabel('Sepal Width (cm)')
plt.ylabel('Frequency')
plt.show()

# 4. Scatter plot: Sepal Length vs Petal Length colored by species
plt.figure(figsize=(8,6))
sns.scatterplot(data=df_cleaned, x='sepal length (cm)', y='petal length (cm)', hue='species', palette='deep')
plt.title('Sepal Length vs Petal Length by Species')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend(title='Species')
plt.show()
