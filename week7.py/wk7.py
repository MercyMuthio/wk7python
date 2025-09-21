import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Task 1: Load and Explore the Dataset
print("TASK 1: LOAD AND EXPLORE THE DATASET")
print("="*50)

# Load the Iris dataset
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target
df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

# Display the first few rows
print("First 5 rows of the dataset:")
print(df.head())
print("\n")

# Explore the structure
print("Dataset info:")
print(df.info())
print("\n")

# Check for missing values
print("Missing values in each column:")
print(df.isnull().sum())
print("\n")

# Clean the dataset (no missing values in Iris dataset, but we'll demonstrate the process)
print("No missing values to clean in this dataset")
print("\n")

# Task 2: Basic Data Analysis
print("TASK 2: BASIC DATA ANALYSIS")
print("="*50)

# Compute basic statistics
print("Basic statistics of numerical columns:")
print(df.describe())
print("\n")

# Group by species and compute means
print("Mean values by species:")
species_means = df.groupby('species').mean()
print(species_means)
print("\n")

# Identify patterns
print("Interesting findings:")
print("- Setosa has significantly smaller petal dimensions compared to other species")
print("- Versicolor and Virginica have overlapping but distinct measurements")
print("- Sepal width shows less variation across species compared to petal measurements")
print("\n")

# Task 3: Data Visualization
print("TASK 3: DATA VISUALIZATION")
print("="*50)

# Set up the plotting style
sns.set_style("whitegrid")
plt.figure(figsize=(15, 12))

# 1. Line chart (using index as pseudo-time series)
plt.subplot(2, 2, 1)
plt.plot(df.index, df['sepal length (cm)'], color='teal', alpha=0.7)
plt.title('Sepal Length Values by Data Index')
plt.xlabel('Data Index')
plt.ylabel('Sepal Length (cm)')
plt.grid(True, alpha=0.3)

# 2. Bar chart showing average petal length per species
plt.subplot(2, 2, 2)
petal_means = df.groupby('species')['petal length (cm)'].mean()
colors = ['#ff9999', '#66b3ff', '#99ff99']
petal_means.plot(kind='bar', color=colors, edgecolor='black')
plt.title('Average Petal Length by Species')
plt.xlabel('Species')
plt.ylabel('Petal Length (cm)')
plt.xticks(rotation=45)

# 3. Histogram of sepal length
plt.subplot(2, 2, 3)
plt.hist(df['sepal length (cm)'], bins=15, color='lightcoral', edgecolor='black', alpha=0.7)
plt.title('Distribution of Sepal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Frequency')

# 4. Scatter plot of sepal length vs petal length
plt.subplot(2, 2, 4)
colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
for species in df['species'].unique():
    subset = df[df['species'] == species]
    plt.scatter(subset['sepal length (cm)'], subset['petal length (cm)'], 
                label=species, alpha=0.7, c=colors[species])
plt.title('Sepal Length vs Petal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend()

plt.tight_layout()
plt.savefig('iris_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

print("Visualizations saved as 'iris_analysis.png'")