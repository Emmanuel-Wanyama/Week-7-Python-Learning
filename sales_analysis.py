import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# Set a style for better visualization
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# Sample data creation function
def create_sample_data():
    """Generates a DataFrame for sales analysis with missing values."""
    np.random.seed(42)
    dates = pd.to_datetime(pd.date_range(start='2024-01-01', periods=100, freq='D'))
    regions = np.random.choice(['North', 'South', 'East', 'West'], 100)
    sales = np.random.randint(100, 500, 100)
    
    # FIX for ValueError: Convert sales to float to allow NaN (Not a Number) insertion.
    sales = sales.astype(float) 
    
    costs = sales * 0.6 + np.random.randint(-50, 50, 100)
    
    # Introduce some missing values for cleaning demonstration
    sales[5:10] = np.nan
    
    data = pd.DataFrame({
        'Date': dates,
        'Region': regions,
        'Sales': sales,
        'Cost': costs
    })
    return data

try:
    # --- Load the Dataset ---
    df = create_sample_data()
    print("--- Dataset Loaded Successfully ---")
    
except Exception as e:
    # FIX for UnicodeEncodeError: Removed problematic unicode character
    print(f"Error during file loading: {e}")
    # Exit if data cannot be loaded
    exit()

# ===================================================
# Task 1: Load and Explore the Dataset
# ===================================================

# Display the first few rows
print("\nTask 1a: First 5 Rows")
print(df.head())

# Explore structure, data types, and missing values
print("\nTask 1b: Dataset Info")
df.info()

print("\nTask 1c: Missing Value Count")
print(df.isnull().sum())

# Clean the dataset (Filling missing values)
# Fill missing 'Sales' values with the mean of the column.
missing_sales = df['Sales'].isnull().sum()
if missing_sales > 0:
    mean_sales = df['Sales'].mean()
    df['Sales'].fillna(mean_sales, inplace=True)
    print(f"\nCleaned: Filled {missing_sales} missing 'Sales' values with the mean ({mean_sales:.2f}).")
    
# Final check
print("\nFinal Missing Value Check:")
print(df.isnull().sum())


# ===================================================
# Task 2: Basic Data Analysis
# ===================================================

print("\n--- Task 2: Basic Data Analysis ---")

# Compute basic statistics
print("\nTask 2a: Descriptive Statistics of Numerical Columns")
print(df.describe().T) # Transpose (T) for better readability

# Perform groupings and compute mean
# Group by 'Region' (categorical) and find the mean of 'Sales' (numerical)
region_sales_mean = df.groupby('Region')['Sales'].mean().sort_values(ascending=False)
print("\nTask 2b: Average Sales by Region")
print(region_sales_mean)

# --- Findings and Observations ---
print("\n--- Findings and Observations ---")
print(f"1. Overall Mean Sales: ${df['Sales'].mean():.2f}")
print(f"2. Sales Volatility (Std Dev): ${df['Sales'].std():.2f}")
print(f"3. Highest Average Sales Region: {region_sales_mean.index[0]} at ${region_sales_mean.iloc[0]:.2f}")
print("Pattern: There is a clear regional disparity in average sales, suggesting performance differences or market size variance.")


# ===================================================
# Task 3: Data Visualization
# ===================================================

print("\n--- Task 3: Data Visualization (Creating 4 Plots) ---")

# 1. Line Chart: Trend over time
# Aggregate data by week to show a smoother trend
df_weekly = df.set_index('Date').resample('W').sum(numeric_only=True)
plt.figure(figsize=(10, 5))
plt.plot(df_weekly.index, df_weekly['Sales'], marker='o', linestyle='-', color='teal')
plt.title('1. Weekly Sales Trend Over Time')
plt.xlabel('Date (Weekly)')
plt.ylabel('Total Sales')
plt.grid(True)
plt.show()

# 2. Bar Chart: Comparison across categories
plt.figure(figsize=(9, 5))
region_sales_mean.plot(kind='bar', color=sns.color_palette("viridis", len(region_sales_mean)))
plt.title('2. Comparison of Average Sales by Region')
plt.xlabel('Region')
plt.ylabel('Average Sales')
plt.xticks(rotation=0)
plt.show()

# 3. Histogram: Distribution of a numerical column
plt.figure(figsize=(8, 5))
sns.histplot(df['Cost'], bins=15, kde=True, color='purple')
plt.title('3. Distribution of Operating Cost')
plt.xlabel('Cost Value')
plt.ylabel('Frequency')
plt.show()

# 4. Scatter Plot: Relationship between two numerical columns
plt.figure(figsize=(8, 6))
plt.scatter(df['Sales'], df['Cost'], alpha=0.7, color='crimson')
plt.title('4. Relationship Between Sales and Cost')
plt.xlabel('Sales')
plt.ylabel('Cost')
plt.show()