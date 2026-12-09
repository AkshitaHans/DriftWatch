import pandas as pd
import numpy as np

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv(
    r"C:\Users\akshi\Downloads\Telco-Customer-Churn.csv"
)

print("\n========== DATASET LOADED SUCCESSFULLY ==========")


# ==========================================
# 2. BASIC DATASET INFORMATION
# ==========================================

print("\n========== FIRST FIVE ROWS ==========")
print(df.head())

print("\n========== DATASET SHAPE ==========")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

print("\n========== DATASET INFORMATION ==========")
df.info()


# ==========================================
# 3. DATA TYPES
# ==========================================

print("\n========== DATA TYPES ==========")
print(df.dtypes)


# ==========================================
# 4. HANDLE TOTALCHARGES DATA TYPE
# ==========================================

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

print("\n========== TOTALCHARGES CONVERSION ==========")
print("Data type:", df["TotalCharges"].dtype)


# ==========================================
# 5. MISSING VALUE ANALYSIS
# ==========================================

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== MISSING VALUE PERCENTAGE ==========")
print((df.isnull().mean() * 100).round(2))


# ==========================================
# 6. DUPLICATE VALUE ANALYSIS
# ==========================================

print("\n========== DUPLICATE ROWS ==========")
print("Duplicate rows:", df.duplicated().sum())

print("\n========== CUSTOMER ID CHECK ==========")
print("Unique customer IDs:", df["customerID"].nunique())


# ==========================================
# 7. STATISTICAL SUMMARY
# ==========================================

print("\n========== NUMERICAL STATISTICAL SUMMARY ==========")
print(df.describe())

print("\n========== CATEGORICAL STATISTICAL SUMMARY ==========")
print(df.describe(include="object"))


# ==========================================
# 8. CATEGORICAL COLUMN ANALYSIS
# ==========================================

print("\n========== UNIQUE VALUES IN CATEGORICAL COLUMNS ==========")

for column in df.select_dtypes(include="object").columns:

    if column != "customerID":
        print(f"\n{column}:")
        print(df[column].unique())


# ==========================================
# 9. TARGET VARIABLE ANALYSIS
# ==========================================

print("\n========== CHURN DISTRIBUTION ==========")
print(df["Churn"].value_counts())

print("\n========== CHURN PERCENTAGE ==========")
print(
    (df["Churn"].value_counts(normalize=True) * 100).round(2)
)


# ==========================================
# 10. CORRELATION ANALYSIS
# ==========================================

print("\n========== NUMERICAL FEATURE CORRELATION ==========")

correlation = df.select_dtypes(include="number").corr()

print(correlation)


# ==========================================
# 11. FINAL DATASET SUMMARY
# ==========================================

print("\n========== FINAL DATASET SUMMARY ==========")

print("Total records:", len(df))
print("Total features:", len(df.columns))
print("Missing values:", df.isnull().sum().sum())
print("Duplicate rows:", df.duplicated().sum())

print("\n========== EXPLORATION COMPLETED ==========")
