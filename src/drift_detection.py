
import os
import pandas as pd

from scipy.stats import ks_2samp, chi2_contingency

# ==========================================
# 1. LOAD DATASETS
# ==========================================

reference_data = pd.read_csv("data/reference_data.csv")
drifted_data = pd.read_csv("data/drifted_data.csv")

print("\n========== DATASETS LOADED ==========")
print("Reference shape:", reference_data.shape)
print("Drifted shape:", drifted_data.shape)


# ==========================================
# 2. IDENTIFY FEATURE TYPES
# ==========================================

# Exclude target variable from feature drift detection
features = reference_data.drop(columns=["Churn"], errors="ignore")

numerical_features = features.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = features.select_dtypes(
    include=["object"]
).columns.tolist()

results = []


# ==========================================
# 3. DETECT NUMERICAL DRIFT
# ==========================================

print("\n========== NUMERICAL DRIFT DETECTION ==========")

for column in numerical_features:

    reference_values = reference_data[column].dropna()
    drifted_values = drifted_data[column].dropna()

    statistic, p_value = ks_2samp(
        reference_values,
        drifted_values
    )

    drift_status = "Drift Detected" if p_value < 0.05 else "No Drift"

    results.append({
        "Feature": column,
        "Feature Type": "Numerical",
        "Test": "KS Test",
        "Statistic": statistic,
        "P-value": p_value,
        "Drift Status": drift_status
    })

    print(f"\nFeature: {column}")
    print("KS Statistic:", round(statistic, 4))
    print("P-value:", round(p_value, 6))
    print("Result:", drift_status)


# ==========================================
# 4. DETECT CATEGORICAL DRIFT
# ==========================================

print("\n========== CATEGORICAL DRIFT DETECTION ==========")

for column in categorical_features:

    # Compare category frequencies
    reference_counts = reference_data[column].value_counts()
    drifted_counts = drifted_data[column].value_counts()

    # Ensure both datasets have the same categories
    all_categories = reference_counts.index.union(
        drifted_counts.index
    )

    reference_counts = reference_counts.reindex(
        all_categories, fill_value=0
    )

    drifted_counts = drifted_counts.reindex(
        all_categories, fill_value=0
    )

    contingency_table = pd.DataFrame({
        "Reference": reference_counts,
        "Drifted": drifted_counts
    }).T

    statistic, p_value, _, _ = chi2_contingency(
        contingency_table
    )

    drift_status = "Drift Detected" if p_value < 0.05 else "No Drift"

    results.append({
        "Feature": column,
        "Feature Type": "Categorical",
        "Test": "Chi-Square Test",
        "Statistic": statistic,
        "P-value": p_value,
        "Drift Status": drift_status
    })

    print(f"\nFeature: {column}")
    print("Chi-Square Statistic:", round(statistic, 4))
    print("P-value:", round(p_value, 6))
    print("Result:", drift_status)


# ==========================================
# 5. GENERATE DRIFT REPORT
# ==========================================

drift_report = pd.DataFrame(results)

print("\n========== COMPLETE DRIFT REPORT ==========")
print(drift_report.to_string(index=False))


# ==========================================
# 6. SAVE DRIFT REPORT
# ==========================================

os.makedirs("reports", exist_ok=True)

drift_report.to_csv(
    "reports/drift_report.csv",
    index=False
)

detected_count = (
    drift_report["Drift Status"] == "Drift Detected"
).sum()

print("\n========== FINAL RESULTS ==========")
print("Total features tested:", len(drift_report))
print("Features with detected drift:", detected_count)
print("Features without detected drift:",
      len(drift_report) - detected_count)

print("\nDrift report saved to reports/drift_report.csv")

print("\n========== MODULE 4 COMPLETED ==========")
