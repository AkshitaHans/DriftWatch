
import os
import numpy as np
import pandas as pd

# ==========================================
# 1. LOAD REFERENCE DATA
# ==========================================

reference_data = pd.read_csv("data/reference_data.csv")

print("\n========== REFERENCE DATA LOADED ==========")
print("Dataset shape:", reference_data.shape)


# ==========================================
# 2. CREATE A COPY FOR SIMULATION
# ==========================================

drifted_data = reference_data.copy()

# Use a fixed random seed so results are reproducible
rng = np.random.default_rng(42)


# ==========================================
# 3. SIMULATE NUMERICAL DATA DRIFT
# ==========================================

# Increase MonthlyCharges by 20%
drifted_data["MonthlyCharges"] = (
    drifted_data["MonthlyCharges"] * 1.20
)

print("\n========== NUMERICAL DRIFT SIMULATED ==========")
print("MonthlyCharges increased by 20%.")


# ==========================================
# 4. SIMULATE CATEGORICAL DATA DRIFT
# ==========================================

# Select 30% of records randomly
number_of_records = int(len(drifted_data) * 0.30)

selected_indices = rng.choice(
    drifted_data.index,
    size=number_of_records,
    replace=False
)

# Change their contract type
drifted_data.loc[selected_indices, "Contract"] = "Month-to-month"

print("\n========== CATEGORICAL DRIFT SIMULATED ==========")
print("30% of records assigned Month-to-month contracts.")


# ==========================================
# 5. COMPARE REFERENCE AND DRIFTED DATA
# ==========================================

print("\n========== MONTHLY CHARGES COMPARISON ==========")

print("Reference mean:",
      round(reference_data["MonthlyCharges"].mean(), 2))

print("Drifted mean:",
      round(drifted_data["MonthlyCharges"].mean(), 2))


print("\n========== CONTRACT DISTRIBUTION ==========")

print("\nReference data:")
print(reference_data["Contract"].value_counts(normalize=True).round(3))

print("\nDrifted data:")
print(drifted_data["Contract"].value_counts(normalize=True).round(3))


# ==========================================
# 6. SAVE DRIFTED DATASET
# ==========================================

os.makedirs("data", exist_ok=True)

drifted_data.to_csv(
    "data/drifted_data.csv",
    index=False
)

print("\nDrifted dataset saved successfully!")
print("File: data/drifted_data.csv")

print("\n========== MODULE 3 COMPLETED ==========")
