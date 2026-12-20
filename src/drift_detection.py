import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, chi2_contingency

def detect_data_drift(reference, current, target=None, alpha=0.05):
    results = []
    columns = [c for c in reference.columns if c in current.columns and c != target]
    for col in columns:
        a0, b0 = reference[col], current[col]
        a, b = pd.to_numeric(a0, errors="coerce"), pd.to_numeric(b0, errors="coerce")
        numeric = a.notna().sum() >= max(1, int(.8 * max(1, a0.notna().sum()))) and b.notna().sum() >= max(1, int(.8 * max(1, b0.notna().sum())))
        if numeric:
            a = a.replace([np.inf, -np.inf], np.nan).dropna()
            b = b.replace([np.inf, -np.inf], np.nan).dropna()
            if len(a) < 2 or len(b) < 2: continue
            stat, p = ks_2samp(a, b)
            kind, test = "Numerical", "Kolmogorov-Smirnov"
        else:
            ac = a0.fillna("Missing").astype(str).value_counts()
            bc = b0.fillna("Missing").astype(str).value_counts()
            cats = ac.index.union(bc.index)
            table = pd.DataFrame({"Reference": ac.reindex(cats, fill_value=0), "Current": bc.reindex(cats, fill_value=0)}).T
            if table.shape[1] < 2: continue
            stat, p, _, _ = chi2_contingency(table)
            kind, test = "Categorical", "Chi-square"
        results.append({"Feature": col, "Feature Type": kind, "Test": test, "Statistic": float(stat), "P-value": float(p), "Drift Status": "Drift detected" if p < alpha else "No drift"})
    return pd.DataFrame(results)

def detect_prediction_drift(reference_predictions, current_predictions):
    a = pd.Series(reference_predictions).astype(str).value_counts(normalize=True)
    b = pd.Series(current_predictions).astype(str).value_counts(normalize=True)
    labels = a.index.union(b.index)
    table = pd.DataFrame({"Reference": a.reindex(labels, fill_value=0), "Current": b.reindex(labels, fill_value=0)}).T
    if table.shape[1] < 2: return {"statistic": 0.0, "p_value": 1.0, "status": "Insufficient class variation"}
    stat, p, _, _ = chi2_contingency(table)
    return {"statistic": float(stat), "p_value": float(p), "status": "Prediction distribution changed" if p < .05 else "No significant prediction shift"}
