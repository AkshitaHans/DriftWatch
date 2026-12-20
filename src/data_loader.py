import pandas as pd

def read_csv_upload(file):
    if file is None:
        raise ValueError("Upload a CSV file.")
    df = pd.read_csv(file)
    if df.empty:
        raise ValueError("The CSV is empty.")
    return df

def clean_features(df, target=None):
    X = df.drop(columns=[target], errors="ignore").copy()
    X = X.drop(columns=[c for c in X.columns if str(c).lower() in {"customerid", "customer_id", "id"}], errors="ignore")
    for c in X.select_dtypes(include="object").columns:
        converted = pd.to_numeric(X[c].replace(r"^\s*$", pd.NA, regex=True), errors="coerce")
        if converted.notna().sum() and converted.notna().sum() >= 0.8 * max(1, X[c].notna().sum()):
            X[c] = converted
    return X

def validate_datasets(reference, current, target):
    errors = []
    ref_cols = [c for c in reference.columns if c != target and str(c).lower() not in {"customerid", "customer_id", "id"}]
    cur_cols = [c for c in current.columns if c != target and str(c).lower() not in {"customerid", "customer_id", "id"}]
    missing = [c for c in ref_cols if c not in cur_cols]
    extra = [c for c in cur_cols if c not in ref_cols]
    if missing: errors.append("Current dataset is missing columns: " + ", ".join(missing))
    if extra: errors.append("Current dataset has unexpected columns: " + ", ".join(extra))
    return errors
