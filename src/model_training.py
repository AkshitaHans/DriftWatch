import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from data_loader import clean_features

def train_model(reference, target):
    if target not in reference.columns:
        raise ValueError("Target column not found in reference dataset.")
    data = reference.dropna(subset=[target]).copy()
    y = data[target].astype(str)
    if y.nunique() < 2: raise ValueError("Target must contain at least two classes.")
    X = clean_features(data, target)
    if X.empty: raise ValueError("No usable feature columns found.")
    nums = X.select_dtypes(include="number").columns.tolist()
    cats = [c for c in X.columns if c not in nums]
    transformers = []
    if nums:
        transformers.append(("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), nums))
    if cats:
        transformers.append(("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cats))
    model = Pipeline([("prep", ColumnTransformer(transformers)), ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced"))])
    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=stratify)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_test, pred, average="weighted", zero_division=0),
        "F1-score": f1_score(y_test, pred, average="weighted", zero_division=0),
        "Evaluation rows": len(y_test)
    }
    return model, metrics, list(X.columns)
