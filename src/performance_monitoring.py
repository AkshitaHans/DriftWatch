from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def evaluate_predictions(model, current, target, feature_columns):
    if target not in current.columns:
        return None
    valid = current[target].notna()
    if not valid.any(): return None
    y_true = current.loc[valid, target].astype(str)
    y_pred = model.predict(current.loc[valid, feature_columns])
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "F1-score": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "Evaluation rows": len(y_true)
    }
