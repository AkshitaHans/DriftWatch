# DriftWatch

A Streamlit ML monitoring demonstration. It trains a Logistic Regression classifier from a labelled reference CSV, detects feature-level data drift, checks for prediction-distribution shifts, and evaluates current performance when true labels are supplied.

## Run
From the project root:
```bash
python -m pip install -r requirements.txt
python -m streamlit run src/dashboard.py
```

## Sample files
Place `reference_data.csv` and `drifted_data.csv` in `data/`. The reference file must contain a label column (the included Telco example uses `Churn`). The current file must contain matching predictor columns. Its label is optional; without actual labels, current accuracy/F1 cannot be calculated.

## Custom data
Upload a labelled reference dataset and a compatible current dataset. The app trains a classification model on the reference dataset. The current file can omit the target label if outcomes are not yet known.

## Interpretation
Data drift and prediction drift are warning signals, not proof that model performance has declined. The included Telco drifted dataset is simulated for demonstration.
