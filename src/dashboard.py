
from pathlib import Path
import sys

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_loader import read_csv_upload, clean_features, validate_datasets
from model_training import train_model
from drift_detection import detect_data_drift, detect_prediction_drift
from performance_monitoring import evaluate_predictions

st.set_page_config(page_title="DriftWatch", page_icon="📡", layout="wide")

st.markdown("""
<style>
.stApp {background:#0b1424; color:#eef4ff;}
[data-testid="stSidebar"] {background:#111f33;}
[data-testid="stMetric"] {background:#172b45; padding:16px; border-radius:12px;}
[data-testid="stMetricLabel"] {color:#c7d8ec !important;}
[data-testid="stMetricValue"] {color:#ffffff !important;}
.stButton>button, .stDownloadButton>button {background:#167f91; color:white; border:0;}

h1,h2,h3,label {color:#eef4ff;}
p {color:#eef4ff;}

[data-testid="stAlert"] p {
    color:#0b1424 !important;
}
</style>
""", unsafe_allow_html=True)

# Keep uploaded data and analysis available while navigating pages.
for key, value in {"reference": None, "current": None, "target": None, "report": None}.items():
    if key not in st.session_state:
        st.session_state[key] = value


def load_sample():
    ref_path = ROOT / "data" / "reference_data.csv"
    cur_path = ROOT / "data" / "drifted_data.csv"
    if not ref_path.exists() or not cur_path.exists():
        st.error("Sample CSV files were not found in the data folder.")
        return
    st.session_state.reference = pd.read_csv(ref_path)
    st.session_state.current = pd.read_csv(cur_path)
    st.session_state.target = "Churn" if "Churn" in st.session_state.reference else None
    st.session_state.report = None
    st.success("Sample datasets loaded.")


def run_monitoring():
    ref, cur, target = (st.session_state[k] for k in ("reference", "current", "target"))
    if ref is None or cur is None:
        st.error("Load the sample data or upload two CSV files first.")
        return
    errors = validate_datasets(ref, cur, target)
    if errors:
        for error in errors:
            st.error(error)
        return
    if not target:
        st.error("Select a target column in the reference dataset.")
        return
    try:
        model, baseline_metrics, feature_columns = train_model(ref, target)
        ref_features = clean_features(ref, target)[feature_columns]
        cur_features = clean_features(cur, target)[feature_columns]
        data_report = detect_data_drift(ref_features, cur_features)
        prediction_report = detect_prediction_drift(
            model.predict(ref_features), model.predict(cur_features)
        )
        current_metrics = evaluate_predictions(model, cur, target, feature_columns)
        st.session_state.report = {
            "data": data_report,
            "prediction": prediction_report,
            "baseline": baseline_metrics,
            "current": current_metrics,
        }
        st.success("Monitoring completed.")
    except Exception as error:
        st.error(f"Analysis failed: {error}")


st.sidebar.title("📡 DriftWatch")
st.sidebar.caption("ML Model Monitoring")
page = st.sidebar.radio("Navigation", ["Overview", "Upload Data", "Drift Analysis", "Feature Explorer", "Reports"])

st.title("📡 DriftWatch")
st.caption("Monitor incoming data and identify changes that may affect an ML model.")
st.divider()

if page == "Overview":
    st.header("Monitoring Overview")
    st.write("Compare a reference dataset with newer data to check for data drift and prediction changes.")
    if st.button("Load included sample datasets", type="primary"):
        load_sample()
    if st.session_state.reference is not None:
        a, b, c = st.columns(3)
        a.metric("Reference records", f"{len(st.session_state.reference):,}")
        b.metric("Current records", f"{len(st.session_state.current):,}")
        c.metric("Features", len(st.session_state.reference.columns) - (1 if st.session_state.target else 0))
        st.info("Datasets are ready. Open Drift Analysis to run monitoring.")
    else:
        st.info("Start by loading the sample datasets or uploading your own CSV files.")

elif page == "Upload Data":
    st.header("Dataset Workspace")
    st.write("Upload two CSV files with matching feature columns. The reference file must include the target/label column.")
    left, right = st.columns(2)
    with left:
        st.subheader("1. Reference dataset")
        reference_file = st.file_uploader("Upload reference CSV", type="csv", key="ref_file")
    with right:
        st.subheader("2. Current dataset")
        current_file = st.file_uploader("Upload current CSV", type="csv", key="cur_file")

    if reference_file and current_file:
        try:
            ref = read_csv_upload(reference_file)
            cur = read_csv_upload(current_file)
            target = st.selectbox("Target column in reference dataset", ref.columns)
            errors = validate_datasets(ref, cur, target)
            for error in errors:
                st.error(error)
            if not errors and st.button("Use these datasets", type="primary"):
                st.session_state.reference = ref
                st.session_state.current = cur
                st.session_state.target = target
                st.session_state.report = None
                st.success("Your datasets are loaded. Go to Drift Analysis.")
            x, y = st.columns(2)
            x.write("Reference preview")
            x.dataframe(ref.head(), use_container_width=True)
            y.write("Current preview")
            y.dataframe(cur.head(), use_container_width=True)
        except Exception as error:
            st.error(f"Could not read the uploaded files: {error}")

elif page == "Drift Analysis":
    st.header("Drift Analysis")
    if st.session_state.reference is None:
        st.warning("Load sample data or upload your datasets first.")
    else:
        st.write("Run the model and compare feature distributions and prediction patterns.")
        if st.button("Run monitoring analysis", type="primary"):
            run_monitoring()
        report = st.session_state.report
        if report:
            data = report["data"]
            drift_count = (data["Drift Status"].str.lower() == "drift detected").sum()
            a, b, c = st.columns(3)
            a.metric("Features tested", len(data))
            b.metric("Features with drift", int(drift_count))
            c.metric("Features without drift", int(len(data) - drift_count))
            st.subheader("Feature drift results")
            st.dataframe(data, use_container_width=True, hide_index=True)
            if "P-value" in data.columns:
                chart = px.bar(data, x="Feature", y="P-value", color="Drift Status", title="Drift test p-values")
                chart.add_hline(y=0.05, line_dash="dash", annotation_text="Significance threshold: 0.05")
                st.plotly_chart(chart, use_container_width=True)
            st.subheader("Prediction drift")
            st.write(report["prediction"])

elif page == "Feature Explorer":
    st.header("Feature Explorer")
    if st.session_state.reference is None:
        st.warning("Load datasets first.")
    else:
        ref, cur = st.session_state.reference, st.session_state.current
        features = [col for col in ref.columns if col != st.session_state.target and col in cur.columns]
        feature = st.selectbox("Choose a feature", features)
        if pd.api.types.is_numeric_dtype(ref[feature]) and pd.api.types.is_numeric_dtype(cur[feature]):
            plot_data = pd.concat([
                ref[feature].rename("Value").to_frame().assign(Dataset="Reference"),
                cur[feature].rename("Value").to_frame().assign(Dataset="Current"),
            ], ignore_index=True)
            chart = px.histogram(plot_data, x="Value", color="Dataset", barmode="overlay", title=feature)
            st.plotly_chart(chart, use_container_width=True)
        else:
            counts = pd.concat([
                ref[feature].astype(str).value_counts().rename("Reference"),
                cur[feature].astype(str).value_counts().rename("Current")
            ], axis=1).fillna(0).reset_index(names="Category")
            chart = px.bar(counts, x="Category", y=["Reference", "Current"], barmode="group", title=feature)
            st.plotly_chart(chart, use_container_width=True)

elif page == "Reports":
    st.header("Monitoring Reports")
    if not st.session_state.report:
        st.info("Run monitoring analysis to generate a report.")
    else:
        data = st.session_state.report["data"]
        st.dataframe(data, use_container_width=True, hide_index=True)
        st.download_button("Download drift report", data.to_csv(index=False), "drift_report.csv", "text/csv")

st.divider()
st.caption("DriftWatch · Student ML monitoring project")
