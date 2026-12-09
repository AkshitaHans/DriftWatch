
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import ks_2samp, chi2_contingency
import os

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="DriftWatch | Data Monitoring",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. CUSTOM DESIGN
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #081321;
    color: #E8F0FA;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

[data-testid="stSidebar"] {
    background: #0D1B2C;
    border-right: 1px solid #1E344C;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #A9BDD2;
}

.hero {
    padding: 25px 0 20px 0;
}

.hero-title {
    font-size: 48px;
    font-weight: 800;
    letter-spacing: -2px;
    background: linear-gradient(
        90deg, #FFFFFF, #53C8ED, #5BE0BD, #FFFFFF
    );
    background-size: 250% auto;
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
    animation: shine 6s linear infinite;
}

@keyframes shine {
    to { background-position: 250% center; }
}

.hero-description {
    color: #91A9C1;
    font-size: 15px;
    margin-top: 5px;
}

.section-title {
    font-size: 22px;
    font-weight: 700;
    color: #F1F6FD;
    margin-bottom: 5px;
}

.section-description {
    color: #91A9C1;
    font-size: 13px;
    margin-bottom: 20px;
}

.metric-card {
    background: linear-gradient(145deg, #172C43, #102136);
    border: 1px solid #263F58;
    border-radius: 15px;
    padding: 20px;
    min-height: 125px;
    transition: all 0.25s ease;
}

.metric-card:hover {
    transform: translateY(-5px);
    border-color: #48BDE5;
    box-shadow: 0 8px 25px rgba(52, 183, 224, 0.12);
}

.metric-label {
    color: #9CB3CA;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 1px;
}

.metric-value {
    color: #F5FAFF;
    font-size: 31px;
    font-weight: 800;
    margin-top: 9px;
}

.metric-note {
    color: #7792AC;
    font-size: 11px;
}

.panel {
    background: #11243A;
    border: 1px solid #263F58;
    border-radius: 15px;
    padding: 20px;
}

.stButton > button {
    background: linear-gradient(90deg, #147DA8, #176C91);
    color: white;
    border: 1px solid #299CC4;
    border-radius: 9px;
    font-weight: 600;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: #2098C1;
    border-color: #64D4F5;
    color: white;
    transform: translateY(-2px);
}

.stDownloadButton > button {
    background: #163B51;
    color: #FFFFFF;
    border: 1px solid #287B9F;
    border-radius: 9px;
}

div[data-testid="stFileUploader"] {
    background: #10243A;
    border: 1px dashed #368DB3;
    border-radius: 12px;
    padding: 12px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #263F58;
    border-radius: 10px;
}

hr {
    border-color: #263A50;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. COMMON UI FUNCTIONS
# =====================================================

def section_heading(title, description=""):
    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True
    )

    if description:
        st.markdown(
            f'<div class="section-description">{description}</div>',
            unsafe_allow_html=True
        )


def metric_card(label, value, note):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def style_chart(fig):
    fig.update_layout(
        paper_bgcolor="#11243A",
        plot_bgcolor="#11243A",
        font=dict(color="#DCE8F5"),
        margin=dict(l=20, r=20, t=55, b=20),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#C3D4E5")
        )
    )

    fig.update_xaxes(
        gridcolor="#263D53",
        zerolinecolor="#263D53"
    )

    fig.update_yaxes(
        gridcolor="#263D53",
        zerolinecolor="#263D53"
    )

    return fig


# =====================================================
# 4. DATA LOADING AND VALIDATION
# =====================================================

@st.cache_data
def load_sample_data():
    reference = pd.read_csv("data/reference_data.csv")
    current = pd.read_csv("data/drifted_data.csv")

    return reference, current


def read_uploaded_csv(uploaded_file):
    if uploaded_file is None:
        return None

    return pd.read_csv(uploaded_file)


def validate_datasets(reference, current):
    if reference.empty or current.empty:
        return False, "One or both datasets are empty."

    common_columns = list(
        set(reference.columns) & set(current.columns)
    )

    if not common_columns:
        return False, "The datasets have no common columns."

    return True, "Datasets are ready for comparison."


# =====================================================
# 5. DRIFT DETECTION ENGINE
# =====================================================

def detect_drift(reference, current, selected_features):
    results = []

    for feature in selected_features:

        ref = reference[feature].dropna()
        cur = current[feature].dropna()

        if len(ref) < 2 or len(cur) < 2:
            results.append({
                "Feature": feature,
                "Feature Type": "Unknown",
                "Statistic": np.nan,
                "P-value": np.nan,
                "Drift Status": "Insufficient Data"
            })
            continue

        if (
            pd.api.types.is_numeric_dtype(reference[feature])
            and pd.api.types.is_numeric_dtype(current[feature])
        ):

            ref = pd.to_numeric(ref, errors="coerce").dropna()
            cur = pd.to_numeric(cur, errors="coerce").dropna()

            if len(ref) < 2 or len(cur) < 2:
                continue

            statistic, p_value = ks_2samp(ref, cur)

            feature_type = "Numerical"

        else:

            ref = ref.astype(str)
            cur = cur.astype(str)

            categories = sorted(set(ref) | set(cur))

            ref_counts = ref.value_counts().reindex(
                categories, fill_value=0
            )

            cur_counts = cur.value_counts().reindex(
                categories, fill_value=0
            )

            contingency = pd.DataFrame({
                "Reference": ref_counts,
                "Current": cur_counts
            })

            if (
                len(categories) < 2
                or (contingency.sum(axis=1) == 0).any()
                or (contingency.sum(axis=0) == 0).any()
            ):
                results.append({
                    "Feature": feature,
                    "Feature Type": "Categorical",
                    "Statistic": np.nan,
                    "P-value": np.nan,
                    "Drift Status": "Insufficient Categories"
                })
                continue

            statistic, p_value, _, _ = chi2_contingency(
                contingency
            )

            feature_type = "Categorical"

        status = (
            "Drift Detected"
            if p_value < 0.05
            else "No Drift"
        )

        results.append({
            "Feature": feature,
            "Feature Type": feature_type,
            "Statistic": round(float(statistic), 4),
            "P-value": round(float(p_value), 6),
            "Drift Status": status
        })

    return pd.DataFrame(results)


# =====================================================
# 6. SIDEBAR
# =====================================================

st.sidebar.markdown("""
<div style="padding: 10px 0 20px 0;">
    <div style="font-size:25px;font-weight:800;color:#53C8ED;">
        📡 DriftWatch
    </div>
    <div style="font-size:12px;color:#829BB5;">
        ML DATA MONITORING PLATFORM
    </div>
</div>
""", unsafe_allow_html=True)

page = st.sidebar.radio(
    "WORKSPACE",
    [
        "Home",
        "Data Upload",
        "Drift Analysis",
        "Feature Explorer",
        "Reports"
    ]
)

st.sidebar.divider()

st.sidebar.markdown(
    """
    <div style="font-size:11px;color:#7792AC;">
    PLATFORM INFORMATION
    </div>
    <div style="color:#5BD5B3;font-size:13px;margin-top:8px;">
    ● Ready for analysis
    </div>
    <div style="color:#7792AC;font-size:11px;margin-top:15px;">
    Python · Streamlit · Pandas
    </div>
    """,
    unsafe_allow_html=True
)


# =====================================================
# 7. MAIN HEADER
# =====================================================

st.markdown("""
<div class="hero">
    <div class="hero-title">DriftWatch</div>
    <div class="hero-description">
        Understand your data. Detect distribution changes.
        Monitor machine learning reliability.
    </div>
</div>
""", unsafe_allow_html=True)

st.divider()


# =====================================================
# 8. DATASET SOURCE SELECTION
# =====================================================

if "reference_data" not in st.session_state:
    st.session_state.reference_data = None

if "current_data" not in st.session_state:
    st.session_state.current_data = None

if "drift_report" not in st.session_state:
    st.session_state.drift_report = None

if "selected_features" not in st.session_state:
    st.session_state.selected_features = []

if page == "Home":

    section_heading(
        "Your data monitoring workspace",
        "Start with a sample dataset or bring your own data."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="panel">
            <h3 style="color:#56C6E8;">📊 Sample Dataset</h3>
            <p style="color:#9CB3CA;font-size:13px;">
            Explore DriftWatch using our preloaded Telco
            Customer Churn demonstration dataset.
            </p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Use Sample Dataset", use_container_width=True):

            try:
                ref, cur = load_sample_data()

                st.session_state.reference_data = ref
                st.session_state.current_data = cur
                st.session_state.drift_report = None

                st.success("Sample datasets loaded successfully.")

            except FileNotFoundError:
                st.error(
                    "Sample files not found. Please check your data folder."
                )

    with col2:
        st.markdown("""
        <div class="panel">
            <h3 style="color:#62D9B6;">📁 Custom Dataset</h3>
            <p style="color:#9CB3CA;font-size:13px;">
            Upload your own reference and current datasets
            to investigate potential data drift.
            </p>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "Upload My Datasets",
            use_container_width=True
        ):
            st.session_state.reference_data = None
            st.session_state.current_data = None
            st.session_state.drift_report = None
            st.session_state.upload_mode = True
            st.rerun()

    st.divider()

    section_heading(
        "How DriftWatch works",
        "A simple workflow for identifying changes in incoming data."
    )

    a, b, c = st.columns(3)

    with a:
        st.markdown("""
        <div class="panel">
            <h2 style="color:#55C5E8;">01</h2>
            <h4 style="color:white;">Upload data</h4>
            <p style="color:#9CB3CA;font-size:13px;">
            Select a baseline and a current dataset.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="panel">
            <h2 style="color:#55C5E8;">02</h2>
            <h4 style="color:white;">Detect drift</h4>
            <p style="color:#9CB3CA;font-size:13px;">
            Compare feature distributions statistically.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with c:
        st.markdown("""
        <div class="panel">
            <h2 style="color:#55C5E8;">03</h2>
            <h4 style="color:white;">Explore results</h4>
            <p style="color:#9CB3CA;font-size:13px;">
            Visualise changes and export your report.
            </p>
        </div>
        """, unsafe_allow_html=True)


# =====================================================
# 9. DATA UPLOAD PAGE
# =====================================================

elif page == "Data Upload":

    section_heading(
        "Upload your datasets",
        "Choose two compatible CSV files to compare their distributions."
    )

    reference_file = st.file_uploader(
        "Upload reference dataset",
        type=["csv"],
        key="reference_upload"
    )

    current_file = st.file_uploader(
        "Upload current dataset",
        type=["csv"],
        key="current_upload"
    )

    if st.button("Load Uploaded Datasets", use_container_width=True):

        if reference_file is None or current_file is None:
            st.error("Please upload both CSV files.")

        else:
            try:
                reference = read_uploaded_csv(reference_file)
                current = read_uploaded_csv(current_file)

                valid, message = validate_datasets(
                    reference, current
                )

                if valid:
                    st.session_state.reference_data = reference
                    st.session_state.current_data = current
                    st.session_state.drift_report = None
                    st.success(message)

                else:
                    st.error(message)

            except Exception as error:
                st.error(f"Could not read the CSV files: {error}")

    if st.session_state.reference_data is not None:

        reference = st.session_state.reference_data
        current = st.session_state.current_data

        st.divider()

        section_heading("Dataset preview")

        left, right = st.columns(2)

        with left:
            st.markdown("**Reference dataset**")
            st.write(
                f"{len(reference):,} rows · {len(reference.columns)} columns"
            )
            st.dataframe(reference.head(5), use_container_width=True)

        with right:
            st.markdown("**Current dataset**")
            st.write(
                f"{len(current):,} rows · {len(current.columns)} columns"
            )
            st.dataframe(current.head(5), use_container_width=True)


# =====================================================
# 10. ANALYSIS PREPARATION
# =====================================================

reference = st.session_state.reference_data
current = st.session_state.current_data

if reference is not None and current is not None:

    common_columns = [
        col for col in reference.columns
        if col in current.columns
    ]

    if page in ["Drift Analysis", "Feature Explorer", "Reports"]:

        missing_columns = (
            set(reference.columns) - set(current.columns)
        )

        if missing_columns:
            st.warning(
                "Some reference columns are absent from the current "
                "dataset. Only common columns can be analysed."
            )

        default_features = [
            col for col in common_columns
            if col.lower() not in [
                "customerid", "customer_id", "id", "churn"
            ]
        ]

        selected_features = st.session_state.selected_features

        if not selected_features:
            selected_features = default_features

        if page == "Drift Analysis":

            section_heading(
                "Drift detection",
                "Choose the features to compare and run statistical tests."
            )

            features = st.multiselect(
                "Features to analyse",
                common_columns,
                default=[
                    f for f in selected_features
                    if f in common_columns
                ]
            )

            if st.button("Run Drift Detection", use_container_width=True):

                if not features:
                    st.warning("Select at least one feature.")

                else:
                    report = detect_drift(
                        reference,
                        current,
                        features
                    )

                    st.session_state.drift_report = report
                    st.session_state.selected_features = features

                    st.success("Drift analysis completed.")

            if st.session_state.drift_report is not None:

                report = st.session_state.drift_report

                detected = (
                    report["Drift Status"] == "Drift Detected"
                ).sum()

                total = len(report)

                x, y, z = st.columns(3)

                with x:
                    metric_card(
                        "FEATURES TESTED",
                        total,
                        "Statistical comparisons"
                    )

                with y:
                    metric_card(
                        "DRIFT DETECTED",
                        int(detected),
                        "Features with significant changes"
                    )

                with z:
                    metric_card(
                        "NO DRIFT",
                        int((report["Drift Status"] == "No Drift").sum()),
                        "Features without significant drift"
                    )

                st.divider()

                section_heading("Statistical results")

                st.dataframe(
                    report,
                    use_container_width=True,
                    hide_index=True
                )

                st.markdown("### Drift status distribution")

                counts = report["Drift Status"].value_counts()

                fig = px.bar(
                    x=counts.index,
                    y=counts.values,
                    labels={
                        "x": "Drift status",
                        "y": "Number of features"
                    },
                    color=counts.index,
                    color_discrete_sequence=[
                        "#42BBD9", "#55D2AE", "#E9AB68"
                    ]
                )

                fig = style_chart(fig)

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        # =================================================
        # 11. FEATURE EXPLORER
        # =================================================

        elif page == "Feature Explorer":

            section_heading(
                "Feature explorer",
                "Investigate how individual features have changed."
            )

            if not default_features:
                st.warning("No common features available.")
                st.stop()

            selected = st.selectbox(
                "Select feature",
                default_features
            )

            if selected not in current.columns:
                st.warning("This feature is unavailable.")
                st.stop()

            ref_series = reference[selected].dropna()
            cur_series = current[selected].dropna()

            st.markdown(
                f"### Distribution comparison: `{selected}`"
            )

            if (
                pd.api.types.is_numeric_dtype(reference[selected])
                and pd.api.types.is_numeric_dtype(current[selected])
            ):

                plot_data = pd.DataFrame({
                    "Value": pd.concat([
                        pd.to_numeric(ref_series, errors="coerce"),
                        pd.to_numeric(cur_series, errors="coerce")
                    ], ignore_index=True),
                    "Dataset": (
                        ["Reference"] * len(ref_series)
                        + ["Current"] * len(cur_series)
                    )
                }).dropna()

                fig = px.histogram(
                    plot_data,
                    x="Value",
                    color="Dataset",
                    barmode="overlay",
                    opacity=0.65,
                    nbins=30,
                    color_discrete_sequence=[
                        "#43B9E0", "#F0A765"
                    ]
                )

            else:

                ref_dist = (
                    ref_series.astype(str)
                    .value_counts(normalize=True)
                )

                cur_dist = (
                    cur_series.astype(str)
                    .value_counts(normalize=True)
                )

                comparison = pd.DataFrame({
                    "Reference": ref_dist,
                    "Current": cur_dist
                }).fillna(0)

                comparison = comparison.reset_index(
                    names="Category"
                )

                comparison = comparison.melt(
                    id_vars="Category",
                    var_name="Dataset",
                    value_name="Proportion"
                )

                fig = px.bar(
                    comparison,
                    x="Category",
                    y="Proportion",
                    color="Dataset",
                    barmode="group",
                    color_discrete_sequence=[
                        "#43B9E0", "#F0A765"
                    ]
                )

            fig = style_chart(fig)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.divider()

            left, right = st.columns(2)

            with left:
                st.metric(
                    "Reference records",
                    f"{len(ref_series):,}"
                )

            with right:
                st.metric(
                    "Current records",
                    f"{len(cur_series):,}"
                )

        # =================================================
        # 12. REPORTS
        # =================================================

        elif page == "Reports":

            section_heading(
                "Analysis reports",
                "Review and export the latest drift detection results."
            )

            report = st.session_state.drift_report

            if report is None:
                st.info(
                    "No analysis report available. "
                    "Run drift detection first."
                )

            else:

                st.dataframe(
                    report,
                    use_container_width=True,
                    hide_index=True
                )

                csv_data = report.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download Drift Report",
                    data=csv_data,
                    file_name="driftwatch_report.csv",
                    mime="text/csv",
                    use_container_width=True
                )

else:

    if page in ["Drift Analysis", "Feature Explorer", "Reports"]:

        st.info(
            "No datasets loaded yet. Go to Home to use the sample "
            "dataset, or Data Upload to upload your own CSV files."
        )


# =====================================================
# 13. FOOTER
# =====================================================

st.divider()

st.markdown("""
<div style="
    text-align:center;
    padding:20px;
    color:#708BA6;
    font-size:11px;
    letter-spacing:1px;
">
    DRIFTWATCH · ML DATA MONITORING PLATFORM
    <br><br>
    BUILT WITH PYTHON · STREAMLIT · PANDAS · PLOTLY
</div>
""", unsafe_allow_html=True)
