
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import os

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="DriftWatch | ML Monitoring",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. CUSTOM UI / UX STYLING
# ==========================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(135deg, #08111f 0%, #101c30 55%, #0b1728 100%);
    color: #e8eef7;
}

/* Remove default top spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0b1525;
    border-right: 1px solid rgba(120, 160, 210, 0.15);
}

/* Animated title */
.hero-title {
    font-size: 3.2rem;
    font-weight: 800;
    letter-spacing: -1.5px;
    background: linear-gradient(90deg, #ffffff, #55c7ff, #70e1c1, #ffffff);
    background-size: 250% auto;
    color: transparent;
    background-clip: text;
    -webkit-background-clip: text;
    animation: gradientMove 5s linear infinite;
    margin-bottom: 0;
}

@keyframes gradientMove {
    to {
        background-position: 250% center;
    }
}

.hero-subtitle {
    color: #91a9c5;
    font-size: 1.05rem;
    margin-top: 5px;
    margin-bottom: 25px;
}

/* Section headings */
.section-heading {
    color: #f1f6ff;
    font-size: 1.45rem;
    font-weight: 700;
    margin-top: 1.2rem;
    margin-bottom: 0.3rem;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(145deg, #172840, #102036);
    border: 1px solid rgba(102, 180, 230, 0.18);
    border-radius: 15px;
    padding: 20px 18px;
    min-height: 125px;
    transition: all 0.3s ease;
    box-shadow: 0 5px 20px rgba(0, 0, 0, 0.15);
}

.metric-card:hover {
    transform: translateY(-5px);
    border-color: #43bde8;
    box-shadow: 0 8px 28px rgba(35, 170, 220, 0.15);
}

.metric-label {
    color: #9db2cc;
    font-size: 0.88rem;
    font-weight: 500;
}

.metric-value {
    color: #f4f8ff;
    font-size: 2rem;
    font-weight: 750;
    margin-top: 9px;
}

.metric-description {
    color: #718ba8;
    font-size: 0.75rem;
    margin-top: 3px;
}

/* General containers */
div[data-testid="stDataFrame"] {
    border: 1px solid rgba(130, 170, 210, 0.15);
    border-radius: 10px;
}

/* Buttons */
.stButton > button {
    border-radius: 9px;
    border: 1px solid #328ebc;
    background: #173c5b;
    color: white;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: #24648c;
    border-color: #64cfff;
    color: white;
}

/* Divider */
hr {
    border-color: rgba(130, 170, 210, 0.15);
}

/* Captions */
.stCaption {
    color: #8198b3;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. DATA LOADING
# ==========================================

@st.cache_data
def load_data():

    reference = pd.read_csv("data/reference_data.csv")
    drifted = pd.read_csv("data/drifted_data.csv")
    drift_report = pd.read_csv("reports/drift_report.csv")
    performance_report = pd.read_csv(
        "reports/performance_report.csv"
    )

    return reference, drifted, drift_report, performance_report


required_files = [
    "data/reference_data.csv",
    "data/drifted_data.csv",
    "reports/drift_report.csv",
    "reports/performance_report.csv"
]

missing_files = [
    file for file in required_files
    if not os.path.exists(file)
]

if missing_files:

    st.error("Some project files are missing:")

    for file in missing_files:
        st.write(f"- {file}")

    st.info(
        "Run Modules 2, 3, 4 and 5 successfully "
        "before opening the dashboard."
    )

    st.stop()


# Refresh button
if st.sidebar.button("↻ Refresh Dashboard"):

    st.cache_data.clear()
    st.rerun()


reference, drifted, drift_report, performance_report = load_data()


# ==========================================
# 4. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.markdown(
    """
    <h2 style="color:#65c9ef; margin-bottom:0;">📡 DriftWatch</h2>
    <p style="color:#829bb8; font-size:13px;">
    ML Monitoring Platform
    </p>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Drift Detection",
        "Feature Analysis",
        "Model Performance"
    ]
)

st.sidebar.divider()

st.sidebar.markdown(
    """
    <p style="color:#8198b3; font-size:12px;">
    PROJECT STATUS
    </p>
    <p style="color:#65d6b2; font-size:14px;">
    ● Monitoring Active
    </p>
    """,
    unsafe_allow_html=True
)


# ==========================================
# 5. HEADER
# ==========================================

st.markdown(
    '<div class="hero-title">DriftWatch</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="hero-subtitle">'
    'ML Model Drift Detection & Monitoring System'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# 6. CALCULATE PROJECT METRICS
# ==========================================

total_records = len(reference)

total_features = len(
    reference.drop(columns=["Churn"], errors="ignore").columns
)

detected_drift = (
    drift_report["Drift Status"] == "Drift Detected"
).sum()

total_tested = len(drift_report)


# ==========================================
# 7. HELPER FUNCTION FOR METRIC CARDS
# ==========================================

def metric_card(label, value, description):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-description">{description}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# 8. OVERVIEW PAGE
# ==========================================

if page == "Overview":

    st.markdown(
        '<div class="section-heading">System Overview</div>',
        unsafe_allow_html=True
    )

    st.write(
        "A central view of your dataset, drift detection "
        "results and monitoring activity."
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "REFERENCE RECORDS",
            f"{total_records:,}",
            "Baseline test records"
        )

    with c2:
        metric_card(
            "TOTAL FEATURES",
            total_features,
            "Input features monitored"
        )

    with c3:
        metric_card(
            "FEATURES TESTED",
            total_tested,
            "Statistical comparisons"
        )

    with c4:
        metric_card(
            "DRIFT DETECTED",
            int(detected_drift),
            "Features showing drift"
        )

    st.divider()

    left, right = st.columns([1.2, 1])

    with left:

        st.markdown("### Drift Detection Status")

        status_counts = (
            drift_report["Drift Status"].value_counts()
        )

        fig, ax = plt.subplots(figsize=(7, 4))

        fig.patch.set_facecolor("#142238")
        ax.set_facecolor("#142238")

        status_counts.plot(
            kind="bar",
            ax=ax,
            color="#45b8d5",
            width=0.55
        )

        ax.set_ylabel(
            "Number of Features",
            color="#dce8f5"
        )

        ax.set_xlabel("")

        ax.tick_params(colors="#c1d1e2")

        ax.set_title(
            "Feature Drift Summary",
            color="white",
            fontsize=13,
            pad=15
        )

        ax.spines["bottom"].set_color("#52677f")
        ax.spines["left"].set_color("#52677f")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.grid(
            axis="y",
            alpha=0.15,
            color="white"
        )

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with right:

        st.markdown("### Monitoring Summary")

        if detected_drift > 0:

            st.warning(
                f"{detected_drift} features show statistically "
                "significant drift."
            )

        else:

            st.success(
                "No statistically significant drift detected."
            )

        st.write(
            "DriftWatch compares a reference dataset with "
            "a simulated drifted dataset using statistical tests."
        )

        st.info(
            "Use the sidebar to explore individual features "
            "and model performance."
        )

    st.divider()

    st.markdown("### Recent Drift Results")

    st.dataframe(
        drift_report,
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# 9. DRIFT DETECTION PAGE
# ==========================================

elif page == "Drift Detection":

    st.markdown(
        '<div class="section-heading">Drift Detection Analysis</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Statistical comparison of reference data "
        "and simulated drifted data."
    )

    st.dataframe(
        drift_report,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.markdown("### Drift Status Distribution")

    status_counts = drift_report["Drift Status"].value_counts()

    fig, ax = plt.subplots(figsize=(9, 4))

    fig.patch.set_facecolor("#142238")
    ax.set_facecolor("#142238")

    status_counts.plot(
        kind="bar",
        ax=ax,
        color="#53c6b0",
        width=0.5
    )

    ax.set_ylabel("Number of Features", color="white")
    ax.set_xlabel("")
    ax.tick_params(colors="#dce8f5")

    ax.set_title(
        "Drift Detection Results",
        color="white",
        fontsize=14
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(axis="y", alpha=0.15)

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ==========================================
# 10. FEATURE ANALYSIS PAGE
# ==========================================

elif page == "Feature Analysis":

    st.markdown(
        '<div class="section-heading">Feature Distribution Analysis</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Select a feature to compare its distribution "
        "between reference and drifted datasets."
    )

    available_features = [
        column
        for column in reference.columns
        if column != "Churn"
    ]

    selected_feature = st.selectbox(
        "Select feature",
        available_features
    )

    st.divider()

    if pd.api.types.is_numeric_dtype(
        reference[selected_feature]
    ):

        fig, ax = plt.subplots(figsize=(10, 4))

        fig.patch.set_facecolor("#142238")
        ax.set_facecolor("#142238")

        ax.hist(
            reference[selected_feature].dropna(),
            bins=25,
            alpha=0.65,
            label="Reference Data",
            color="#45b8d5"
        )

        ax.hist(
            drifted[selected_feature].dropna(),
            bins=25,
            alpha=0.65,
            label="Drifted Data",
            color="#efaa67"
        )

        ax.set_title(
            f"Distribution of {selected_feature}",
            color="white",
            fontsize=14
        )

        ax.set_xlabel(selected_feature, color="white")
        ax.set_ylabel("Frequency", color="white")

        ax.tick_params(colors="#dce8f5")
        ax.legend(facecolor="#1c3049", labelcolor="white")

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    else:

        reference_distribution = (
            reference[selected_feature]
            .value_counts(normalize=True)
        )

        drifted_distribution = (
            drifted[selected_feature]
            .value_counts(normalize=True)
        )

        distribution_comparison = pd.DataFrame({
            "Reference Data": reference_distribution,
            "Drifted Data": drifted_distribution
        }).fillna(0)

        st.markdown("### Category Distribution Comparison")

        st.bar_chart(
            distribution_comparison,
            use_container_width=True
        )


# ==========================================
# 11. MODEL PERFORMANCE PAGE
# ==========================================

elif page == "Model Performance":

    st.markdown(
        '<div class="section-heading">Model Performance Monitoring</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Compare baseline model performance on reference "
        "and simulated drifted data."
    )

    st.dataframe(
        performance_report.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.markdown("### Performance Comparison")

    performance_chart = performance_report.set_index(
        "Metric"
    )[
        [
            "Reference Performance",
            "Drifted Performance"
        ]
    ]

    fig, ax = plt.subplots(figsize=(10, 4))

    fig.patch.set_facecolor("#142238")
    ax.set_facecolor("#142238")

    performance_chart.plot(
        kind="bar",
        ax=ax,
        color=["#45b8d5", "#e9a45f"],
        width=0.7
    )

    ax.set_title(
        "Model Performance Comparison",
        color="white",
        fontsize=14
    )

    ax.set_xlabel("Evaluation Metrics", color="white")
    ax.set_ylabel("Score", color="white")

    ax.set_ylim(0, 1)
    ax.tick_params(colors="#dce8f5")

    ax.legend(
        facecolor="#1c3049",
        labelcolor="white"
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(axis="y", alpha=0.15)

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ==========================================
# 12. FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        color:#718ba8;
        font-size:12px;
        padding:15px;
    ">
        DRIFTWATCH &nbsp; | &nbsp;
        ML MODEL DRIFT DETECTION AND MONITORING SYSTEM
        <br><br>
        Built with Python · Streamlit · Pandas · Matplotlib
    </div>
    """,
    unsafe_allow_html=True
)
