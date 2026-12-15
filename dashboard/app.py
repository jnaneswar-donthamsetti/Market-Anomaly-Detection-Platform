
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

API_URL = "http://127.0.0.1:8000"

BASE_DIR = Path(__file__).resolve().parent.parent
ENSEMBLE_FILE = BASE_DIR / "data" / "processed" / "ensemble_results.csv"

st.set_page_config(
    page_title="Market Anomaly Detection",
    page_icon="📊",
    layout="wide"
)


# --------------------------------------------------
# DATA FETCHING
# --------------------------------------------------

@st.cache_data(ttl=10)
def get_data(endpoint):
    try:
        response = requests.get(
            f"{API_URL}/{endpoint}",
            timeout=10
        )
        response.raise_for_status()
        return response.json()

    except requests.exceptions.RequestException as error:
        st.error(f"API connection failed: {error}")
        return None


@st.cache_data(ttl=30)
def get_transaction_data():
    if not ENSEMBLE_FILE.exists():
        return None

    try:
        return pd.read_csv(ENSEMBLE_FILE)
    except Exception as error:
        st.error(f"Could not read transaction dataset: {error}")
        return None


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("📊 Market Anomaly Detection Dashboard")

st.caption(
    "Fraud Detection and Market Manipulation Surveillance Platform"
)

st.divider()


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

alerts_data = get_data("alerts")
investigations_data = get_data("investigations")
summary_data = get_data("dashboard/summary")
transactions = get_transaction_data()

if alerts_data is None or investigations_data is None:
    st.warning(
        "Unable to connect to the API. "
        "Please start the Docker API container."
    )
    st.stop()

alerts = pd.DataFrame(alerts_data)
investigations = pd.DataFrame(investigations_data)

if alerts.empty:
    st.info("No anomaly alerts are currently available.")
    st.stop()


# --------------------------------------------------
# DASHBOARD METRICS
# --------------------------------------------------

st.subheader("System Overview")

total_transactions = (
    len(transactions)
    if transactions is not None
    else 0
)

total_alerts = len(alerts)

if transactions is not None and "ensemble_prediction" in transactions.columns:
    total_anomalies = int(
        pd.to_numeric(
            transactions["ensemble_prediction"],
            errors="coerce"
        ).fillna(0).sum()
    )
else:
    total_anomalies = total_alerts

critical_count = (
    alerts["risk_level"].astype(str).str.upper() == "CRITICAL"
).sum() if "risk_level" in alerts.columns else 0

pending_count = (
    investigations["investigation_status"].astype(str).str.upper()
    == "PENDING"
).sum() if "investigation_status" in investigations.columns else 0

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Transactions", f"{total_transactions:,}")
col2.metric("Anomalies Detected", f"{total_anomalies:,}")
col3.metric("Critical Alerts", f"{critical_count:,}")
col4.metric("Pending Investigations", f"{pending_count:,}")

if total_transactions > 0:
    anomaly_rate = total_anomalies / total_transactions * 100
    st.caption(f"Anomaly detection rate: {anomaly_rate:.2f}%")

st.divider()


# --------------------------------------------------
# RISK DISTRIBUTION
# --------------------------------------------------

st.subheader("Risk Level Analysis")

risk_order = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]

if "risk_level" in alerts.columns:
    alerts["risk_level"] = alerts["risk_level"].astype(str).str.upper()

    risk_counts = (
        alerts["risk_level"]
        .value_counts()
        .reindex(risk_order, fill_value=0)
        .rename_axis("Risk Level")
        .reset_index(name="Alert Count")
    )

    col1, col2 = st.columns(2)

    with col1:
        fig = px.pie(
            risk_counts,
            names="Risk Level",
            values="Alert Count",
            title="Risk Level Distribution",
            hole=0.45
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.bar(
            risk_counts,
            x="Risk Level",
            y="Alert Count",
            title="Alerts by Risk Level",
            text="Alert Count"
        )

        st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------
# RISK SCORE DISTRIBUTION
# --------------------------------------------------

if "risk_score" in alerts.columns:
    st.subheader("Risk Score Analysis")

    fig = px.histogram(
        alerts,
        x="risk_score",
        nbins=20,
        title="Distribution of Alert Risk Scores",
        labels={"risk_score": "Risk Score"}
    )

    st.plotly_chart(fig, use_container_width=True)


st.divider()


# --------------------------------------------------
# ALERT MANAGEMENT
# --------------------------------------------------

st.subheader("Market Anomaly Alerts")

search_text = st.text_input(
    "Search alerts by Alert ID or Transaction ID"
)

selected_risk = st.selectbox(
    "Filter by Risk Level",
    ["ALL", "CRITICAL", "HIGH", "MEDIUM", "LOW"]
)

filtered_alerts = alerts.copy()

if selected_risk != "ALL" and "risk_level" in filtered_alerts.columns:
    filtered_alerts = filtered_alerts[
        filtered_alerts["risk_level"] == selected_risk
    ]

if search_text:
    search_mask = (
        filtered_alerts.astype(str)
        .apply(
            lambda column: column.str.contains(
                search_text,
                case=False,
                na=False
            )
        )
        .any(axis=1)
    )

    filtered_alerts = filtered_alerts[search_mask]

alert_columns = [
    column for column in [
        "alert_id",
        "transaction_id",
        "risk_score",
        "risk_level",
        "priority",
        "alert_status"
    ]
    if column in filtered_alerts.columns
]

st.dataframe(
    filtered_alerts[alert_columns],
    use_container_width=True,
    hide_index=True
)

st.caption(f"Showing {len(filtered_alerts)} of {total_alerts} alerts")


# --------------------------------------------------
# INVESTIGATION ANALYSIS
# --------------------------------------------------

st.divider()

st.subheader("Investigation Management")

if not investigations.empty:

    if "investigation_status" in investigations.columns:

        status_counts = (
            investigations["investigation_status"]
            .astype(str)
            .str.upper()
            .value_counts()
            .rename_axis("Status")
            .reset_index(name="Count")
        )

        fig = px.bar(
            status_counts,
            x="Status",
            y="Count",
            title="Investigation Status Distribution",
            text="Count"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        investigations,
        use_container_width=True,
        hide_index=True
    )

else:
    st.info("No investigation records available.")


# --------------------------------------------------
# UPDATE INVESTIGATION
# --------------------------------------------------

st.divider()

st.subheader("Update Investigation")

if not investigations.empty and "investigation_id" in investigations.columns:

    investigation_ids = investigations["investigation_id"].dropna().astype(str).tolist()

    with st.form("investigation_update_form"):

        selected_id = st.selectbox(
            "Select Investigation",
            investigation_ids
        )

        disposition = st.selectbox(
            "Investigation Disposition",
            [
                "CONFIRMED_ANOMALY",
                "FALSE_POSITIVE",
                "NEEDS_REVIEW",
                "ESCALATED"
            ]
        )

        assigned_analyst = st.text_input(
            "Assigned Analyst",
            value="UNASSIGNED"
        )

        analyst_comments = st.text_area(
            "Analyst Comments"
        )

        submitted = st.form_submit_button("Submit Investigation Update")

        if submitted:

            payload = {
                "disposition": disposition,
                "assigned_analyst": assigned_analyst,
                "analyst_comments": analyst_comments
            }

            try:
                response = requests.patch(
                    f"{API_URL}/investigations/{selected_id}",
                    json=payload,
                    timeout=10
                )

                response.raise_for_status()

                st.success("Investigation updated successfully!")

                st.cache_data.clear()
                st.rerun()

            except requests.exceptions.RequestException as error:
                st.error(f"Could not update investigation: {error}")


# --------------------------------------------------
# FOOTER AND REFRESH
# --------------------------------------------------

st.divider()

if st.button("🔄 Refresh Dashboard"):
    st.cache_data.clear()
    st.rerun()

st.caption("Market Anomaly Detection and Surveillance Platform")
