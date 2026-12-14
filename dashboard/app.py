
import streamlit as st
import json
from pathlib import Path

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Traffic Accident Dashboard",
    page_icon="🚦",
    layout="wide"
)

DATA_FILE = Path(__file__).parent / "dashboard_data.json"


def load_data():
    if DATA_FILE.exists():
        try:
            with open(DATA_FILE, "r") as file:
                return json.load(file)
        except (json.JSONDecodeError, OSError):
            pass

    return {
        "total_objects": 0,
        "active_trajectories": 0,
        "risk_candidates": 0,
        "confirmed_accidents": 0,
        "p1_count": 0,
        "p2_count": 0,
        "p3_count": 0,
        "recent_accidents": []
    }


# DASHBOARD HEADER
st.title("🚦 Traffic Accident Detection System")
st.caption("Real-time Accident Monitoring Dashboard")
st.divider()


# AUTO-REFRESHING DASHBOARD
@st.fragment(run_every="2s")
def dashboard():

    data = load_data()

    st.subheader("System Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Objects Detected", data["total_objects"])
    col2.metric("Active Trajectories", data["active_trajectories"])
    col3.metric("Risk Candidates", data["risk_candidates"])
    col4.metric("Confirmed Accidents", data["confirmed_accidents"])

    st.divider()

    st.subheader("Accident Severity")

    col1, col2, col3 = st.columns(3)

    col1.metric("P1 - Critical", data["p1_count"])
    col2.metric("P2 - Moderate", data["p2_count"])
    col3.metric("P3 - Low", data["p3_count"])

    st.divider()

    st.subheader("Recent Accident Records")

    accidents = data.get("recent_accidents", [])

    if accidents:
        st.dataframe(
            accidents,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No accident records available yet.")

    st.divider()

    st.subheader("System Status")

    st.success("Dashboard is running successfully.")

    st.caption("Dashboard refreshes automatically every 2 seconds.")


dashboard()
