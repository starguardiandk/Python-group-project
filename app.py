import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import json
import numpy as np

# ------------------------------------------------------------
# Page config — must be first Streamlit command
# ------------------------------------------------------------
st.set_page_config(
    page_title="MedCore Revenue Dashboard",
    page_icon="🏥",
    layout="wide"
)

# ------------------------------------------------------------
# Load data
# ------------------------------------------------------------
@st.cache_data
def load_data():
    denial_insurance = pd.read_csv("dashboard_data/denial_by_insurance.csv")
    denial_dept = pd.read_csv("dashboard_data/denial_by_dept.csv")
    payment_outcomes = pd.read_csv("dashboard_data/payment_outcomes.csv")
    workflow_dept = pd.read_csv("dashboard_data/workflow_dept.csv")
    with open("dashboard_data/model_final.pkl", "rb") as f:
        model = pickle.load(f)
    with open("dashboard_data/model_columns.json", "r") as f:
        model_columns = json.load(f)
    return denial_insurance, denial_dept, payment_outcomes, workflow_dept, model, model_columns

denial_insurance, denial_dept, payment_outcomes, workflow_dept, model, model_columns = load_data()

# ------------------------------------------------------------
# Sidebar navigation
# ------------------------------------------------------------
st.sidebar.title("MedCore Health")
st.sidebar.markdown("**Revenue Cycle Management**")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate", [
    "Overview",
    "Denial Analysis",
    "Decision Support Tool",
    "Operational Overview"
])
st.sidebar.markdown("---")
st.sidebar.caption("Group 6")
st.sidebar.caption("Amanda Illeperuma - Jayati Mishra - Edward Li - Heather Craig")
st.sidebar.caption("MedCore AI Consulting Challenge - Department B Revenue Cycle Management")


# ============================================================
# PAGE 1: OVERVIEW
# ============================================================
if page == "Overview":
    st.title("🏥 MedCore Revenue Cycle Dashboard")
    st.markdown("**Department B: Revenue Cycle Management** — AI Consulting Project")
    st.divider()

    # KPI metrics row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Claims", "501,750")
    col2.metric("Overall Denial Rate", "15.2%")
    col3.metric("Revenue at Risk (Denials)", "$46.1M")
    col4.metric("Revenue at Risk (Unpaid)", "$43.2M")

    st.divider()

    col_left, col_right = st.columns(2)

    # Payment outcome pie chart
    with col_left:
        st.subheader("Claim Payment Outcomes")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.pie(
            payment_outcomes["count"],
            labels=payment_outcomes["payment_outcome"],
            autopct="%1.1f%%",
            startangle=90
        )
        ax.set_title("Claim Payment Outcome Breakdown")
        st.pyplot(fig)
        plt.close()

    # Key findings
    with col_right:
        st.subheader("Key Findings")
        st.markdown("""
        - **\$89.3M** combined revenue exposure across 501,750 claims
        - **15.2%** of claims are denied — 76,439 claims
        - **14.3%** of approved claims have no recorded payment date
        - **Self-Pay** patients denied at 27% vs ~14% for insured patients
        - **Nephrology Unit 2** has the highest denial rate (39.2%) and denied value (\$8.2M)
        - Average **49.5 days** from submission to payment for approved claims
        """)
        st.info("⚠️ Revenue figures based on billed amounts, not contracted rates. Actual collectible amounts may be lower.")

    st.divider()
    st.subheader("Combined Revenue Exposure")
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Denied Claims", "$46.1M")
    col_a.caption("76,439 claims")
    col_b.metric("Approved but Unpaid", "$43.2M")
    col_b.caption("71,921 claims")
    col_c.metric("Total Exposure", "$89.3M")
    col_c.caption("148,360 claims at risk")

# ============================================================
# PAGE 2: DENIAL ANALYSIS
# ============================================================
elif page == "Denial Analysis":
    st.title("📊 Denial Analysis")
    st.markdown("Breakdown of claim denial patterns by insurance type and department.")
    st.divider()

    # Row 1: Insurance type
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Denial Rate by Insurance Type")
        denial_insurance_sorted = denial_insurance.sort_values("denial_rate", ascending=False)
        denial_insurance_sorted["denial_rate_pct"] = (denial_insurance_sorted["denial_rate"] * 100).round(1)

        fig, ax = plt.subplots(figsize=(6, 4))
        sns.barplot(
            data=denial_insurance_sorted,
            x="insurance_type_at_claim",
            y="denial_rate_pct",
            ax=ax
        )
        ax.set_title("Denial Rate by Insurance Type")
        ax.set_xlabel("Insurance Type")
        ax.set_ylabel("Denial Rate (%)")
        st.pyplot(fig)
        plt.close()

    with col_right:
        st.subheader("Total Denied Claims by Insurance Type")
        denial_insurance_sorted2 = denial_insurance.sort_values("total_denied", ascending=False)

        fig, ax = plt.subplots(figsize=(6, 4))
        sns.barplot(
            data=denial_insurance_sorted2,
            x="insurance_type_at_claim",
            y="total_denied",
            ax=ax
        )
        ax.set_title("Total Denied Claims by Insurance Type")
        ax.set_xlabel("Insurance Type")
        ax.set_ylabel("Total Denied Claims")
        st.pyplot(fig)
        plt.close()

    st.caption("⚠️ Self-Pay denial rate (27%) may not be directly comparable to insured denial rates — the meaning of 'denial' differs for patients without insurance.")

    st.divider()

    # Row 2: Department analysis
    st.subheader("Top 10 Departments by Denial Rate")

    col_left2, col_right2 = st.columns(2)

    with col_left2:
        top10_rate = denial_dept.sort_values("denial_rate", ascending=False).head(10).copy()
        top10_rate["denial_rate_pct"] = (top10_rate["denial_rate"] * 100).round(1)

        fig, ax = plt.subplots(figsize=(7, 5))
        sns.barplot(
            data=top10_rate,
            x="denial_rate_pct",
            y="department_name",
            ax=ax
        )
        ax.set_title("Top 10 Departments by Denial Rate")
        ax.set_xlabel("Denial Rate (%)")
        ax.set_ylabel("Department")
        st.pyplot(fig)
        plt.close()

    with col_right2:
        top10_value = denial_dept.sort_values("denied_value", ascending=False).head(10).copy()
        top10_value["denied_value_M"] = (top10_value["denied_value"] / 1_000_000).round(2)

        fig, ax = plt.subplots(figsize=(7, 5))
        sns.barplot(
            data=top10_value,
            x="denied_value_M",
            y="department_name",
            ax=ax
        )
        ax.set_title("Top 10 Departments by Denied Claim Value")
        ax.set_xlabel("Denied Value ($M)")
        ax.set_ylabel("Department")
        st.pyplot(fig)
        plt.close()

    st.divider()

    # Full department table
    st.subheader("Full Department Denial Summary")
    display_dept = denial_dept.copy()
    display_dept["denial_rate"] = (display_dept["denial_rate"] * 100).round(1)
    display_dept["denied_value"] = display_dept["denied_value"].apply(lambda x: f"${x:,.0f}")
    display_dept.columns = ["Department", "Total Claims", "Total Denied", "Denial Rate (%)", "Denied Value"]
    st.dataframe(display_dept.sort_values("Denial Rate (%)", ascending=False), use_container_width=True)

# ============================================================
# PAGE 3: DECISION SUPPORT TOOL
# ============================================================
elif page == "Decision Support Tool":
    st.title("🤖 Claim Denial Risk Scorer")
    st.markdown("Enter claim details below to get a denial risk probability score.")
    st.divider()

    # Load department risk scores
    @st.cache_data
    def load_dept_risk():
        return pd.read_csv("dashboard_data/dept_risk_scores.csv")

    dept_risk = load_dept_risk()
    dept_risk_dict = dict(zip(dept_risk["department_name"], dept_risk["claim_denial_risk"]))

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Claim Details")

        insurance_type = st.selectbox("Insurance Type", [
            "Employer", "Private", "Public", "Self-Pay", "Unknown"
        ])

        department_name = st.selectbox("Department", sorted(dept_risk_dict.keys()))

        # Auto-fill claim_denial_risk based on selected department
        claim_denial_risk = dept_risk_dict.get(department_name, 0.15)
        st.info(f"Department Denial Risk Score: **{claim_denial_risk:.3f}** (auto-filled from department selection)")

        claim_amount = st.number_input(
            "Claim Amount ($)",
            min_value=0.0,
            max_value=15000.0,
            value=600.0,
            step=50.0
        )

        wait_days = st.slider("Wait Days", min_value=0, max_value=73, value=15)

    with col_right:
        st.subheader("Risk Assessment")

        if st.button("Calculate Denial Risk", type="primary"):
            # Build input row matching model columns
            input_data = pd.DataFrame(0, index=[0], columns=model_columns)

            if "claim_amount" in input_data.columns:
                input_data["claim_amount"] = claim_amount
            if "wait_days_clean" in input_data.columns:
                input_data["wait_days_clean"] = wait_days
            if "claim_denial_risk" in input_data.columns:
                input_data["claim_denial_risk"] = claim_denial_risk

            ins_col = f"insurance_type_at_claim_{insurance_type}"
            if ins_col in input_data.columns:
                input_data[ins_col] = 1

            dept_col = f"department_name_{department_name}"
            if dept_col in input_data.columns:
                input_data[dept_col] = 1

            prob = model.predict_proba(input_data)[0][1]
            prediction = model.predict(input_data)[0]

            if prob >= 0.5:
                st.error(f"⚠️ High Denial Risk: {prob:.1%}")
            elif prob >= 0.3:
                st.warning(f"⚠️ Moderate Denial Risk: {prob:.1%}")
            else:
                st.success(f"✅ Low Denial Risk: {prob:.1%}")

            st.metric("Denial Probability", f"{prob:.1%}")
            st.metric("Model Prediction", "Likely Denied" if prediction == 1 else "Likely Approved")

            st.divider()
            st.markdown("**What this means:**")
            if prob >= 0.5:
                st.markdown("This claim has a high likelihood of denial. Recommend manual review before submission.")
            elif prob >= 0.3:
                st.markdown("This claim has elevated denial risk. Consider reviewing documentation before submission.")
            else:
                st.markdown("This claim has a low denial risk based on available information.")

            st.caption("⚠️ This score is a decision-support tool only. Final submission decisions should involve human review.")

    st.divider()
    st.subheader("Model Performance Summary")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Model Type", "Decision Tree")
    col2.metric("Recall (Denied)", "65%")
    col3.metric("Precision (Denied)", "23%")
    col4.metric("Overall Accuracy", "62.3%")
    st.caption("Model catches 65% of actual denials. For every 4 flagged claims, approximately 1 is a true denial.")

# ============================================================
# PAGE 4: OPERATIONAL OVERVIEW
# ============================================================
elif page == "Operational Overview":
    st.title("⚙️ Operational Overview")
    st.markdown("Claim Review task analysis by department. Note: workflow error rate was not found to directly correlate with claim denial rate (correlation = -0.076).")
    st.divider()

    @st.cache_data
    def load_claim_review():
        return pd.read_csv("dashboard_data/claim_review_by_dept.csv")

    claim_review_dept = load_claim_review()

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Claim Review Volume by Department (Top 15)")
        top_volume = claim_review_dept.sort_values("total_claim_review_tasks", ascending=False).head(15)

        fig, ax = plt.subplots(figsize=(7, 6))
        sns.barplot(data=top_volume, x="total_claim_review_tasks", y="department_name", ax=ax)
        ax.set_title("Total Claim Review Tasks by Department")
        ax.set_xlabel("Total Tasks")
        ax.set_ylabel("Department")
        st.pyplot(fig)
        plt.close()

    with col_right:
        st.subheader("Avg Manual Minutes per Claim Review (Top 15)")
        top_minutes = claim_review_dept.sort_values("avg_manual_minutes", ascending=False).head(15)

        fig, ax = plt.subplots(figsize=(7, 6))
        sns.barplot(data=top_minutes, x="avg_manual_minutes", y="department_name", ax=ax)
        ax.set_title("Avg Manual Minutes per Claim Review Task")
        ax.set_xlabel("Avg Minutes")
        ax.set_ylabel("Department")
        st.pyplot(fig)
        plt.close()

    st.divider()

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Claim Review Tasks", f"{claim_review_dept['total_claim_review_tasks'].sum():,}")
    col2.metric("Avg Minutes per Task (overall)", f"{claim_review_dept['avg_manual_minutes'].mean():.1f}")
    col3.metric("Total Manual Hours (Claim Review)", f"{claim_review_dept['total_manual_minutes'].sum() / 60:,.0f}")

    st.divider()
    st.subheader("Full Claim Review Department Table")
    display_cr = claim_review_dept[["department_name", "total_claim_review_tasks", "avg_manual_minutes", "total_manual_minutes"]].copy()
    display_cr["avg_manual_minutes"] = display_cr["avg_manual_minutes"].round(1)
    display_cr["total_manual_minutes"] = display_cr["total_manual_minutes"].apply(lambda x: f"{x:,.0f}")
    display_cr.columns = ["Department", "Total Claim Review Tasks", "Avg Minutes per Task", "Total Minutes"]
    st.dataframe(display_cr.sort_values("Avg Minutes per Task", ascending=False), use_container_width=True)

    st.caption("Departments with high average manual minutes per claim review task are candidates for process automation or workflow optimization.")
