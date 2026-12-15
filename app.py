import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
plt.rcParams["text.parse_math"] = False
from io import BytesIO
from datetime import datetime

# ---------------------------------------------------------
# 1. Page Configuration & Custom Header
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI-Driven Alternative Credit Scoring & XAI Dashboard",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🏦 AI-Driven Alternative Credit Scoring & XAI Dashboard")
st.markdown(
    """
    **Champion Architecture:** Tuned LightGBM (`Test AUC-ROC = 0.7661`) &nbsp;|&nbsp; 
    **Calibrated Cutoff (Youden's J):** `τ = 0.4785` &nbsp;|&nbsp; 
    **Interpretability Layer:** `TreeSHAP`
    """
)
st.divider()

# ---------------------------------------------------------
# 2. Load Serialized Champion Model & TreeExplainer
# ---------------------------------------------------------
@st.cache_resource
def load_model_and_explainer():
    model = joblib.load("LightGBM_best_model.pkl")
    explainer = shap.TreeExplainer(model)
    return model, explainer

try:
    model, explainer = load_model_and_explainer()
except FileNotFoundError:
    st.error("❌ Could not find `LightGBM_best_model.pkl` in the working directory.")
    st.stop()

if hasattr(model, "feature_name_"):
    feature_names = list(model.feature_name_)
elif hasattr(model, "booster_"):
    feature_names = list(model.booster_.feature_name())
else:
    st.error("Unable to extract feature names from the loaded LightGBM model.")
    st.stop()

OPTIMAL_THRESHOLD = 0.4785

# ---------------------------------------------------------
# 3. Sidebar: Demo Presets & Applicant Profile Controls
# ---------------------------------------------------------
st.sidebar.header("📋 Applicant Risk Profile Input")

preset = st.sidebar.radio(
    "Quick Load Test Profile (For Live Demo):",
    ["Low-Risk Solvent Applicant (Approve)", "High-Risk Default Applicant (Reject)", "Custom Input"]
)

if preset == "Low-Risk Solvent Applicant (Approve)":
    def_ext_mean, def_ext_3 = 0.695, 0.718
    def_gender, def_edu, def_car = 0, 1, 1
    def_age_yrs, def_emp_yrs = 34, 12.9
    def_goods, def_credit, def_annuity = 450000.0, 468000.0, 25000.0
    def_prev_annuity, def_prev_app_rate = 15000.0, 0.90
    def_bureau_debt = 12000.0
elif preset == "High-Risk Default Applicant (Reject)":
    def_ext_mean, def_ext_3 = 0.245, 0.210
    def_gender, def_edu, def_car = 1, 3, 0
    def_age_yrs, def_emp_yrs = 23, 0.4
    def_goods, def_credit, def_annuity = 450000.0, 610000.0, 42000.0
    def_prev_annuity, def_prev_app_rate = 6730.0, 0.30
    def_bureau_debt = 2405763.0
else:
    def_ext_mean, def_ext_3 = 0.520, 0.510
    def_gender, def_edu, def_car = 0, 1, 0
    def_age_yrs, def_emp_yrs = 38, 5.0
    def_goods, def_credit, def_annuity = 450000.0, 500000.0, 28000.0
    def_prev_annuity, def_prev_app_rate = 12000.0, 0.70
    def_bureau_debt = 50000.0

st.sidebar.subheader("1. External Credit & Bureau Signals")
ext_source_mean = st.sidebar.slider("External Credit Rating Mean (EXT_SOURCE_MEAN)", 0.01, 0.99, float(def_ext_mean), 0.005)
ext_source_3 = st.sidebar.slider("Specialized Bureau Rating (EXT_SOURCE_3)", 0.01, 0.99, float(def_ext_3), 0.005)
bureau_debt_sum = st.sidebar.number_input("Active Bureau Debt Sum (bureau_amt_debt_sum)", min_value=0.0, max_value=10000000.0, value=float(def_bureau_debt), step=5000.0)

st.sidebar.subheader("2. Current Loan & Leverage Structure")
amt_goods_price = st.sidebar.number_input("Financed Goods Price (AMT_GOODS_PRICE)", min_value=10000.0, max_value=5000000.0, value=float(def_goods), step=10000.0)
amt_credit = st.sidebar.number_input("Requested Credit Amount (AMT_CREDIT)", min_value=10000.0, max_value=5000000.0, value=float(def_credit), step=10000.0)
amt_annuity = st.sidebar.number_input("Monthly Loan Annuity (AMT_ANNUITY)", min_value=1000.0, max_value=300000.0, value=float(def_annuity), step=1000.0)
credit_goods_ratio = amt_credit / amt_goods_price if amt_goods_price > 0 else 1.0
st.sidebar.info(f"📊 **Calculated Leverage (`CREDIT_GOODS_RATIO`):** `{credit_goods_ratio:.2f}`")

st.sidebar.subheader("3. Demographics & Employment Stability")
age_years = st.sidebar.slider("Applicant Age (Years)", 20, 70, int(def_age_yrs))
emp_years = st.sidebar.slider("Employment Tenure (Years)", 0.0, 40.0, float(def_emp_yrs), 0.5)
code_gender = st.sidebar.selectbox("Gender (CODE_GENDER)", options=[0, 1], index=def_gender, format_func=lambda x: "Female (0)" if x == 0 else "Male (1)")
flag_own_car = st.sidebar.selectbox("Owns Car (FLAG_OWN_CAR)", options=[0, 1], index=def_car, format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
edu_type = st.sidebar.selectbox(
    "Education Level (Encoded)",
    options=[0, 1, 2, 3, 4],
    index=def_edu,
    format_func=lambda x: {
        0: "Academic Degree (0)",
        1: "Higher Education (1)",
        2: "Incomplete Higher (2)",
        3: "Lower Secondary (3)",
        4: "Secondary / Special (4)"
    }[x]
)

st.sidebar.subheader("4. Internal Historical Behavior")
prev_annuity_mean = st.sidebar.number_input("Past Mean Loan Annuity (prev_amt_annuity_mean)", min_value=0.0, max_value=200000.0, value=float(def_prev_annuity), step=1000.0)
prev_approval_rate = st.sidebar.slider("Historical Approval Rate (prev_approval_rate)", 0.0, 1.0, float(def_prev_app_rate), 0.05)

# ---------------------------------------------------------
# 4. Construct Realistic Track A Feature Vector (93 Features)
# ---------------------------------------------------------
baseline_defaults = {
    "NAME_CONTRACT_TYPE": 0,
    "FLAG_OWN_REALTY": 1,
    "CNT_CHILDREN": 0,
    "AMT_INCOME_TOTAL": 180000.0,
    "NAME_TYPE_SUITE": 6,
    "NAME_INCOME_TYPE": 7,
    "NAME_FAMILY_STATUS": 1,
    "NAME_HOUSING_TYPE": 1,
    "REGION_POPULATION_RELATIVE": 0.0188,
    "DAYS_REGISTRATION": -4500.0,
    "DAYS_ID_PUBLISH": -3200.0,
    "FLAG_MOBIL": 1,
    "FLAG_EMP_PHONE": 1,
    "FLAG_WORK_PHONE": 0,
    "FLAG_CONT_MOBILE": 1,
    "FLAG_PHONE": 0,
    "FLAG_EMAIL": 0,
    "OCCUPATION_TYPE": 3,
    "CNT_FAM_MEMBERS": 2.0,
    "REGION_RATING_CLIENT": 2,
    "REGION_RATING_CLIENT_W_CITY": 2,
    "WEEKDAY_APPR_PROCESS_START": 2,
    "HOUR_APPR_PROCESS_START": 12,
    "REG_REGION_NOT_LIVE_REGION": 0,
    "REG_REGION_NOT_WORK_REGION": 0,
    "LIVE_REGION_NOT_WORK_REGION": 0,
    "REG_CITY_NOT_LIVE_CITY": 0 if preset != "High-Risk Default Applicant (Reject)" else 1,
    "REG_CITY_NOT_WORK_CITY": 0,
    "LIVE_CITY_NOT_WORK_CITY": 0,
    "ORGANIZATION_TYPE": 5,
    "EXT_SOURCE_1": ext_source_mean,
    "EXT_SOURCE_2": ext_source_mean,
    "OBS_30_CNT_SOCIAL_CIRCLE": 0.0,
    "DEF_30_CNT_SOCIAL_CIRCLE": 0.0,
    "OBS_60_CNT_SOCIAL_CIRCLE": 0.0,
    "DEF_60_CNT_SOCIAL_CIRCLE": 0.0,
    "DAYS_LAST_PHONE_CHANGE": -1200.0 if preset != "High-Risk Default Applicant (Reject)" else -60.0,
    "AMT_REQ_CREDIT_BUREAU_HOUR": 0.0,
    "AMT_REQ_CREDIT_BUREAU_DAY": 0.0,
    "AMT_REQ_CREDIT_BUREAU_WEEK": 0.0,
    "AMT_REQ_CREDIT_BUREAU_MON": 0.0,
    "AMT_REQ_CREDIT_BUREAU_QRT": 0.0,
    "AMT_REQ_CREDIT_BUREAU_YEAR": 1.0,
    "bureau_loan_count": 4.0,
    "bureau_days_credit_mean": -1050.0,
    "bureau_overdue_max": 0.0 if preset != "High-Risk Default Applicant (Reject)" else 45.0,
    "bureau_amt_credit_sum": bureau_debt_sum * 1.5,
    "bureau_active_count": 2.0,
    "bureau_credit_types": 2.0,
    "prev_app_count": 3.0,
    "prev_approved_count": 3.0 if preset != "High-Risk Default Applicant (Reject)" else 1.0,
    "prev_refused_count": 0.0 if preset != "High-Risk Default Applicant (Reject)" else 2.0,
    "prev_amt_credit_mean": amt_credit * 0.85,
    "prev_days_decision_mean": -900.0,
    "ANNUITY_INCOME_RATIO": amt_annuity / 180000.0,
    "CREDIT_INCOME_RATIO": amt_credit / 180000.0,
    "INCOME_PER_PERSON": 90000.0,
}

input_data = pd.DataFrame(0.0, index=[0], columns=feature_names)
for col, val in baseline_defaults.items():
    if col in input_data.columns:
        input_data[col] = val

feature_mapping = {
    "EXT_SOURCE_MEAN": ext_source_mean,
    "EXT_SOURCE_3": ext_source_3,
    "EXT_SOURCE_2": ext_source_mean,
    "EXT_SOURCE_1": ext_source_mean,
    "bureau_amt_debt_sum": bureau_debt_sum,
    "AMT_GOODS_PRICE": amt_goods_price,
    "AMT_CREDIT": amt_credit,
    "AMT_ANNUITY": amt_annuity,
    "CREDIT_GOODS_RATIO": credit_goods_ratio,
    "DAYS_BIRTH": -int(age_years * 365.25),
    "AGE_YEARS": float(age_years),
    "DAYS_EMPLOYED": -int(emp_years * 365.25),
    "EMPLOYED_TO_AGE": round(emp_years / age_years, 3),
    "CODE_GENDER": code_gender,
    "FLAG_OWN_CAR": flag_own_car,
    "NAME_EDUCATION_TYPE": edu_type,
    "prev_amt_annuity_mean": prev_annuity_mean,
    "prev_approval_rate": prev_approval_rate,
}

for col, val in feature_mapping.items():
    if col in input_data.columns:
        input_data[col] = val

# ---------------------------------------------------------
# 5. Real-Time Inference & Risk Gauge Output
# ---------------------------------------------------------
default_prob = float(model.predict_proba(input_data)[0, 1])
is_rejected = default_prob >= OPTIMAL_THRESHOLD
decision_label = "REJECTED (HIGH RISK)" if is_rejected else "APPROVED (LOW RISK)"

col1, col2, col3 = st.columns([1.1, 1.1, 1.8])

with col1:
    st.metric(
        label="Predicted Default Probability",
        value=f"{default_prob * 100:.2f}%",
        delta=f"{(default_prob - OPTIMAL_THRESHOLD) * 100:+.2f}% vs Cutoff",
        delta_color="inverse"
    )
    st.progress(min(max(default_prob, 0.0), 1.0))

with col2:
    st.metric(
        label="Youden's J Threshold (τ)",
        value=f"{OPTIMAL_THRESHOLD * 100:.2f}%",
        delta="Calibrated Risk Cutoff",
        delta_color="off"
    )
    st.progress(OPTIMAL_THRESHOLD)

with col3:
    if is_rejected:
        st.error(
            f"### ❌ DECISION: {decision_label}\n"
            f"Predicted risk (**{default_prob*100:.2f}%**) exceeds the calibrated Youden threshold (**47.85%**). Manual underwriting review or collateral required."
        )
    else:
        st.success(
            f"### ✅ DECISION: {decision_label}\n"
            f"Predicted risk (**{default_prob*100:.2f}%**) is safely below the calibrated Youden threshold (**47.85%**). Eligible for automated credit approval."
        )

st.divider()

# ---------------------------------------------------------
# 6. High-Resolution Local TreeSHAP Waterfall Explanation
# ---------------------------------------------------------
st.subheader("🔍 Local Decision Explainability (TreeSHAP Waterfall Attribution)")
st.markdown(
    "Decomposes how individual applicant attributes push the predicted default log-odds **rightward (red, increasing risk)** or **leftward (blue, mitigating risk)** from the population expectation $E[f(X)]$."
)

shap_values = explainer(input_data)
single_exp = shap_values[0, :, 1] if len(shap_values.shape) == 3 else shap_values[0]

fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=300)
shap.plots.waterfall(single_exp, max_display=10, show=False)
plt.title(f"Individual Credit Risk Attribution — {decision_label} (Prob: {default_prob*100:.2f}%)", fontsize=12, pad=12)
plt.tight_layout()
st.pyplot(fig)

# Save high-res plot buffer for download
img_buffer = BytesIO()
fig.savefig(img_buffer, format="png", dpi=300, bbox_inches="tight")
img_buffer.seek(0)

# Automated Natural-Language Audit Summary
shap_df = pd.DataFrame({
    "Feature": feature_names,
    "Input_Value": input_data.iloc[0].values,
    "SHAP_Value": single_exp.values
}).sort_values(by="SHAP_Value", ascending=False)

top_risk_drivers = shap_df[shap_df["SHAP_Value"] > 0].head(3)
top_safe_drivers = shap_df[shap_df["SHAP_Value"] < 0].tail(3).iloc[::-1]

c1, c2 = st.columns(2)
with c1:
    st.markdown("**🔺 Top Risk-Increasing Drivers (Pushing Toward Rejection):**")
    for _, row in top_risk_drivers.iterrows():
        st.write(f"- `{row['Feature']}` (val={row['Input_Value']:.2f}): **+{row['SHAP_Value']:.4f}** log-odds")

with c2:
    st.markdown("**🔹 Top Risk-Mitigating Drivers (Pushing Toward Approval):**")
    for _, row in top_safe_drivers.iterrows():
        st.write(f"- `{row['Feature']}` (val={row['Input_Value']:.2f}): **{row['SHAP_Value']:.4f}** log-odds")

# ---------------------------------------------------------
# 7. Exportable Regulatory Audit Summary & Plot Download
# ---------------------------------------------------------
st.divider()
st.subheader("📄 Regulatory Audit & Reporting Export")

audit_lines = [
    "====================================================================",
    "AI-DRIVEN ALTERNATIVE CREDIT SCORING — AUTOMATED AUDIT DECISION RECORD",
    "====================================================================",
    f"Timestamp               : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    f"Champion Model          : LightGBM (Test AUC-ROC = 0.7661)",
    f"Calibrated Cutoff (τ)   : {OPTIMAL_THRESHOLD:.4f} (47.85% via Youden's J)",
    f"Predicted Default Prob  : {default_prob:.4f} ({default_prob*100:.2f}%)",
    f"Final Credit Decision   : {decision_label}",
    "--------------------------------------------------------------------",
    "KEY APPLICANT INPUT PARAMETERS:",
    f"  - EXT_SOURCE_MEAN       : {ext_source_mean:.3f}",
    f"  - EXT_SOURCE_3          : {ext_source_3:.3f}",
    f"  - bureau_amt_debt_sum   : {bureau_debt_sum:,.2f}",
    f"  - AMT_GOODS_PRICE       : {amt_goods_price:,.2f}",
    f"  - AMT_CREDIT            : {amt_credit:,.2f}",
    f"  - CREDIT_GOODS_RATIO    : {credit_goods_ratio:.2f}",
    f"  - Applicant Age (Years) : {age_years}",
    f"  - Employment Tenure(Yrs): {emp_years:.1f}",
    f"  - prev_approval_rate    : {prev_approval_rate:.2f}",
    "--------------------------------------------------------------------",
    "TOP RISK-INCREASING DRIVERS (TreeSHAP):",
]
for _, r in top_risk_drivers.iterrows():
    audit_lines.append(f"  + {r['Feature']:<25} (val={r['Input_Value']:.2f}) -> +{r['SHAP_Value']:.4f} log-odds")

audit_lines.append("TOP RISK-MITIGATING DRIVERS (TreeSHAP):")
for _, r in top_safe_drivers.iterrows():
    audit_lines.append(f"  - {r['Feature']:<25} (val={r['Input_Value']:.2f}) -> {r['SHAP_Value']:.4f} log-odds")
audit_lines.append("====================================================================")

audit_report_text = "\n".join(audit_lines)

dl_col1, dl_col2 = st.columns(2)
with dl_col1:
    st.download_button(
        label="📥 Download Regulatory Audit Summary (.txt)",
        data=audit_report_text,
        file_name=f"Credit_Audit_{'REJECT' if is_rejected else 'APPROVE'}.txt",
        mime="text/plain"
    )
with dl_col2:
    st.download_button(
        label="🖼️ Download 300-DPI Waterfall Chart (.png)",
        data=img_buffer,
        file_name=f"SHAP_Waterfall_{'REJECT' if is_rejected else 'APPROVE'}.png",
        mime="image/png"
    )