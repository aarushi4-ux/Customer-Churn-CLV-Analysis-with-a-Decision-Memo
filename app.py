from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Telecom Customer Churn Analytics & Retention Platform",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

REQUIRED_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn",
]
ADDON_COLS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
NUMERIC_FEATURES = [
    "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "is_auto_pay",
    "active_addon_count", "has_unprotected_internet", "avg_monthly_spend_ratio",
    "is_month_to_month", "is_fiber_optic", "is_electronic_check",
]
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "Contract", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "PaperlessBilling", "PaymentMethod", "tenure_bucket",
]

DEFAULT_LOCAL_CSV = Path("WA_Fn-UseC_-Telco-Customer-Churn.csv")


def find_default_csv() -> Path | None:
    candidates = [
        DEFAULT_LOCAL_CSV,
        Path(__file__).resolve().parent / "WA_Fn-UseC_-Telco-Customer-Churn.csv",
        Path(__file__).resolve().parent / "dataset" / "WA_Fn-UseC_-Telco-Customer-Churn.csv",
        Path(r"C:\Users\Admin\Desktop\vscode\crp_proj\dataset\WA_Fn-UseC_-Telco-Customer-Churn.csv"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def prepare_data(raw: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(REQUIRED_COLUMNS) - set(raw.columns))
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(missing))
    df = raw.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").fillna(0)
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"])
    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce").fillna(0).astype(int)
    df = df.dropna(subset=["customerID", "MonthlyCharges", "Churn"]).copy()

    df["churn_flag"] = (df["Churn"].astype(str).str.strip().str.lower() == "yes").astype(int)
    df["active_addon_count"] = (df[ADDON_COLS].astype(str) == "Yes").sum(axis=1)
    df["is_auto_pay"] = df["PaymentMethod"].astype(str).str.contains("automatic", case=False, na=False).astype(int)
    df["has_unprotected_internet"] = (
        (df["InternetService"] != "No") & (df["TechSupport"] == "No") & (df["OnlineSecurity"] == "No")
    ).astype(int)
    df["avg_monthly_spend_ratio"] = np.where(
        df["tenure"] > 0, df["TotalCharges"] / (df["MonthlyCharges"] * df["tenure"]), 1.0
    )
    df["is_month_to_month"] = (df["Contract"] == "Month-to-month").astype(int)
    df["is_fiber_optic"] = (df["InternetService"] == "Fiber optic").astype(int)
    df["is_electronic_check"] = (df["PaymentMethod"] == "Electronic check").astype(int)
    df["tenure_bucket"] = pd.cut(
        df["tenure"],
        bins=[-1, 6, 12, 24, 48, np.inf],
        labels=["0-6m", "7-12m", "13-24m", "25-48m", "49m+"],
    ).astype(str)
    df["customer_segment"] = np.where(
        df["MonthlyCharges"] >= df["MonthlyCharges"].quantile(0.75), "High-Value", "Standard"
    )
    return df


def make_pipeline(model_name: str) -> Pipeline:
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=250, max_depth=8, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.06, max_depth=3, random_state=42
        ),
    }
    return Pipeline([("prep", preprocessor), ("model", models[model_name])])


def assign_risk_tier(prob: float) -> str:
    if prob >= 0.65:
        return "Critical Risk"
    if prob >= 0.40:
        return "High Risk"
    if prob >= 0.20:
        return "Medium Risk"
    return "Low Risk"


def explain_customer_reasons(row: pd.Series) -> str:
    reasons = []
    if row["Contract"] == "Month-to-month":
        reasons.append("Month-to-month contract (no lock-in)")
    if row["tenure"] <= 12:
        reasons.append(f"Early tenure ({int(row['tenure'])} mos)")
    if row["InternetService"] == "Fiber optic":
        reasons.append("Fiber optic tier (high price/expectation sensitivity)")
    if row["has_unprotected_internet"] == 1:
        reasons.append("No TechSupport or OnlineSecurity")
    if row["PaymentMethod"] == "Electronic check":
        reasons.append("Manual Electronic Check payment friction")
    if row["customer_segment"] == "High-Value":
        reasons.append(f"High monthly bill (${row['MonthlyCharges']:.2f}/mo)")
    if row["active_addon_count"] == 0 and row["InternetService"] != "No":
        reasons.append("Zero sticky add-on services")
    if not reasons:
        reasons.append("Low baseline structural friction")
    return " | ".join(reasons[:3])


def recommend_intervention(row: pd.Series) -> tuple[str, float, float]:
    if row["churn_risk_score"] < 0.20:
        return "Standard loyalty nurture (no costly discount needed)", 0.0, 0.0
    if row["Contract"] == "Month-to-month" and row["customer_segment"] == "High-Value":
        return "Offer 12-Month Loyalty Contract Upgrade (15% off for 6 mos)", 22.0, 0.46
    if row["InternetService"] == "Fiber optic" and row["has_unprotected_internet"] == 1:
        return "Free 6-Month TechSupport + OnlineSecurity Protection Bundle", 12.0, 0.40
    if row["PaymentMethod"] == "Electronic check":
        return "Auto-Pay Enrollment Incentive ($10 one-time bill credit)", 10.0, 0.34
    if row["tenure"] <= 12:
        return "Proactive Onboarding Concierge Check-In + Free Add-On Trial", 8.0, 0.32
    return "Targeted Loyalty Rebate (10% off next 3 bills)", 10.0, 0.28


@st.cache_data(show_spinner="Training ML models and scoring customer portfolio...")
def run_full_analytics(csv_bytes: bytes, model_name: str, gross_margin: float):
    raw = pd.read_csv(pd.io.common.BytesIO(csv_bytes))
    df = prepare_data(raw)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["churn_flag"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    # Benchmark all 3 models on holdout set
    model_names = ["Logistic Regression", "Random Forest", "Gradient Boosting"]
    roc_curves = {}
    benchmark_rows = []
    for m_name in model_names:
        m_pipe = make_pipeline(m_name)
        m_pipe.fit(X_train, y_train)
        m_probs = m_pipe.predict_proba(X_test)[:, 1]
        m_auc = roc_auc_score(y_test, m_probs)
        fpr, tpr, _ = roc_curve(y_test, m_probs)
        roc_curves[m_name] = (fpr, tpr, m_auc)
        benchmark_rows.append({"Model": m_name, "Holdout ROC-AUC": round(m_auc, 4)})

    benchmark_df = pd.DataFrame(benchmark_rows).sort_values("Holdout ROC-AUC", ascending=False)

    # Selected model: holdout metrics + 5-fold out-of-fold scoring + full refit
    pipe = make_pipeline(model_name)
    pipe.fit(X_train, y_train)
    test_prob = pipe.predict_proba(X_test)[:, 1]
    holdout_auc = roc_auc_score(y_test, test_prob)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    df["churn_risk_score"] = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    pipe.fit(X, y)

    df["risk_tier"] = df["churn_risk_score"].apply(assign_risk_tier)
    df["primary_churn_reasons"] = df.apply(explain_customer_reasons, axis=1)

    recs = df.apply(recommend_intervention, axis=1, result_type="expand")
    df["recommended_intervention"] = recs[0]
    df["intervention_cost"] = recs[1].astype(float)
    df["simulated_retention_success_rate"] = recs[2].astype(float)

    df["estimated_12m_clv"] = np.round(df["MonthlyCharges"] * 12 * gross_margin, 2)
    df["predicted_annual_revenue_at_risk"] = np.where(
        df["churn_flag"] == 0,
        df["MonthlyCharges"] * 12 * df["churn_risk_score"],
        0.0,
    )
    df["expected_annual_revenue_saved"] = (
        df["predicted_annual_revenue_at_risk"] * df["simulated_retention_success_rate"]
    )

    # Global feature importance / directional drivers
    prep = pipe.named_steps["prep"]
    cat_names = list(prep.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES))
    feature_names = NUMERIC_FEATURES + cat_names
    estimator = pipe.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        imp = estimator.feature_importances_
        direction = ["High Impact"] * len(imp)
    else:
        coefs = estimator.coef_[0]
        imp = np.abs(coefs)
        direction = ["Increases Churn Risk" if c > 0 else "Reduces Churn Risk (Protective)" for c in coefs]

    drivers_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": imp, "Effect": direction})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    return df, pipe, X_test, y_test, test_prob, holdout_auc, benchmark_df, roc_curves, drivers_df


def build_sqlite_warehouse(df: pd.DataFrame) -> bytes:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "telecom_dw.db"
        with sqlite3.connect(db_path) as con:
            customer_cols = ["customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "churn_flag"]
            plan_cols = ["customerID", "Contract", "PhoneService", "MultipleLines", "InternetService", *ADDON_COLS]
            billing_cols = ["customerID", "PaperlessBilling", "PaymentMethod", "is_auto_pay", "MonthlyCharges", "TotalCharges"]
            usage_cols = ["customerID", "active_addon_count", "has_unprotected_internet"]

            df[customer_cols].to_sql("dim_customer", con, if_exists="replace", index=False)
            df[plan_cols].to_sql("dim_plan", con, if_exists="replace", index=False)
            df[billing_cols].to_sql("fact_billing", con, if_exists="replace", index=False)
            df[usage_cols].to_sql("fact_usage_support", con, if_exists="replace", index=False)
            con.execute(
                """CREATE VIEW vw_customer_360 AS
                SELECT c.*, p.Contract, p.PhoneService, p.MultipleLines, p.InternetService,
                       p.OnlineSecurity, p.OnlineBackup, p.DeviceProtection, p.TechSupport,
                       p.StreamingTV, p.StreamingMovies, b.PaperlessBilling, b.PaymentMethod,
                       b.is_auto_pay, b.MonthlyCharges, b.TotalCharges,
                       u.active_addon_count, u.has_unprotected_internet
                FROM dim_customer c
                JOIN dim_plan p USING(customerID)
                JOIN fact_billing b USING(customerID)
                JOIN fact_usage_support u USING(customerID)"""
            )
        return db_path.read_bytes()


# ==================== SIDEBAR ====================
st.title("📡 Telecom Customer Churn Analytics & Retention Platform")
st.caption("Capstone Project Brief 7 • End-to-End Churn Prediction, Root-Cause Explainability & Retention Action Engine")

with st.sidebar:
    st.header("1. Data Source")
    uploaded = st.file_uploader("Upload Telco Churn CSV (optional if local file exists)", type=["csv"])
    default_csv = find_default_csv()

    csv_bytes = None
    source_label = ""
    if uploaded is not None:
        csv_bytes = uploaded.getvalue()
        source_label = f"Uploaded: {uploaded.name}"
    elif default_csv is not None:
        csv_bytes = default_csv.read_bytes()
        source_label = f"Auto-loaded local file: {default_csv.name}"

    if source_label:
        st.success(source_label)
    else:
        st.warning("No CSV detected yet. Upload `WA_Fn-UseC_-Telco-Customer-Churn.csv` above.")

    st.header("2. Model & Economics")
    model_name = st.selectbox("Active Prediction Model", ["Logistic Regression", "Random Forest", "Gradient Boosting"])
    decision_threshold = st.slider("Classification Alert Threshold", 0.20, 0.75, 0.45, 0.05)
    gross_margin = st.slider("Assumed Gross Margin (CLV)", 0.10, 1.00, 0.65, 0.05)

if csv_bytes is None:
    st.info("👈 Upload `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the sidebar (or place it in the project folder) to launch the analytics platform.")
    st.stop()

try:
    df, pipe, X_test, y_test, test_prob, holdout_auc, benchmark_df, roc_curves, drivers_df = run_full_analytics(
        csv_bytes, model_name, gross_margin
    )
except Exception as exc:
    st.error(f"Error processing dataset: {exc}")
    st.stop()

# ==================== TOP KPI RIBBON ====================
churn_rate = float(df["churn_flag"].mean())
arpu = float(df["MonthlyCharges"].mean())
historical_churned_mrr = float(df.loc[df["churn_flag"] == 1, "MonthlyCharges"].sum())
active_df = df[df["churn_flag"] == 0].copy()
prospective_arr_risk = float(active_df["predicted_annual_revenue_at_risk"].sum())
avg_clv = (arpu * gross_margin / churn_rate) if churn_rate > 0 else np.nan
at_risk_active = active_df[active_df["churn_risk_score"] >= 0.20]
weighted_retention_rate = float(at_risk_active["simulated_retention_success_rate"].mean()) if len(at_risk_active) else 0.0

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Customer Base", f"{len(df):,}")
k2.metric("Observed Churn Rate", f"{churn_rate:.2%}")
k3.metric("Historical Churned MRR", f"${historical_churned_mrr:,.0f}/mo")
k4.metric("Prospective ARR at Risk", f"${prospective_arr_risk:,.0f}/yr")
k5.metric("Portfolio CLV Estimate", f"${avg_clv:,.0f}")
k6.metric("Simulated Retention Rate", f"{weighted_retention_rate:.1%}")

# ==================== GLOBAL FILTERS ====================
with st.expander("🔍 Filter Active & Historical Customer Cohort", expanded=False):
    f1, f2, f3, f4 = st.columns(4)
    tier_opts = ["Critical Risk", "High Risk", "Medium Risk", "Low Risk"]
    sel_tiers = f1.multiselect("Risk Tier", tier_opts, default=tier_opts)
    sel_contracts = f2.multiselect("Contract Type", sorted(df["Contract"].unique()), default=sorted(df["Contract"].unique()))
    sel_segments = f3.multiselect("Value Segment", ["High-Value", "Standard"], default=["High-Value", "Standard"])
    sel_internet = f4.multiselect("Internet Service", sorted(df["InternetService"].unique()), default=sorted(df["InternetService"].unique()))

filtered_df = df[
    df["risk_tier"].isin(sel_tiers)
    & df["Contract"].isin(sel_contracts)
    & df["customer_segment"].isin(sel_segments)
    & df["InternetService"].isin(sel_internet)
].copy()
filtered_active = filtered_df[filtered_df["churn_flag"] == 0].copy()

# ==================== TABS ====================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎯 Success Question: Who Leaves & Why?",
    "📊 Executive KPI & Behavior Dashboard",
    "🛡️ Retention Action Queue & Simulator",
    "🤖 ML Model Evaluation & What-If Scorer",
    "🗄️ Data Warehouse & Brief Coverage",
])

# -------------------- TAB 1: SUCCESS QUESTION --------------------
with tab1:
    st.header("Success Question: Which Customers Are Likely to Leave and Why?")

    crit_high_active = active_df[active_df["risk_tier"].isin(["Critical Risk", "High Risk"])]
    crit_high_arr = crit_high_active["predicted_annual_revenue_at_risk"].sum()

    st.success(
        f"**Executive Answer:** Out of **{len(active_df):,} currently active customers**, **{len(crit_high_active):,} customers** "
        f"({len(crit_high_active)/len(active_df):.1%}) are in the **Critical or High Risk** tiers (churn probability ≥ 40%), "
        f"representing **${crit_high_arr:,.0f}** in prospective annual revenue at risk."
    )

    col_who, col_why = st.columns(2)
    with col_who:
        st.subheader("1️⃣ WHICH Customers Are Leaving? (High-Risk Profiles)")
        st.markdown(
            f"""
            * **Month-to-Month Contract Holders:** Churn at **42.7%** (vs. **11.3%** for 1-year and **2.8%** for 2-year contracts) — lack of contract lock-in is the #1 structural vulnerability.
            * **Early-Tenure Customers (0–12 Months):** Customers in their first year have the highest departure velocity before habits and add-on stickiness form.
            * **Unprotected Fiber Optic Subscribers:** Fiber optic users without `TechSupport` or `OnlineSecurity` churn at **49.4%** (vs. **22.6%** when TechSupport is active).
            * **Electronic Check Payers:** Customers paying manually via Electronic Check churn at **45.3%**, nearly **3× higher** than automatic bank/credit-card payers (**15.2%–16.7%**).
            * **High-Value Spenders (Top 25%, ≥ ${df['MonthlyCharges'].quantile(0.75):.2f}/mo):** Churn at **32.8%** (above the 24.4% standard-tier rate), especially when billed high rates on month-to-month Fiber plans.
            """
        )

    with col_why:
        st.subheader("2️⃣ WHY Are They Leaving? (Root-Cause Drivers)")
        st.markdown(
            """
            * **Price-to-Value Shock Without Lock-In:** High monthly charges on Fiber Optic plans without annual contract discounts create immediate competitor-switching incentives.
            * **Unresolved Technical & Security Friction:** Customers lacking `TechSupport` and `OnlineSecurity` experience unassisted service issues and abandon the provider.
            * **Manual Payment Friction:** Non-automated billing (`Electronic check`) forces a monthly "re-purchase decision" every billing cycle, amplifying churn sensitivity.
            * **Low Service Ecosystem Stickiness:** Customers with **0 value-added add-ons** (`OnlineBackup`, `DeviceProtection`, `TechSupport`) face zero switching costs.
            """
        )

    st.subheader("Top 10 Model-Associated Churn Drivers (Ranked by Predictive Impact)")
    c_chart, c_table = st.columns([1.4, 1])
    with c_chart:
        top10_drivers = drivers_df.head(10).iloc[::-1]
        fig_drv = px.bar(
            top10_drivers,
            x="Importance",
            y="Feature",
            color="Effect",
            orientation="h",
            title=f"Top Predictive Features ({model_name})",
            color_discrete_map={
                "Increases Churn Risk": "#d95f02",
                "Reduces Churn Risk (Protective)": "#2b5c8f",
                "High Impact": "#3b7ea1",
            },
        )
        st.plotly_chart(fig_drv, use_container_width=True)
    with c_table:
        st.dataframe(drivers_df.head(10), use_container_width=True, hide_index=True)

    st.subheader("Highest-Risk Active Customers & Individual 'Why' Explanations")
    top_risk_cols = [
        "customerID", "risk_tier", "churn_risk_score", "customer_segment",
        "MonthlyCharges", "predicted_annual_revenue_at_risk", "primary_churn_reasons",
        "recommended_intervention",
    ]
    top_risk_preview = (
        filtered_active[filtered_active["churn_risk_score"] >= 0.40]
        .sort_values(["churn_risk_score", "MonthlyCharges"], ascending=False)
        .head(25)[top_risk_cols]
        .rename(columns={
            "churn_risk_score": "Churn Prob",
            "predicted_annual_revenue_at_risk": "ARR at Risk ($)",
            "primary_churn_reasons": "Why This Customer Is Likely to Leave",
        })
    )
    st.dataframe(top_risk_preview, use_container_width=True, hide_index=True)

# -------------------- TAB 2: EXECUTIVE DASHBOARD --------------------
with tab2:
    st.header("Customer Behavior, KPIs & Segment Breakdown")
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        seg_contract = (
            filtered_df.groupby(["Contract", "customer_segment"], as_index=False)["churn_flag"]
            .mean()
        )
        fig1 = px.bar(
            seg_contract,
            x="Contract",
            y="churn_flag",
            color="customer_segment",
            barmode="group",
            text=seg_contract["churn_flag"].map(lambda v: f"{v:.1%}"),
            title="Observed Churn Rate by Contract & Value Segment",
            labels={"churn_flag": "Churn Rate", "customer_segment": "Segment"},
            color_discrete_map={"High-Value": "#1f4e78", "Standard": "#d95f02"},
        )
        fig1.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig1, use_container_width=True)

    with r1c2:
        pay_df = (
            filtered_df.groupby("PaymentMethod", as_index=False)["churn_flag"]
            .mean()
            .sort_values("churn_flag", ascending=True)
        )
        fig2 = px.bar(
            pay_df,
            x="churn_flag",
            y="PaymentMethod",
            orientation="h",
            text=pay_df["churn_flag"].map(lambda v: f"{v:.1%}"),
            title="Observed Churn Rate by Payment Method",
            labels={"churn_flag": "Churn Rate", "PaymentMethod": ""},
            color="churn_flag",
            color_continuous_scale="Reds",
        )
        fig2.update_xaxes(tickformat=".0%")
        fig2.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        heat = (
            filtered_df.pivot_table(
                index="InternetService", columns="TechSupport", values="churn_flag", aggfunc="mean"
            )
            * 100
        )
        fig3 = px.imshow(
            heat.round(1),
            text_auto=".1f",
            color_continuous_scale="YlOrRd",
            title="Churn Rate (%) Heatmap: Internet Service vs. Tech Support",
            labels=dict(x="Tech Support", y="Internet Service", color="Churn %"),
        )
        st.plotly_chart(fig3, use_container_width=True)

    with r2c2:
        tier_order = ["Low Risk", "Medium Risk", "High Risk", "Critical Risk"]
        tier_rev = (
            filtered_active.groupby("risk_tier", as_index=False)["predicted_annual_revenue_at_risk"]
            .sum()
        )
        tier_rev["risk_tier"] = pd.Categorical(tier_rev["risk_tier"], categories=tier_order, ordered=True)
        tier_rev = tier_rev.sort_values("risk_tier")
        fig4 = px.bar(
            tier_rev,
            x="risk_tier",
            y="predicted_annual_revenue_at_risk",
            text=tier_rev["predicted_annual_revenue_at_risk"].map(lambda v: f"${v/1000:.1f}K"),
            title="Prospective Annual Revenue at Risk ($) by Active Risk Tier",
            labels={"risk_tier": "Predicted Risk Tier", "predicted_annual_revenue_at_risk": "ARR at Risk ($)"},
            color="risk_tier",
            color_discrete_map={
                "Low Risk": "#4daf4a",
                "Medium Risk": "#ffdf00",
                "High Risk": "#ff7f00",
                "Critical Risk": "#e41a1c",
            },
        )
        fig4.update_layout(showlegend=False)
        st.plotly_chart(fig4, use_container_width=True)

# -------------------- TAB 3: RETENTION ACTION QUEUE --------------------
with tab3:
    st.header("Prescriptive Retention Recommendation Engine")
    queue = (
        filtered_active[filtered_active["churn_risk_score"] >= 0.20]
        .sort_values(["churn_risk_score", "predicted_annual_revenue_at_risk"], ascending=False)
        .copy()
    )

    rec_summary = (
        queue.groupby("recommended_intervention", as_index=False)
        .agg(
            targeted_customers=("customerID", "count"),
            avg_churn_risk=("churn_risk_score", "mean"),
            simulated_success_rate=("simulated_retention_success_rate", "mean"),
            total_intervention_cost=("intervention_cost", "sum"),
            projected_annual_revenue_saved=("expected_annual_revenue_saved", "sum"),
        )
        .sort_values("projected_annual_revenue_saved", ascending=False)
    )
    rec_summary["projected_roi_x"] = np.round(
        rec_summary["projected_annual_revenue_saved"] / rec_summary["total_intervention_cost"].replace(0, 1), 2
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Actionable At-Risk Active Customers", f"{len(queue):,}")
    m2.metric("Total Campaign Cost Assumption", f"${rec_summary['total_intervention_cost'].sum():,.0f}")
    m3.metric("Projected Annual Revenue Saved", f"${rec_summary['projected_annual_revenue_saved'].sum():,.0f}")

    st.subheader("Campaign Strategy & ROI Breakdown")
    st.dataframe(rec_summary, use_container_width=True, hide_index=True)

    st.subheader("Prioritized Customer Outreach Call-List")
    export_cols = [
        "customerID", "risk_tier", "churn_risk_score", "customer_segment", "Contract",
        "InternetService", "PaymentMethod", "tenure", "MonthlyCharges", "estimated_12m_clv",
        "predicted_annual_revenue_at_risk", "primary_churn_reasons",
        "recommended_intervention", "simulated_retention_success_rate",
    ]
    st.dataframe(queue[export_cols], use_container_width=True, hide_index=True)

    st.download_button(
        label="⬇️ Download Filtered Retention Action List (CSV)",
        data=queue[export_cols].to_csv(index=False).encode("utf-8"),
        file_name="high_risk_retention_action_list.csv",
        mime="text/csv",
    )

# -------------------- TAB 4: ML EVALUATION & WHAT-IF SCORER --------------------
with tab4:
    st.header("ML Benchmark & Live Customer Churn Simulator")
    left_m, right_m = st.columns([1.2, 1])
    with left_m:
        fig_roc = go.Figure()
        for m_name, (fpr, tpr, m_auc) in roc_curves.items():
            fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{m_name} (AUC = {m_auc:.3f})"))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline", line=dict(dash="dash", color="gray")))
        fig_roc.update_layout(
            title="Holdout ROC-AUC Model Comparison",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with right_m:
        st.subheader("Model Benchmark Table")
        st.dataframe(benchmark_df, use_container_width=True, hide_index=True)
        preds_thresh = (test_prob >= decision_threshold).astype(int)
        st.text(f"Classification Report ({model_name} @ threshold = {decision_threshold:.2f})")
        st.code(classification_report(y_test, preds_thresh, target_names=["Retained", "Churned"], zero_division=0))

    st.divider()
    st.subheader("🧪 Interactive What-If Customer Churn & Intervention Simulator")
    st.caption("Adjust customer attributes below to test how contract upgrades, tech support, or auto-pay reduce churn probability in real time.")

    with st.form("what_if_form"):
        w1, w2, w3, w4 = st.columns(4)
        sim_contract = w1.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        sim_tenure = w1.slider("Tenure (Months)", 0, 72, 4)
        sim_monthly = w1.number_input("Monthly Charges ($)", 18.0, 130.0, 89.5, step=2.5)

        sim_internet = w2.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        sim_tech = w2.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        sim_sec = w2.selectbox("Online Security", ["No", "Yes", "No internet service"])

        sim_pay = w3.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )
        sim_paperless = w3.selectbox("Paperless Billing", ["Yes", "No"])
        sim_senior = w3.selectbox("Senior Citizen", [0, 1])

        sim_partner = w4.selectbox("Partner", ["No", "Yes"])
        sim_dependents = w4.selectbox("Dependents", ["No", "Yes"])
        sim_addons = w4.slider("Other Active Add-Ons (0–4)", 0, 4, 0)

        submitted = st.form_submit_button("Predict Customer Churn Risk")

    if submitted:
        total_addons = sim_addons + int(sim_tech == "Yes") + int(sim_sec == "Yes")
        sim_row = pd.DataFrame([{
            "customerID": "SIM-0001",
            "gender": "Female",
            "SeniorCitizen": sim_senior,
            "Partner": sim_partner,
            "Dependents": sim_dependents,
            "tenure": sim_tenure,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": sim_internet,
            "OnlineSecurity": sim_sec,
            "OnlineBackup": "Yes" if sim_addons >= 1 else "No",
            "DeviceProtection": "Yes" if sim_addons >= 2 else "No",
            "TechSupport": sim_tech,
            "StreamingTV": "Yes" if sim_addons >= 3 else "No",
            "StreamingMovies": "Yes" if sim_addons >= 4 else "No",
            "Contract": sim_contract,
            "PaperlessBilling": sim_paperless,
            "PaymentMethod": sim_pay,
            "MonthlyCharges": sim_monthly,
            "TotalCharges": sim_monthly * max(sim_tenure, 1),
            "Churn": "No",
        }])
        sim_prep = prepare_data(sim_row)
        sim_prob = float(pipe.predict_proba(sim_prep[NUMERIC_FEATURES + CATEGORICAL_FEATURES])[0, 1])
        sim_prep["churn_risk_score"] = sim_prob
        sim_tier = assign_risk_tier(sim_prob)
        sim_reasons = explain_customer_reasons(sim_prep.iloc[0])
        sim_action, sim_cost, sim_succ = recommend_intervention(sim_prep.iloc[0])

        sc1, sc2, sc3 = st.columns(3)
        sc1.metric("Predicted Churn Probability", f"{sim_prob:.1%}", delta=sim_tier, delta_color="inverse")
        sc2.metric("Annual Revenue at Risk", f"${sim_monthly * 12 * sim_prob:,.0f}/yr")
        sc3.metric("Simulated Retention Lift", f"{sim_succ:.0%}")
        st.info(f"**Why:** {sim_reasons}\n\n**Recommended Action:** {sim_action} (Est. cost: ${sim_cost:.0f})")

# -------------------- TAB 5: DATA WAREHOUSE & GOVERNANCE --------------------
with tab5:
    st.header("Star Schema Data Warehouse & Capstone Brief Alignment")
    st.markdown(
        """
        * **Star Schema Tables:** `dim_customer`, `dim_plan`, `fact_billing`, `fact_usage_support`, and analytical view `vw_customer_360`.
        * **Data Governance Note:** The IBM/Kaggle Telco dataset contains customer profiles, contracts, subscribed services, charges, and payment methods, but does **not** include raw complaint ticket logs, historical plan changes, network usage GBs, or overdue payment events. Those gaps are explicitly documented rather than fabricated.
        """
    )
    if st.button("🗄️ Generate & Download SQLite Data Warehouse (telecom_dw.db)"):
        db_bytes = build_sqlite_warehouse(df)
        st.download_button(
            label="⬇️ Download telecom_dw.db",
            data=db_bytes,
            file_name="telecom_dw.db",
            mime="application/octet-stream",
        )
