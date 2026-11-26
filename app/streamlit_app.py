"""Streamlit front end for the Telco churn model.

    streamlit run app/streamlit_app.py

Set API_URL (e.g. http://localhost:8000) to use the FastAPI backend;
leave it unset to run everything in-process.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app import backend  # noqa: E402
from src import config  # noqa: E402

st.set_page_config(page_title="Telco Churn Predictor", layout="wide")

PAGES = [
    "Predict",
    "Dataset Statistics",
    "Model & Feature Importance",
    "Prediction History",
    "Monitoring",
]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def run_backend(func, *args, **kwargs):
    """Call the backend; show a friendly error (and return None) instead of a traceback."""
    try:
        return func(*args, **kwargs)
    except backend.BackendError as exc:
        st.error(str(exc))
        return None


def bar(df: pd.DataFrame, category: str, value: str, horizontal: bool = False, height: int = 260):
    """Bar chart that keeps the order of the dataframe rows."""
    order = df[category].tolist()
    if horizontal:
        chart = alt.Chart(df).mark_bar().encode(
            x=alt.X(f"{value}:Q", title=value.replace("_", " ")),
            y=alt.Y(f"{category}:N", sort=order, title=None),
            tooltip=[category, value],
        )
    else:
        chart = alt.Chart(df).mark_bar().encode(
            x=alt.X(f"{category}:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y(f"{value}:Q", title=value.replace("_", " ")),
            tooltip=[category, value],
        )
    st.altair_chart(chart.properties(height=height), width="stretch")


# --------------------------------------------------------------------------- #
# Page: Predict
# --------------------------------------------------------------------------- #
def page_predict():
    st.header("Predict customer churn")
    st.write("Fill in the customer details and press **Predict churn**.")

    with st.form("customer_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.subheader("Customer")
            gender = st.selectbox("Gender", config.CATEGORIES["gender"])
            senior = st.selectbox("Senior citizen", ["No", "Yes"])
            partner = st.selectbox("Has a partner", config.CATEGORIES["Partner"])
            dependents = st.selectbox("Has dependents", config.CATEGORIES["Dependents"])

        with c2:
            st.subheader("Account")
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=120, value=12, step=1)
            contract = st.selectbox("Contract", config.CATEGORIES["Contract"])
            paperless = st.selectbox("Paperless billing", config.CATEGORIES["PaperlessBilling"], index=1)
            payment = st.selectbox("Payment method", config.CATEGORIES["PaymentMethod"])
            monthly = st.number_input("Monthly charges", min_value=0.0, max_value=300.0, value=70.0, step=0.5)
            total = st.number_input(
                "Total charges (0 = estimate from tenure x monthly)", min_value=0.0, max_value=50000.0, value=0.0, step=10.0
            )

        with c3:
            st.subheader("Services")
            phone = st.selectbox("Phone service", config.CATEGORIES["PhoneService"], index=1)
            multiple = st.selectbox("Multiple lines", ["No", "Yes"])
            internet = st.selectbox("Internet service", config.CATEGORIES["InternetService"], index=1)
            st.caption("Add-ons below are ignored if the customer has no internet.")
            online_sec = st.selectbox("Online security", ["No", "Yes"])
            online_backup = st.selectbox("Online backup", ["No", "Yes"])
            device = st.selectbox("Device protection", ["No", "Yes"])
            tech = st.selectbox("Tech support", ["No", "Yes"])
            tv = st.selectbox("Streaming TV", ["No", "Yes"])
            movies = st.selectbox("Streaming movies", ["No", "Yes"])

        submitted = st.form_submit_button("Predict churn", type="primary")

    if submitted:
        record = {
            "gender": gender,
            "SeniorCitizen": 1 if senior == "Yes" else 0,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": int(tenure),
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": online_sec,
            "OnlineBackup": online_backup,
            "DeviceProtection": device,
            "TechSupport": tech,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": float(monthly),
            "TotalCharges": float(total) if total > 0 else None,
        }
        result = run_backend(backend.predict, record)
        if result is not None:
            st.session_state["last_result"] = result

    result = st.session_state.get("last_result")
    if result:
        st.divider()
        probability = result["probability"]
        left, right = st.columns([1, 2])
        with left:
            if result["prediction"] == 1:
                st.error(f"### {result['label']}")
            else:
                st.success(f"### {result['label']}")
        with right:
            st.metric("Churn probability", f"{probability:.1%}")
            st.progress(min(max(probability, 0.0), 1.0))
            st.caption(
                f"Labelled 'Likely to Churn' when probability >= {result['threshold']:.0%} · "
                f"model {result['model_version']} · saved to history as #{result['id']}"
            )


# --------------------------------------------------------------------------- #
# Page: Dataset statistics
# --------------------------------------------------------------------------- #
def page_stats():
    st.header("Dataset statistics")
    data = run_backend(backend.stats)
    if data is None:
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Customers", f"{data['n_customers']:,}")
    m2.metric("Churn rate", f"{data['churn_rate']:.1f}%", help=f"{data['n_churned']:,} customers churned")
    m3.metric("Avg tenure", f"{data['avg_tenure']:.1f} months")
    m4.metric("Avg monthly charges", f"{data['avg_monthly_charges']:.2f}")

    st.subheader("Churn rate (%) by segment")
    keys = list(data["churn_by"])
    for i in range(0, len(keys), 2):
        cols = st.columns(2)
        for col, key in zip(cols, keys[i : i + 2]):
            with col:
                st.caption(key)
                bar(pd.DataFrame(data["churn_by"][key]), "category", "churn_rate")

    st.subheader("Numeric summary")
    st.dataframe(pd.DataFrame(data["numeric_summary"]).T.rename_axis("feature"))


# --------------------------------------------------------------------------- #
# Page: Model & feature importance
# --------------------------------------------------------------------------- #
def page_model():
    st.header("Model & feature importance")
    info = run_backend(backend.model_info)
    importance = run_backend(backend.feature_importance)
    if info is None or importance is None:
        return

    st.caption(
        f"Random Forest · version **{info['model_version']}** · trained {info['trained_at']} · "
        f"MLflow run `{info.get('mlflow_run_id') or 'n/a'}`"
    )

    metrics = info["metrics"]
    cols = st.columns(len(metrics))
    for col, (name, value) in zip(cols, metrics.items()):
        col.metric(name.replace("_", " ").title(), f"{value:.3f}")

    st.subheader("Which features drive the prediction?")
    top_n = st.slider("Number of features to show", 3, len(importance), min(10, len(importance)))
    top = importance.sort_values("importance", ascending=False).head(top_n)
    bar(top, "feature", "importance", horizontal=True, height=max(220, 28 * top_n))

    with st.expander("Model parameters"):
        st.json(info["params"])


# --------------------------------------------------------------------------- #
# Page: Prediction history
# --------------------------------------------------------------------------- #
def page_history():
    st.header("Prediction history")
    limit = st.number_input("Show the latest N predictions", min_value=10, max_value=5000, value=200, step=10)
    df = run_backend(backend.history, int(limit))
    if df is None:
        return
    if df.empty:
        st.info("No predictions yet. Make one on the **Predict** page.")
        return

    m1, m2, m3 = st.columns(3)
    m1.metric("Predictions shown", f"{len(df):,}")
    m2.metric("Predicted to churn", f"{(df['prediction'] == 1).mean():.0%}")
    m3.metric("Average churn probability", f"{df['probability'].mean():.1%}")

    main_cols = [
        "id", "created_at", "tenure", "Contract", "InternetService", "MonthlyCharges",
        "probability", "label", "model_version",
    ]
    st.dataframe(
        df[main_cols].rename(columns={"created_at": "created_at (UTC)"}),
        column_config={
            "probability": st.column_config.ProgressColumn("probability", min_value=0.0, max_value=1.0, format="%.2f")
        },
        hide_index=True,
    )
    with st.expander("All saved columns"):
        st.dataframe(df, hide_index=True)
    st.download_button("Download history as CSV", df.to_csv(index=False), "prediction_history.csv", "text/csv")


# --------------------------------------------------------------------------- #
# Page: Monitoring
# --------------------------------------------------------------------------- #
def page_monitoring():
    st.header("Monitoring")
    st.caption("Compares the customers that were scored in the app with the data the model was trained on.")

    df = run_backend(backend.history, 5000)
    if df is None:
        return
    if df.empty:
        st.info("No predictions yet. Use the Predict page, or run  `python -m src.simulate --n 100`.")
        return

    # --- traffic over time ---
    created = pd.to_datetime(df["created_at"], utc=True)
    span_days = (created.max() - created.min()).total_seconds() / 86400
    freq = "h" if span_days < 3 else "D"
    work = df.assign(period=created.dt.floor(freq))
    grouped = work.groupby("period").agg(predictions=("id", "count"), avg_probability=("probability", "mean")).reset_index()
    grouped["period"] = grouped["period"].dt.strftime("%Y-%m-%d %H:%M")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Predictions over time")
        bar(grouped, "period", "predictions")
    with c2:
        st.subheader("Average churn probability")
        line = alt.Chart(grouped).mark_line(point=True).encode(
            x=alt.X("period:N", sort=grouped["period"].tolist(), title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("avg_probability:Q", scale=alt.Scale(domain=[0, 1]), title="avg probability"),
        )
        st.altair_chart(line.properties(height=260), width="stretch")

    # --- data drift ---
    st.subheader("Data drift")
    drift = run_backend(backend.drift)
    if drift is None:
        return
    if drift["status"] == "insufficient_data":
        st.info(
            f"Drift needs at least {drift['min_rows']} saved predictions (you have {drift['n_current']}). "
            "Run  `python -m src.simulate --n 100`  to generate some."
        )
        return

    summary = drift["summary"]
    if summary["dataset_drift"]:
        st.error(
            f"Drift detected: {summary['n_drifted']} of {summary['n_features']} features "
            f"({summary['share_drifted']:.0%}) differ from the training data. Consider retraining."
        )
    else:
        st.success(
            f"No dataset-level drift: {summary['n_drifted']} of {summary['n_features']} features drifted "
            f"(alert at {summary['share_threshold']:.0%})."
        )

    table = pd.DataFrame(drift["features"])
    st.dataframe(
        table.style.apply(lambda row: ["background-color: #fde2e2" if row["drift_detected"] else "" for _ in row], axis=1),
        hide_index=True,
    )
    st.caption("p-value < 0.05 means the feature's distribution differs from the training data (KS test for numbers, chi-square for categories).")

    with st.expander("Evidently AI report (optional)"):
        st.write("Needs `pip install evidently`. Builds a detailed HTML drift report.")
        if st.button("Generate Evidently report"):
            html = run_backend(backend.drift_report_html)
            if html:
                st.session_state["drift_html"] = html
        if st.session_state.get("drift_html"):
            st.download_button("Download report (HTML)", st.session_state["drift_html"], "drift_report.html", "text/html")


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #
st.sidebar.title("Telco Churn Predictor")
page = st.sidebar.radio("Go to", PAGES)
st.sidebar.caption(f"Backend: {backend.mode()}")

if page == "Predict":
    page_predict()
elif page == "Dataset Statistics":
    page_stats()
elif page == "Model & Feature Importance":
    page_model()
elif page == "Prediction History":
    page_history()
else:
    page_monitoring()
