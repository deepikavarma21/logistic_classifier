import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from pathlib import Path

st.set_page_config(
    page_title="Logistic Classifier - Streamlit",
    page_icon="📈",
    layout="wide",
)

st.markdown(
    """
<style>
.main { background-color: #f8fafc; }
.stButton>button { border-radius: 10px; height: 3em; font-weight: bold; }
.card { background: white; border-radius: 14px; padding: 18px; box-shadow: 0px 2px 10px rgba(0,0,0,0.08); }
</style>
""",
    unsafe_allow_html=True,
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "logistic_model.pkl"
SCALER_PATH = ROOT / "scaler.pkl"
DATA_PATH = ROOT / "Social_Network_Ads.csv"


@st.cache_resource
def load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_resource
def try_load_dataset(path: Path):
    if path.exists():
        return pd.read_csv(path)
    return None


model = load_pickle(MODEL_PATH) if MODEL_PATH.exists() else None
scaler = load_pickle(SCALER_PATH) if SCALER_PATH.exists() else None
df_data = try_load_dataset(DATA_PATH)

st.title("📈 Logistic Classifier (Social_Network_Ads)")

if model is None or scaler is None:
    st.error(
        "Missing model artifacts. Expected `logistic_model.pkl` and `scaler.pkl` in the project folder."
    )
    st.stop()

with st.container():
    st.markdown(
        """
        <div style="background: linear-gradient(90deg, #141e30, #243b55); padding: 22px; border-radius: 15px; color: white; margin-bottom: 18px;">
            <h2 style="margin:0;">Predict Purchased</h2>
            <p style="margin:8px 0 0;">Input features: <b>Age</b> and <b>EstimatedSalary</b> (scaled using the saved scaler).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

left, right = st.columns([1, 1])

with left:
    st.subheader("🧮 Enter Features")
    age = st.number_input("Age", min_value=0, value=30, step=1)
    est_salary = st.number_input("EstimatedSalary", min_value=0, value=80000, step=100)

    x_raw = np.array([[age, est_salary]], dtype=float)

    st.write("**Raw input**")
    st.dataframe(pd.DataFrame(x_raw, columns=["Age", "EstimatedSalary"]), use_container_width=True)

    if st.button("🔮 Predict", type="primary", use_container_width=True):
        x_scaled = scaler.transform(x_raw)
        pred = model.predict(x_scaled)[0]

        proba = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(x_scaled)[0]

        st.session_state["prediction"] = {
            "age": age,
            "estimated_salary": est_salary,
            "pred": pred,
            "proba": proba,
        }

if "prediction" not in st.session_state:
    st.info("Enter Age and EstimatedSalary, then click **Predict**.")
else:
    p = st.session_state["prediction"]
    with right:
        st.subheader("✅ Prediction Result")
        st.metric(
            "Purchased",
            f"{int(p['pred'])}",
            help="Class 1 typically means Purchased, class 0 means Not Purchased (depends on training encoding).",
        )

        if p["proba"] is not None:
            st.write("**Confidence (class probabilities)**")
            proba = np.array(p["proba"], dtype=float)
            classes = None
            if hasattr(model, "classes_"):
                classes = model.classes_
            if classes is None:
                classes = np.arange(len(proba))

            prob_df = pd.DataFrame(
                {
                    "Class": [str(c) for c in classes],
                    "Probability": proba,
                }
            )
            st.dataframe(prob_df, use_container_width=True)

            fig, ax = plt.subplots(figsize=(6, 3))
            ax.barh(prob_df["Class"], prob_df["Probability"] * 100)
            ax.set_xlabel("Probability (%)")
            ax.set_ylabel("")
            st.pyplot(fig)


st.divider()

c1, c2 = st.columns(2)
with c1:
    st.subheader("📦 Model Info")
    st.write(f"Model file: `{MODEL_PATH.name}`")
    st.write(f"Scaler file: `{SCALER_PATH.name}`")
    st.write(f"Model type: `{type(model).__name__}`")

    if hasattr(model, "coef_"):
        st.write("**Logistic Regression Coefficients**")
        st.dataframe(
            pd.DataFrame(
                {
                    "Feature": ["Age", "EstimatedSalary"],
                    "Coefficient": model.coef_.ravel(),
                }
            ),
            use_container_width=True,
        )

with c2:
    st.subheader("🔎 Dataset Preview (optional)")
    if df_data is None:
        st.warning("`Social_Network_Ads.csv` not found. Skipping dataset preview.")
    else:
        st.dataframe(df_data.head(10), use_container_width=True)

        if "Purchased" in df_data.columns:
            st.write("**Class balance**")
            vc = df_data["Purchased"].value_counts().sort_index()
            fig, ax = plt.subplots(figsize=(4, 3))
            sns.barplot(x=vc.index.astype(str), y=vc.values, ax=ax)
            ax.set_xlabel("Purchased")
            ax.set_ylabel("Count")
            st.pyplot(fig)

st.divider()

st.subheader("🧠 How it works")
st.markdown(
    """
- The app loads your saved artifacts: **`logistic_model.pkl`** and **`scaler.pkl`**.
- User inputs are converted to a 2D array `[Age, EstimatedSalary]`.
- The input is scaled using the saved `StandardScaler`.
- The scaled values are passed to the logistic regression model to get the predicted class and probability.
"""
)

