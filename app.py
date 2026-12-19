import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Salary Increment Prediction", page_icon="💰", layout="centered")

CSV_NAME = "Salary_Increment_Dataset.csv"
FEATURES = ["Experience_Years", "Performance_Score"]
TARGET = "Promoted"


def sample_data() -> pd.DataFrame:
    """Fallback: small sample from the project assignment (used only if no CSV is found)."""
    return pd.DataFrame(
        {
            "Experience_Years": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "Performance_Score": [3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 7.5, 8.0, 9.0, 9.5],
            TARGET: [0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
        }
    )


@st.cache_data
def load_data(uploaded) -> tuple[pd.DataFrame, str]:
    if uploaded is not None:
        return pd.read_csv(uploaded), "uploaded file"
    if os.path.exists(CSV_NAME):
        return pd.read_csv(CSV_NAME), CSV_NAME
    return sample_data(), "built-in sample data (10 rows)"


@st.cache_resource
def train(df: pd.DataFrame):
    X, y = df[FEATURES], df[TARGET]
    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )
    model = LogisticRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return model, y_test, y_pred


st.title("💰 Salary Increment Prediction")
st.caption("Logistic Regression · educational demo, not for real HR decisions.")

with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader(f"Upload {CSV_NAME} (optional)", type="csv")

df, source = load_data(uploaded)
missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
if missing:
    st.error(f"Dataset is missing required columns: {missing}")
    st.stop()
df = df.dropna(subset=FEATURES + [TARGET])
if df[TARGET].nunique() < 2:
    st.error("The target column needs both classes (0 and 1) to train a model.")
    st.stop()

model, y_test, y_pred = train(df)

tab_pred, tab_eval, tab_data = st.tabs(["🔮 Predict", "📊 Model evaluation", "🗂 Dataset"])

with tab_pred:
    st.subheader("Will this employee get an increment?")
    c1, c2 = st.columns(2)
    exp_min, exp_max = float(df[FEATURES[0]].min()), float(df[FEATURES[0]].max())
    perf_min, perf_max = float(df[FEATURES[1]].min()), float(df[FEATURES[1]].max())
    experience = c1.slider("Experience (years)", 0.0, max(exp_max, 15.0), float(df[FEATURES[0]].median()), 0.1)
    performance = c2.slider("Performance score", 0.0, max(perf_max, 10.0), float(df[FEATURES[1]].median()), 0.1)

    if st.button("Predict", type="primary"):
        new = pd.DataFrame({FEATURES[0]: [experience], FEATURES[1]: [performance]})
        pred = int(model.predict(new)[0])
        proba = float(model.predict_proba(new)[0][1])
        if pred == 1:
            st.success(f"✅ Increment (probability {proba:.1%})")
        else:
            st.warning(f"❌ No Increment (probability of increment {proba:.1%})")
        st.progress(proba)

with tab_eval:
    acc = accuracy_score(y_test, y_pred)
    st.metric("Accuracy (20% test split)", f"{acc * 100:.2f}%")
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay(cm, display_labels=["No Increment", "Increment"]).plot(ax=ax, cmap="Blues")
    st.pyplot(fig)
    st.write("**Actual vs predicted (test set)**")
    st.dataframe(pd.DataFrame({"Actual": y_test.values, "Predicted": y_pred}), width='stretch')

with tab_data:
    st.caption(f"Source: {source}")
    st.write(f"Rows: **{df.shape[0]}**, columns: **{df.shape[1]}**")
    st.dataframe(df.head(), width='stretch')
    st.write("**Missing values per column**")
    st.dataframe(df.isnull().sum().rename("missing"), width='stretch')
