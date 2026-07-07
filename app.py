import streamlit as st
import pandas as pd
import numpy as np
import pickle
from tensorflow.keras.models import load_model

st.set_page_config(page_title="Network Intrusion Detection", layout="wide")

# ---------------------------------------------------------------
# Load model + preprocessing artifacts (cached so it loads once)
# ---------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = load_model("model.keras")
    with open("preprocessor.pkl", "rb") as f:
        preprocessor = pickle.load(f)
    with open("label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)
    return model, preprocessor, label_encoder

try:
    model, preprocessor, label_encoder = load_artifacts()
    artifacts_loaded = True
except Exception as e:
    artifacts_loaded = False
    load_error = str(e)

# ---------------------------------------------------------------
# Feature engineering (must exactly match training notebook)
# ---------------------------------------------------------------
def engineer_features(df):
    df = df.copy()
    if "sbytes" in df.columns and "dbytes" in df.columns:
        df["byte_ratio"] = df["sbytes"] / (df["dbytes"] + 1)
    if "spkts" in df.columns and "dpkts" in df.columns:
        df["pkt_ratio"] = df["spkts"] / (df["dpkts"] + 1)
    return df

def predict(df):
    df_fe = engineer_features(df)
    X_t = preprocessor.transform(df_fe)
    probs = model.predict(X_t, verbose=0)
    pred_idx = np.argmax(probs, axis=1)
    pred_labels = label_encoder.inverse_transform(pred_idx)
    confidence = probs[np.arange(len(probs)), pred_idx]
    return pred_labels, confidence, probs

# ---------------------------------------------------------------
# UI
# ---------------------------------------------------------------
st.title("🛡️ Network Intrusion Detection System")
st.caption("ANN-based multiclass attack classification — trained on UNSW-NB15")

if not artifacts_loaded:
    st.error(
        "Could not load model artifacts. Make sure `model.keras`, `preprocessor.pkl`, "
        "and `label_encoder.pkl` are in the same folder as this app.\n\n"
        f"Error: {load_error}"
    )
    st.stop()

tab1, tab2 = st.tabs(["📁 Batch Prediction (CSV Upload)", "✏️ Single Record"])

# ---------------- TAB 1: Batch prediction ----------------
with tab1:
    st.subheader("Upload a CSV of network traffic records")
    st.write(
        "Upload a CSV with the same feature columns used in training "
        "(no `attack_cat` or `label` column needed)."
    )
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        input_df = pd.read_csv(uploaded_file)
        st.write("Preview of uploaded data:")
        st.dataframe(input_df.head())

        if st.button("Run Predictions", type="primary"):
            with st.spinner("Scoring traffic records..."):
                pred_labels, confidence, probs = predict(input_df)

            results = input_df.copy()
            results["Predicted_Attack_Type"] = pred_labels
            results["Confidence"] = confidence.round(3)

            st.success(f"Scored {len(results)} records.")
            st.dataframe(results)

            col1, col2 = st.columns(2)
            with col1:
                st.write("**Prediction breakdown:**")
                st.bar_chart(results["Predicted_Attack_Type"].value_counts())
            with col2:
                st.write("**Confidence distribution:**")
                st.bar_chart(results["Confidence"])

            csv_out = results.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download results as CSV",
                data=csv_out,
                file_name="predictions.csv",
                mime="text/csv"
            )

# ---------------- TAB 2: Single record ----------------
with tab2:
    st.subheader("Edit a single traffic record and predict")
    st.write(
        "Upload a one-row template CSV (e.g. export one row from your test set), "
        "edit values below, then predict."
    )
    template_file = st.file_uploader("Upload a template CSV (one row)", type="csv", key="template")

    if template_file is not None:
        template_df = pd.read_csv(template_file)
        st.write("Edit values below:")
        edited_df = st.data_editor(template_df, num_rows="fixed")

        if st.button("Predict this record", type="primary"):
            pred_labels, confidence, probs = predict(edited_df)
            st.metric("Predicted Attack Type", pred_labels[0])
            st.metric("Confidence", f"{confidence[0]*100:.1f}%")

            st.write("**Full probability breakdown:**")
            prob_df = pd.DataFrame({
                "Attack Type": label_encoder.classes_,
                "Probability": probs[0]
            }).sort_values("Probability", ascending=False)
            st.bar_chart(prob_df.set_index("Attack Type"))

st.divider()
st.caption(
    "⚠️ This is a trained model evaluated on a static benchmark dataset (UNSW-NB15), "
    "not a live system monitoring real-time network traffic. It demonstrates the ML "
    "detection logic a real-time NIDS would use as its core engine."
)
