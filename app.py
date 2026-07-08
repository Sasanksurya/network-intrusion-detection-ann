import streamlit as st
import pandas as pd
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns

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

tab1, tab2, tab3 = st.tabs([
    "📁 Batch Prediction (CSV Upload)",
    "✏️ Single Record",
    "🧪 Train on Your Own Dataset"
])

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

# ---------------- TAB 3: Train on any dataset ----------------
with tab3:
    st.subheader("Upload your own labeled cybersecurity dataset")
    st.write(
        "This works with **any** labeled tabular dataset (not just UNSW-NB15) — "
        "e.g. malware feature datasets, phishing URL datasets, other intrusion datasets. "
        "Upload a CSV that includes a target/label column, pick that column below, "
        "and this will train a **fresh** ANN specifically on your data."
    )
    st.info(
        "⚠️ A model trained on one dataset's columns can't be reused on a totally "
        "different dataset's columns — that's not possible for any ML model. "
        "This tab solves that by training a brand-new model on whatever data you provide."
    )

    custom_file = st.file_uploader("Upload your labeled CSV", type="csv", key="custom_train")

    if custom_file is not None:
        custom_df = pd.read_csv(custom_file)
        st.write(f"Loaded {custom_df.shape[0]} rows, {custom_df.shape[1]} columns.")
        st.dataframe(custom_df.head())

        target_col = st.selectbox("Which column is the label/target you want to predict?", custom_df.columns)

        n_unique = custom_df[target_col].nunique()
        n_rows = len(custom_df)
        if n_unique > 50 or n_unique > n_rows * 0.5:
            st.warning(
                f"'{target_col}' has {n_unique} unique values across {n_rows} rows — this looks like an "
                "ID, timestamp, or free-text column rather than a category label. Pick a column with a "
                "small number of repeated values instead (e.g. an attack type, traffic type, or yes/no label)."
            )

        col_a, col_b = st.columns(2)
        with col_a:
            epochs = st.slider("Training epochs", min_value=5, max_value=100, value=30)
        with col_b:
            test_size = st.slider("Test set size (%)", min_value=10, max_value=40, value=20) / 100

        if st.button("Train Model on This Dataset", type="primary"):
            with st.spinner("Training a fresh ANN on your dataset — this may take a minute..."):
                work_df = custom_df.dropna(subset=[target_col]).copy()

                X = work_df.drop(columns=[target_col])
                y_raw = work_df[target_col]

                # Drop obvious ID-like columns (all-unique columns rarely help and can leak identity)
                id_like = [c for c in X.columns if X[c].nunique() == len(X)]
                if id_like:
                    X = X.drop(columns=id_like)

                custom_le = LabelEncoder()
                y = custom_le.fit_transform(y_raw)

                # Guard: drop classes with fewer than 2 members (can't be split/stratified)
                class_counts = pd.Series(y).value_counts()
                rare_classes = class_counts[class_counts < 2].index.tolist()
                if rare_classes:
                    keep_mask = ~pd.Series(y).isin(rare_classes).values
                    removed = (~keep_mask).sum()
                    X = X[keep_mask].reset_index(drop=True)
                    y_raw = y_raw[keep_mask].reset_index(drop=True)
                    st.warning(
                        f"Removed {removed} row(s) belonging to classes with only 1 example each "
                        "(too few to train/test on). Consider a target column with more balanced categories."
                    )
                    custom_le = LabelEncoder()
                    y = custom_le.fit_transform(y_raw)

                n_classes_custom = len(custom_le.classes_)

                # FIX: cast pandas Index -> plain Python list.
                # Newer scikit-learn's ColumnTransformer inspects `.dtype` on the
                # column-selector object to decide whether the selection is empty
                # (_is_empty_column_selection). When that selector is a pandas
                # Index (what `.columns` returns) instead of a list, and it's
                # empty (e.g. no categorical columns, or no numeric columns in
                # the uploaded dataset), that dtype inspection crashes with
                # "arg1 = dtype(arg1).type" TypeError. Plain lists don't hit
                # that code path, so this avoids the crash entirely.
                num_cols_c = list(X.select_dtypes(exclude="object").columns)
                cat_cols_c = list(X.select_dtypes(include="object").columns)

                X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
                    X, y, test_size=test_size, random_state=21, stratify=y
                )

                custom_preprocessor = ColumnTransformer([
                    ("Scaling", MinMaxScaler(), num_cols_c),
                    ("Encoding", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols_c)
                ], remainder="drop")

                X_train_t_c = custom_preprocessor.fit_transform(X_train_c)
                X_test_t_c = custom_preprocessor.transform(X_test_c)

                class_weights_c = compute_class_weight("balanced", classes=np.unique(y_train_c), y=y_train_c)
                class_weight_dict_c = dict(enumerate(class_weights_c))

                custom_model = Sequential([
                    Input(shape=(X_train_t_c.shape[1],)),
                    Dense(64, activation="relu"),
                    BatchNormalization(),
                    Dropout(0.3),
                    Dense(32, activation="relu"),
                    BatchNormalization(),
                    Dropout(0.3),
                    Dense(n_classes_custom, activation="softmax")
                ])
                custom_model.compile(
                    optimizer="adam",
                    loss="sparse_categorical_crossentropy",
                    metrics=["accuracy"]
                )
                es = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

                history = custom_model.fit(
                    X_train_t_c, y_train_c,
                    validation_data=(X_test_t_c, y_test_c),
                    epochs=epochs, batch_size=64,
                    class_weight=class_weight_dict_c,
                    callbacks=[es], verbose=0
                )

                y_pred_c = np.argmax(custom_model.predict(X_test_t_c, verbose=0), axis=1)
                acc_c = accuracy_score(y_test_c, y_pred_c)

                # Save into session state so predictions can be made without retraining
                st.session_state["custom_model"] = custom_model
                st.session_state["custom_preprocessor"] = custom_preprocessor
                st.session_state["custom_le"] = custom_le
                st.session_state["custom_feature_cols"] = list(X.columns)

            st.success(f"Training complete. Test accuracy: {acc_c:.3f}")

            st.write("**Classification report:**")
            report = classification_report(
                y_test_c, y_pred_c, target_names=[str(c) for c in custom_le.classes_], output_dict=True
            )
            st.dataframe(pd.DataFrame(report).transpose().round(3))

            st.write("**Confusion matrix:**")
            cm = confusion_matrix(y_test_c, y_pred_c)
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(
                cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=custom_le.classes_, yticklabels=custom_le.classes_, ax=ax
            )
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            plt.xticks(rotation=45, ha="right")
            st.pyplot(fig)

    # Predict using the freshly trained custom model, within the same session
    if "custom_model" in st.session_state:
        st.divider()
        st.write("**Predict new records using the model you just trained:**")
        predict_file = st.file_uploader(
            "Upload new (unlabeled) data with the same feature columns", type="csv", key="custom_predict"
        )
        if predict_file is not None:
            new_df = pd.read_csv(predict_file)
            feature_cols = st.session_state["custom_feature_cols"]
            missing = [c for c in feature_cols if c not in new_df.columns]
            if missing:
                st.error(f"Uploaded file is missing columns the model needs: {missing}")
            else:
                new_df_aligned = new_df[feature_cols]
                X_new_t = st.session_state["custom_preprocessor"].transform(new_df_aligned)
                probs_new = st.session_state["custom_model"].predict(X_new_t, verbose=0)
                pred_idx_new = np.argmax(probs_new, axis=1)
                pred_labels_new = st.session_state["custom_le"].inverse_transform(pred_idx_new)
                confidence_new = probs_new[np.arange(len(probs_new)), pred_idx_new]

                results_new = new_df.copy()
                results_new["Predicted_Label"] = pred_labels_new
                results_new["Confidence"] = confidence_new.round(3)
                st.dataframe(results_new)

st.divider()
st.caption(
    "⚠️ The main tabs (Batch/Single Record) use a model pre-trained on UNSW-NB15 and "
    "only work with that dataset's columns. The 'Train on Your Own Dataset' tab trains "
    "a brand-new model on whatever labeled cybersecurity data you provide, so it works "
    "with different datasets (malware features, phishing data, other intrusion datasets, etc.)."
)