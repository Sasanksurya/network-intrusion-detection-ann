# 🛡️ Network Intrusion Detection System using ANN

A multiclass neural network that classifies network traffic as either **Normal** or one of **9 attack types**, trained on the UNSW-NB15 benchmark dataset. Built to address realistic challenges — class imbalance, hyperparameter tuning, and model explainability — and deployed as a live interactive web app.

 **Live project url:** [https://network-intrusion-detection-ann-kvb6mgnr4peyxqrdzwhbdx.streamlit.app/]

---

## 📌 Overview

Network Intrusion Detection Systems (NIDS) automatically flag suspicious network activity so security teams don't have to manually monitor every connection. This project builds a simplified version of that idea using an Artificial Neural Network (ANN) to classify network traffic records into:

- **Normal**
- **DoS** (Denial of Service)
- **Exploits**
- **Fuzzers**
- **Analysis**
- **Backdoors**
- **Generic**
- **Reconnaissance**
- **Shellcode**
- **Worms**

Rather than just a binary "attack / no attack" prediction, this project performs **multiclass classification** — identifying the specific attack type, which is more useful for real-world incident response.

---

## 🗂️ Dataset

- **Source:** [UNSW-NB15](https://www.kaggle.com/datasets/mrwellsdavid/unsw-nb15) — a widely-used academic benchmark dataset for intrusion detection research.
- **Size:** ~175,000 training records, ~82,000 testing records.
- **Features:** 49 attributes per connection (duration, protocol, service, connection state, byte/packet counts, etc.), generated using Argus and Bro-IDS network analysis tools.

---

## 🧠 Approach

1. **Data cleaning** — removed irrelevant columns, checked for duplicates/nulls.
2. **Feature engineering** — added byte-ratio and packet-ratio features to capture traffic asymmetry.
3. **Preprocessing** — scaled numeric features (MinMaxScaler), one-hot encoded categorical features (protocol, service, state).
4. **Class imbalance handling** — used SMOTE to oversample rare attack types (e.g., Worms, Shellcode) so the model doesn't ignore them.
5. **Hyperparameter tuning** — used Optuna to automatically search for the best network architecture, learning rate, and optimizer.
6. **Model** — a fully connected ANN (Keras/TensorFlow) with batch normalization, dropout, and L1/L2 regularization.
7. **Explainability** — integrated SHAP to show which features drive each individual prediction.
8. **Deployment** — built a Streamlit app supporting both batch CSV predictions and single-record predictions with live confidence scores.

---

## 📊 Results

| Metric | Score |
|---|---|
| Overall Test Accuracy | 0.9432  |
| Macro F1-Score | 0.7856 |

> Note: overall accuracy alone can be misleading on imbalanced data — see the classification report and confusion matrix in the notebook for per-attack-type performance breakdown.

---

## 🛠️ Tech Stack

`Python` · `TensorFlow / Keras` · `Scikit-learn` · `Imbalanced-learn (SMOTE)` · `Optuna` · `SHAP` · `Streamlit` · `Pandas` · `NumPy`

---

## 📁 Project Structure

```
├── UNSW_NB15_ANN_Project.ipynb   # Full training pipeline: data → model → evaluation
├── app.py                        # Streamlit deployment app
├── requirements.txt              # Python dependencies
├── model.keras                   # Saved trained model
├── preprocessor.pkl              # Saved preprocessing pipeline
├── label_encoder.pkl             # Saved label encoder for attack categories
├── sample_input_template.csv     # Example input row for testing the app
└── README.md
```

---

## ▶️ Running Locally

```bash
git clone https://github.com/Sasanksurya/network-intrusion-detection-ann.git
cd network-intrusion-detection-ann
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## ⚠️ Limitations & Honest Notes

- This is a trained model evaluated on a static benchmark dataset — **not** a live system monitoring real-time network traffic. A production deployment would need to wrap this model in an API scoring live traffic streams.
- Rare attack classes (Worms, Shellcode) have limited training examples, making them harder to detect than common classes.
- The dataset reflects 2015-era attack patterns; a production system would require continuous retraining on newer data.
- No adversarial robustness testing has been performed yet — a natural next step for future work.

---

## 🚀 Future Improvements

- Wrap the model in a REST API for real-time scoring.
- Add adversarial robustness testing (e.g., FGSM-based evaluation).
- Retrain periodically on newer network traffic data to handle concept drift.
- Faster explainability methods for production-scale use.
