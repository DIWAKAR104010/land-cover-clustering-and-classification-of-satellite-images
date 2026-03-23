
import io
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
import joblib


st.set_page_config(page_title="Land Cover Classifier", layout="wide")

def _local_css():
    st.markdown(
        """
        <style>
        .stApp { background: linear-gradient(180deg,#e8f4f8 0%, #d4eaf3 100%); color: #1a1a1a; }
        .stApp, .stApp * { color: #1a1a1a !important; }
        .main .block-container { background: rgba(255,255,255,0.85); }
        .header {background: linear-gradient(90deg,#0066cc,#0088ff); padding: 16px; border-radius:10px; color: #ffffff !important;}
        .big-font { font-size:30px !important; color: #ffffff; font-weight:700}
        .muted {color:#0066cc}
        .stSidebar .sidebar-content { background: linear-gradient(180deg,#cce5ff,#b3d9ff); border-radius:8px; color: #1a1a1a !important; }
        .stButton>button { background-color: #0066cc !important; color: white !important; font-weight: bold; }
        .stButton>button:hover { background-color: #0052a3 !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


_local_css()

st.markdown("<div class='header'><div class='big-font'>Land Cover Classification System</div></div>", unsafe_allow_html=True)

DATA_PATH = "land_cover_data.csv"


@st.cache_data
def load_data(path=DATA_PATH):
    return pd.read_csv(path)


def train_model(X, y, n_estimators=100, random_state=42):
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(X, y)
    return model


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    return acc, report, cm


data = None
st.sidebar.header("Data & Training Options")
uploaded = st.sidebar.file_uploader("Upload CSV (optional)", type=["csv"])
if uploaded is not None:
    data = pd.read_csv(uploaded)
    st.sidebar.success("Custom dataset loaded")
else:
    data = load_data()

st.sidebar.markdown("---")
test_size = st.sidebar.slider("Test size (fraction)", 0.05, 0.5, 0.2, 0.05)
n_estimators = st.sidebar.slider("RandomForest n_estimators", 10, 500, 100, 10)
random_state = st.sidebar.number_input("Random seed", value=42, step=1)
retrain = st.sidebar.button("Retrain model")


if "land_cover" not in data.columns:
    st.error("Dataset must contain a 'land_cover' column with integer class labels.")
else:
    X = data.drop("land_cover", axis=1)
    y = data["land_cover"]

    # Main layout
    col1, col2 = st.columns([2, 3])

    with col1:
        st.subheader("Dataset Preview")
        st.dataframe(data.head(10))
        st.markdown("**Dataset summary**")
        st.write(data.describe())

        st.markdown("**Class distribution**")
        dist = y.value_counts().reset_index()
        dist.columns = ["class", "count"]
        fig = px.bar(dist, x="class", y="count", color="class", labels={"class":"Class", "count":"Count"})
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
        st.markdown("**Download sample data**")
        csv = data.to_csv(index=False).encode("utf-8")
        st.download_button("Download CSV", data=csv, file_name="land_cover_sample.csv", mime="text/csv")

    with col2:
        st.subheader("Training & Evaluation")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=int(random_state))

        # train or retrain
        if retrain or "model" not in st.session_state:
            with st.spinner("Training RandomForest..."):
                model = train_model(X_train, y_train, n_estimators=int(n_estimators), random_state=int(random_state))
                st.session_state.model = model
                st.success("Model trained")
        else:
            model = st.session_state.model

        acc, report, cm = evaluate_model(model, X_test, y_test)
        st.metric("Test set accuracy", f"{acc:.3f}")

        st.markdown("**Classification report**")
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(report_df)

        st.markdown("**Confusion matrix**")
        fig2, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig2)

        st.markdown("**Feature importance**")
        try:
            fi = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
            fig3 = px.bar(fi.reset_index(), x="index", y=0, labels={"index":"feature", 0:"importance"})
            st.plotly_chart(fig3, use_container_width=True)
        except Exception:
            st.info("Feature importance not available for this model/data")

        # allow downloading trained model
        buf = io.BytesIO()
        joblib.dump(model, buf)
        buf.seek(0)
        st.download_button("Download trained model (joblib)", data=buf, file_name="land_cover_model.joblib")

    st.markdown("---")
    st.subheader("Interactive Prediction")
    st.markdown("_Adjust sliders to set feature / band values — prediction updates live._")

    # label mapping (sidebar)
    label_map_text = st.sidebar.text_input("Label mapping (optional)", value="0:Water,1:Urban,2:Vegetation,3:Barren Land")
    def parse_label_map(text):
        mapping = {}
        try:
            parts = [p.strip() for p in text.split(",") if p.strip()]
            for p in parts:
                k, v = p.split(":", 1)
                mapping[int(k.strip())] = v.strip()
        except Exception:
            return {}
        return mapping

    label_map = parse_label_map(label_map_text)

    # sliders for each feature
    feat_cols = list(X.columns)
    cols = st.columns(len(feat_cols))
    sample = {}
    for i, f in enumerate(feat_cols):
        col = cols[i]
        mn = float(X[f].min())
        mx = float(X[f].max())
        md = float(X[f].median())
        val = col.slider(f, min_value=mn, max_value=mx, value=md)
        sample[f] = val

    # immediate prediction using DataFrame (preserve feature names to avoid sklearn warnings)
    sample_df = pd.DataFrame([sample], columns=feat_cols)
    try:
        pred = model.predict(sample_df)[0]
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        pred = None

    probs = None
    try:
        probs = model.predict_proba(sample_df)[0]
    except Exception:
        probs = None

    if pred is not None:
        label = label_map.get(int(pred), f"Class {pred}")
        st.success(f"Predicted: {label} (class {int(pred)})")
        if probs is not None:
            prob_df = pd.DataFrame({"class": [int(c) for c in model.classes_], "probability": probs})
            fig4 = px.bar(prob_df, x="class", y="probability", labels={"class":"Class", "probability":"Probability"})
            st.plotly_chart(fig4, use_container_width=True)

    st.markdown("---")
    st.subheader("Batch prediction from CSV (optional)")
    st.markdown("Upload a CSV with the same feature columns to run predictions on multiple samples. The CSV must contain the same numeric feature columns as the dataset (features: %s)." % ", ".join(feat_cols))
    batch_file = st.file_uploader("Upload CSV of samples", type=["csv"], key="batch")
    if batch_file is not None:
        try:
            batch_df = pd.read_csv(batch_file)
            # Ensure columns exist
            missing = [c for c in feat_cols if c not in batch_df.columns]
            if missing:
                st.error(f"Uploaded CSV is missing columns: {missing}")
            else:
                batch_X = batch_df[feat_cols]
                preds = model.predict(batch_X)
                probs_arr = None
                try:
                    probs_arr = model.predict_proba(batch_X)
                except Exception:
                    probs_arr = None

                batch_df["predicted_class"] = preds
                if probs_arr is not None:
                    # attach top probability
                    batch_df["pred_top_prob"] = probs_arr.max(axis=1)

                st.success(f"Predicted {len(preds)} rows")
                st.dataframe(batch_df.head(20))

                # show distribution
                dist = pd.Series(preds).value_counts().reset_index()
                dist.columns = ["class", "count"]
                figb = px.bar(dist, x="class", y="count", labels={"class":"Class", "count":"Count"})
                st.plotly_chart(figb, use_container_width=True)

                csv_out = batch_df.to_csv(index=False).encode("utf-8")
                st.download_button("Download predictions (CSV)", data=csv_out, file_name="predictions.csv", mime="text/csv")
        except Exception as e:
            st.error(f"Failed to process uploaded file: {e}")

    st.markdown("---")
    st.caption("Tips: Use the sidebar to upload your dataset, change model parameters, and retrain. The app shows quick evaluation metrics and a downloadable model.")
