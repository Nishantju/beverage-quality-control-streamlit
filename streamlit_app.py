from __future__ import annotations
from pathlib import Path
import os
import pandas as pd
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError
from dotenv import load_dotenv

from src.config import FORM_OPTIONS, INPUT_FIELDS, FIELD_LABELS
from core.database import get_engine, init_db, save_prediction, fetch_history
from core.prediction_engine import predict

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
st.set_page_config(page_title="Beverage Quality Control", page_icon="🥤", layout="wide", initial_sidebar_state="collapsed")

# Keep the original Flask stylesheet as the design source of truth.
def inject_original_style():
    css_path = ROOT / "static" / "style.css"
    css = css_path.read_text(encoding="utf-8") if css_path.exists() else ""
    st.markdown("""<style>
    #MainMenu, footer, header {visibility:hidden;}
    .stApp {background: linear-gradient(135deg, #fff7ed 0%, #dcfce7 45%, #dbeafe 100%); color:#1f2937;}
    .block-container {max-width: 1120px; padding-top: 1.4rem; padding-bottom: 3rem;}
    [data-testid="stForm"] {background:rgba(255,255,255,.90); border:1px solid rgba(148,163,184,.25); border-radius:24px; padding:26px 28px; box-shadow:0 20px 45px rgba(15,23,42,.12);}
    h1 {color:#166534 !important; letter-spacing:.035em; font-weight:750;}
    h2,h3 {color:#14532d !important;}
    label, [data-testid="stWidgetLabel"] p {color:#374151 !important; font-weight:700 !important;}
    input, [data-baseweb="select"] > div {border-radius:12px !important;}
    .stButton > button, [data-testid="stFormSubmitButton"] button {background:linear-gradient(135deg,#16a34a,#15803d); color:white; border:0; border-radius:12px; font-weight:700; padding:.65rem 1.4rem; width:100%;}
    .stButton > button:hover, [data-testid="stFormSubmitButton"] button:hover {background:#14532d; color:white; border:0;}
    [data-testid="stMetric"] {background:rgba(255,255,255,.9); border:1px solid rgba(148,163,184,.25); border-radius:16px; padding:18px; box-shadow:0 10px 24px rgba(15,23,42,.07);}
    .brand-logo {display:block; width:112px; height:58px; object-fit:contain; background:rgba(255,255,255,.9); border:1px solid rgba(255,255,255,.8); border-radius:14px; padding:5px; margin:0 auto 8px; box-shadow:0 10px 24px rgba(15,23,42,.14);}
    .top-links {display:flex; justify-content:space-between; align-items:center; color:#14532d; font-weight:700; margin:4px 0 12px;}
    .model-card {height:100%; background:rgba(255,255,255,.92); border:1px solid rgba(148,163,184,.25); border-radius:16px; padding:18px; box-shadow:0 12px 28px rgba(15,23,42,.08); text-align:center;}
    .model-card .model-name {color:#14532d; font-size:.9rem; font-weight:700; display:block; margin-bottom:12px;}
    .model-card strong {font-size:1.15rem; color:#166534; display:block; margin-bottom:8px;}
    .model-card .confidence {color:#64748b; font-size:.9rem;}
    .section-shell {background:rgba(255,255,255,.9); border:1px solid rgba(148,163,184,.25); border-radius:20px; padding:22px; box-shadow:0 14px 32px rgba(15,23,42,.08); margin:12px 0;}
    </style>""", unsafe_allow_html=True)

inject_original_style()

# Header / navigation
logo = ROOT / "static" / "logo1.png"
left, center, right = st.columns([1, 1, 1])
with center:
    if logo.exists(): st.image(str(logo), width=112)
with left:
    st.markdown("<div style='padding-top:12px;color:#166534;font-weight:700'>Beverage Quality Control</div>", unsafe_allow_html=True)
with right:
    st.markdown("<div style='text-align:right;padding-top:12px'><a style='color:#14532d;font-weight:700' href='https://github.com/Nishantju' target='_blank'>GitHub</a> &nbsp; <a style='color:#14532d;font-weight:700' href='https://www.linkedin.com/in/nishant40dev' target='_blank'>LinkedIn</a></div>", unsafe_allow_html=True)
page = st.radio("Main navigation", ["🏠 Home", "📜 History", "📊 Analytics"], horizontal=True, label_visibility="collapsed")
st.markdown("<hr style='border:0;border-top:1px solid rgba(20,83,45,.2);margin-top:0'>", unsafe_allow_html=True)

@st.cache_resource
def database_engine():
    engine = get_engine()
    init_db(engine)
    return engine

try:
    engine = database_engine()
    db_mode = "PostgreSQL" if os.getenv("DATABASE_URL") else "Local SQLite"
except Exception as exc:
    engine = None
    db_mode = "Unavailable"
    st.error(f"Database connection failed: {exc}")

if page == "🏠 Home":
    st.title("Beverage Quality Prediction")
    st.caption("Evaluate beverage quality using three trained machine-learning classifiers.")
    beverages = {"Apple": "apple", "Banana": "banana", "Milk": "milk", "Orange": "orange"}
    beverage_name = st.selectbox("Select Beverage", list(beverages), index=None, placeholder="Select Beverage")
    if beverage_name:
        beverage = beverages[beverage_name]
        st.markdown("<div class='section-shell'>", unsafe_allow_html=True)
        st.subheader(f"{beverage_name} Quality Parameters")
        options = FORM_OPTIONS.get(beverage, {})
        values = {}
        with st.form(f"prediction_form_{beverage}"):
            fields = INPUT_FIELDS[beverage]
            cols = st.columns(2)
            for index, field in enumerate(fields):
                label = FIELD_LABELS.get(field, field)
                target = cols[index % 2]
                with target:
                    if beverage == "banana" and field in ("variety", "region", "ripeness_category"):
                        choices = options[field]
                        selected = st.selectbox(label, choices, key=f"{beverage}_{field}")
                        # Flask template submitted loop.index0; preserve that exact numeric encoding.
                        values[field] = float(choices.index(selected))
                    elif beverage == "milk" and field in ("Taste", "Odor", "Fat", "Turbidity"):
                        choices = options[field]
                        selected = st.selectbox(label, choices, key=f"{beverage}_{field}")
                        values[field] = float(choices.index(selected))
                    elif beverage == "milk" and field == "Colour":
                        colour_options = options[field]
                        selected_label = st.selectbox(label, list(colour_options), key=f"{beverage}_{field}")
                        values[field] = float(colour_options[selected_label])
                    elif beverage == "orange" and field in options:
                        values[field] = st.selectbox(label, options[field], key=f"{beverage}_{field}")
                    else:
                        step = 1.0 if field == "HarvestTime (days)" else 0.01
                        values[field] = st.number_input(label, value=0.0, step=step, format="%.4f", key=f"{beverage}_{field}")
            submitted = st.form_submit_button("Predict Quality")
        st.markdown("</div>", unsafe_allow_html=True)
        if submitted:
            try:
                with st.spinner("Running all three quality prediction models..."):
                    results = predict(beverage, values, fields)
                st.subheader("Model Predictions")
                cards = st.columns(3)
                model_info = [
                    ("Logistic Regression", "logistic"),
                    ("Support Vector Machine", "svm"),
                    ("Gaussian Naive Bayes", "naive"),
                ]
                for col, (title, key) in zip(cards, model_info):
                    with col:
                        st.markdown(f"<div class='model-card'><span class='model-name'>{title}</span><strong>{results[key + '_quality']}</strong><span class='confidence'>{results[key + '_confidence']}% confidence</span></div>", unsafe_allow_html=True)
                if engine is not None:
                    save_prediction(engine, beverage, results)
                    st.success("Prediction saved to history.")
                else:
                    st.warning("Prediction completed, but history could not be saved because the database is unavailable.")
            except Exception as exc:
                st.error(f"Prediction could not be completed: {exc}")
    else:
        st.info("Select a beverage to display its quality parameters.")

elif page == "📜 History":
    st.title("Prediction History")
    if engine is not None:
        try:
            rows = fetch_history(engine)
            if rows:
                df = pd.DataFrame([dict(row) for row in rows])
                df["created_at"] = pd.to_datetime(df["created_at"]).dt.strftime("%d-%m-%Y %H:%M:%S")
                df = df.rename(columns={"created_at":"Date & Time", "beverage":"Beverage", "logistic_quality":"Logistic Regression", "logistic_confidence":"LR Confidence (%)", "svm_quality":"Support Vector Machine", "svm_confidence":"SVM Confidence (%)", "naive_quality":"Gaussian Naive Bayes", "naive_confidence":"NB Confidence (%)"})
                st.dataframe(df.drop(columns=["id"]), use_container_width=True, hide_index=True)
                st.download_button("Download history as CSV", df.to_csv(index=False).encode("utf-8"), "beverage_prediction_history.csv", "text/csv")
            else:
                st.info("No predictions have been recorded yet.")
        except SQLAlchemyError as exc:
            st.error(f"Could not retrieve prediction history: {exc}")

elif page == "📊 Analytics":
    st.title("Live Analytics Dashboard")
    st.caption("A snapshot of predictions and model confidence.")
    if engine is not None:
        try:
            rows = fetch_history(engine)
            df = pd.DataFrame([dict(row) for row in rows])
            total = len(df)
            if total:
                a,b,c,d = st.columns(4)
                a.metric("Total Predictions", total)
                b.metric("Average Logistic Confidence", f"{df.logistic_confidence.mean():.2f}%")
                c.metric("Average SVM Confidence", f"{df.svm_confidence.mean():.2f}%")
                d.metric("Average Naive Bayes Confidence", f"{df.naive_confidence.mean():.2f}%")
                st.subheader("Predictions by Beverage")
                counts = df["beverage"].value_counts().reindex(["Apple","Banana","Milk","Orange"], fill_value=0)
                st.bar_chart(counts, color="#16a34a")
            else:
                st.metric("Total Predictions", 0)
                st.info("Analytics will appear after the first prediction.")
        except SQLAlchemyError as exc:
            st.error(f"Could not load analytics: {exc}")

st.markdown(f"<div style='text-align:center;color:#64748b;font-size:.8rem;margin-top:35px'>Database mode: {db_mode} · Beverage Quality Control</div>", unsafe_allow_html=True)
