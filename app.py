import streamlit as st
import numpy as np
from src.data_prep import get_housing_data
from src.model_training import train_regression_model

st.set_page_config(page_title="House Price Predictor", page_icon="🏡", layout="wide")

st.markdown(
    """
    <style>
    .main {
        background: linear-gradient(180deg, #f7fbff 0%, #eef4ff 55%, #ffffff 100%);
    }
    .stAppViewContainer {
        padding-top: 1.5rem;
        padding-left: 2rem;
        padding-right: 2rem;
    }
    .stButton > button {
        background-color: #0f766e;
        color: white;
        border-radius: 1rem;
        padding: 0.9rem 1.5rem;
        font-size: 1rem;
        font-weight: 600;
        box-shadow: 0 18px 40px rgba(15, 118, 110, 0.15);
    }
    .stButton > button:hover {
        background-color: #115e59;
        transform: translateY(-1px);
    }
    .stMetric > div {
        border-radius: 1.25rem;
        background: rgba(255,255,255,0.95);
        box-shadow: 0 16px 40px rgba(15, 23, 42, 0.08);
    }
    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
        color: #0f172a;
    }
    .stMarkdown p, .stText, .stCaption {
        color: #334155;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource
def run_entire_pipeline():
    X_train, X_test, y_train, y_test = get_housing_data()
    return train_regression_model(X_train, X_test, y_train, y_test)

model = None
error_message = None
try:
    model = run_entire_pipeline()
except Exception as exc:
    error_message = str(exc)

header_col, status_col = st.columns([3, 1])
with header_col:
    st.title("🏡 House Price Forecast")
    st.markdown(
        "Get an instant price estimate for a property using square footage, bedroom count, and age. "
        "The app trains a regression model automatically and displays a polished prediction panel."
    )
with status_col:
    st.markdown(
        "<div style='background: rgba(255,255,255,0.95); padding: 1rem; border-radius: 1rem; "
        "box-shadow: 0 16px 40px rgba(15, 23, 42, 0.08); text-align: center;'>"
        f"<p style='margin:0; font-weight:700; color:#0f172a;'>Pipeline status</p>"
        f"<p style='margin:0.5rem 0 0; color:#0f766e;'>{'Loaded' if model else 'Failed'}</p>"
        "</div>",
        unsafe_allow_html=True,
    )

if model is None:
    st.error("Model pipeline failed to load. " + (error_message or "Unknown error."))
    st.stop()

st.markdown("---")
input_col, info_col = st.columns([2, 1], gap="large")
with input_col:
    st.subheader("Property details")
    sq_ft = st.slider("Square footage", min_value=100, max_value=10000, value=2000, step=50)
    beds = st.slider("Bedrooms", min_value=1, max_value=10, value=3, step=1)
    age = st.slider("Property age", min_value=0, max_value=100, value=15, step=1)
    st.write("")
    run_predict = st.button("Run price prediction", use_container_width=True)

with info_col:
    st.subheader("Current inputs")
    st.markdown(
        "<div style='background: rgba(255,255,255,0.95); padding: 1.3rem; border-radius: 1.25rem; "
        "box-shadow: 0 16px 40px rgba(15, 23, 42, 0.08);'>"
        f"<p style='margin:0 0 0.75rem; font-size: 1rem; color:#0f172a; font-weight:700;'>Property snapshot</p>"
        f"<p style='margin:0.35rem 0;'><strong>Square feet:</strong> {sq_ft}</p>"
        f"<p style='margin:0.35rem 0;'><strong>Bedrooms:</strong> {beds}</p>"
        f"<p style='margin:0.35rem 0;'><strong>Age:</strong> {age} years</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    if run_predict:
        input_data = np.array([[sq_ft, beds, age]])
        prediction = model.predict(input_data)[0]
        st.metric(label="Estimated market value", value=f"${prediction:,.0f}")
    else:
        st.info("Click the button to generate a price estimate.")

st.markdown("---")
with st.expander("How this model works", expanded=False):
    st.write(
        "This app trains a linear regression model on the available housing dataset and predicts price based "
        "on the selected features. If the live dataset isn't available, the app switches to a demo dataset for UI preview."
    )
    st.write("Add `HouseTS.csv` into the `data/` folder to use the complete dataset automatically.")
