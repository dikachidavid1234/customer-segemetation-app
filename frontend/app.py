import os

import requests
import streamlit as st
from dotenv import load_dotenv


load_dotenv()

# page configuration
st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="🛍️",
    layout="centered"
)


# API address: from the .env file locally, or from Secrets on Streamlit Cloud
def get_api_url():
    url = os.getenv("API_URL")
    if not url:
        try:
            url = st.secrets["API_URL"]
        except Exception:
            url = None
    return url


API_URL = get_api_url()

if not API_URL:
    st.error("API_URL is missing. Add it to the .env file (local) or to the app's Secrets (Streamlit Cloud).")
    st.stop()

PREDICT_URL = f'{API_URL.rstrip("/")}/predict'


# application heading
st.title("🛍️ Customer Segmentation")

st.write(
    "Enter a customer's purchasing behaviour below to find out "
    "which customer segment they belong to."
)


# Customer information form
with st.form("customer_form"):

    st.subheader("Customer Information")

    recency = st.number_input(
        "Recency: days since the last order",
        min_value=0,
        max_value=1000,
        value=30
    )

    frequency = st.number_input(
        "Frequency: number of orders placed",
        min_value=1,
        max_value=1000,
        value=5
    )

    monetary = st.number_input(
        "Monetary: total amount spent (£)",
        min_value=1.0,
        max_value=1000000.0,
        value=1500.0,
        step=50.0
    )

    submitted = st.form_submit_button("Find Segment")


# Send information to the API
if submitted:

    customer_data = {
        "Recency": recency,
        "Frequency": frequency,
        "Monetary": monetary
    }

    try:

        with st.spinner("Getting prediction..."):

            response = requests.post(
                PREDICT_URL,
                json=customer_data,
                timeout=60
            )

            response.raise_for_status()

            result = response.json()

        st.subheader("Prediction Result")

        message = f"This customer belongs to the **{result['segment']}** segment."

        if result["segment"] == "Champions":
            st.success(message)
        elif result["segment"] == "Lapsed Customers":
            st.warning(message)
        else:
            st.info(message)

        st.write(f"**What this means:** {result['description']}")
        st.write(f"**Suggested action:** {result['action']}")

    except requests.exceptions.RequestException as error:

        st.error(f"Could not connect to the prediction API: {error}")
