from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# --------------------------------
# 1. Load saved model
# --------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_DIR / "models" / "best_model.joblib"

model = joblib.load(MODEL_PATH)

# --------------------------------
# 2. Page configuration
# --------------------------------

st.set_page_config(
    page_title="Credit Card Default Prediction",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Card Default Prediction")
st.write(
    "Enter customer financial details to predict "
    "whether the customer may default on payment."
)

st.info("Enter the customer details below and click Predict.")

# --------------------------------
# 3. Customer input form
# --------------------------------

with st.form("customer_form"):

    st.subheader("Customer Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        customer_id = st.number_input(
            "ID", value=1, step=1
        )

        limit_bal = st.number_input(
            "LIMIT_BAL", value=20000, step=1000
        )

        sex = st.number_input(
            "SEX", value=2, step=1
        )

        education = st.number_input(
            "EDUCATION", value=2, step=1
        )

        marriage = st.number_input(
            "MARRIAGE", value=1, step=1
        )

        age = st.number_input(
            "AGE", value=25, min_value=18, max_value=100
        )

    with col2:
        pay_0 = st.number_input("PAY_0", value=2, step=1)
        pay_2 = st.number_input("PAY_2", value=2, step=1)
        pay_3 = st.number_input("PAY_3", value=0, step=1)
        pay_4 = st.number_input("PAY_4", value=0, step=1)
        pay_5 = st.number_input("PAY_5", value=0, step=1)
        pay_6 = st.number_input("PAY_6", value=0, step=1)

    with col3:
        bill_amt1 = st.number_input("BILL_AMT1", value=3913)
        bill_amt2 = st.number_input("BILL_AMT2", value=3102)
        bill_amt3 = st.number_input("BILL_AMT3", value=689)
        bill_amt4 = st.number_input("BILL_AMT4", value=0)
        bill_amt5 = st.number_input("BILL_AMT5", value=0)
        bill_amt6 = st.number_input("BILL_AMT6", value=0)

    st.subheader("Previous Payment Amounts")

    col4, col5, col6 = st.columns(3)

    with col4:
        pay_amt1 = st.number_input("PAY_AMT1", value=0)
        pay_amt2 = st.number_input("PAY_AMT2", value=689)

    with col5:
        pay_amt3 = st.number_input("PAY_AMT3", value=0)
        pay_amt4 = st.number_input("PAY_AMT4", value=0)

    with col6:
        pay_amt5 = st.number_input("PAY_AMT5", value=0)
        pay_amt6 = st.number_input("PAY_AMT6", value=0)

    predict_button = st.form_submit_button(
        "Predict Default"
    )

# --------------------------------
# 4. Prediction
# --------------------------------

if predict_button:

    new_customer = pd.DataFrame([{
        "ID": customer_id,
        "LIMIT_BAL": limit_bal,
        "SEX": sex,
        "EDUCATION": education,
        "MARRIAGE": marriage,
        "AGE": age,
        "PAY_0": pay_0,
        "PAY_2": pay_2,
        "PAY_3": pay_3,
        "PAY_4": pay_4,
        "PAY_5": pay_5,
        "PAY_6": pay_6,
        "BILL_AMT1": bill_amt1,
        "BILL_AMT2": bill_amt2,
        "BILL_AMT3": bill_amt3,
        "BILL_AMT4": bill_amt4,
        "BILL_AMT5": bill_amt5,
        "BILL_AMT6": bill_amt6,
        "PAY_AMT1": pay_amt1,
        "PAY_AMT2": pay_amt2,
        "PAY_AMT3": pay_amt3,
        "PAY_AMT4": pay_amt4,
        "PAY_AMT5": pay_amt5,
        "PAY_AMT6": pay_amt6
    }])

    try:
        prediction = model.predict(new_customer)[0]
        probabilities = model.predict_proba(new_customer)[0]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("Prediction: Customer may default.")
        else:
            st.success("Prediction: Customer may not default.")

        # Find probability belonging to class 1
        classes = list(model.classes_)
        default_index = classes.index(1)

        default_probability = probabilities[default_index]

        st.metric(
            "Estimated Default Probability",
            f"{default_probability * 100:.2f}%"
        )

        st.progress(float(default_probability))

        st.caption(
            "This is a model estimate, not a guarantee "
            "of future customer behaviour."
        )

    except Exception as error:
        st.error(f"Prediction error: {error}")