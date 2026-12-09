# Streamlit app: loan default risk for an online lender's credit committee
# Loads the model saved in our notebook (model.pkl) and predicts for one applicant.
# Authors: Katie Sonde and Nathan Nadolski

import streamlit as st
import pandas as pd
import pickle

# --- Page setup (must be the first Streamlit command) ---
st.set_page_config(page_title="Loan Default Risk Predictor", layout="centered")

# --- Load the model (a Pipeline: polynomial terms + scaling + logistic regression) ---
with open('model.pkl', 'rb') as file:
    loaded_model = pickle.load(file)

# --- Streamlit UI ---
st.title("Loan Default Risk Predictor")
st.markdown("Enter a loan applicant's details to estimate their probability of default "
            "and get an approve/decline recommendation.")

# User inputs. Ranges match the data the model was trained on.
income = st.number_input("Annual income ($)", min_value=5000, max_value=500000, value=80000, step=1000)
dti = st.slider("Debt-to-income ratio (%)", 0.0, 100.0, 20.0, 0.5)
loan = st.number_input("Loan amount requested ($)", min_value=1000, max_value=40000, value=15000, step=500)
fico = st.slider("FICO score", 640, 850, 700)
ownhome = st.checkbox("Owns a home or has a mortgage?", value=True)

# Decision threshold. 0.15 was the most profitable cutoff on our training data.
threshold = st.slider("Decision threshold (decline if default risk is above this)", 0.05, 0.50, 0.15, 0.05)

# --- Prediction ---
if st.button("Predict Default Risk"):
    # Column names and order must match the training data in the notebook
    new_applicant = pd.DataFrame({
        'revenue': [income],
        'dti_n': [dti],
        'loan_amnt': [loan],
        'fico_n': [fico],
        'own_home': [int(ownhome)]
    })

    # Predicted probability of default (class 1 = default)
    prob_default = loaded_model.predict_proba(new_applicant)[0, 1]

    st.write(f"Predicted probability of default: **{prob_default:.2f}**")

    # Recommendation at the chosen threshold
    if prob_default > threshold:
        st.error(f"Decline: predicted default risk is above the {threshold:.0%} cutoff")
    else:
        st.success(f"Approve: predicted default risk is below the {threshold:.0%} cutoff")

    # Show the two probabilities as a simple bar chart
    chart_data = pd.DataFrame(
        {'Probability': [prob_default, 1 - prob_default]},
        index=['Default', 'Repay']
    )
    st.write("Prediction breakdown:")
    st.bar_chart(chart_data)

st.markdown("---")
st.markdown("**Developed by Katie Sonde and Nathan Nadolski, ANOP 330** | Powered by Streamlit")
