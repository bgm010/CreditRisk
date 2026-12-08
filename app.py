"""Loan application screener: Streamlit app for the ANOP 330 consumer credit risk project.

Loads the logistic regression pipeline (scaler + model) saved by the project notebook and
repeats the notebook's Phase 3 feature engineering on the applicant's inputs.
"""
import pickle

import numpy as np
import pandas as pd
import streamlit as st

# Constants copied from the notebook (Phase 3 and Phase 5)
EMP_MEDIAN = 6.0        # training-set median of emp_years, used when tenure is not reported
DEFAULT_THRESHOLD = 0.19  # cutoff chosen from the validation ROC curve (max Youden's J = TPR - FPR)
AVERAGE_DEFAULT = 0.198   # default rate of all applicants in the data

EMP_OPTIONS = ["Not reported", "< 1 year"] + [f"{i} year{'s' if i > 1 else ''}" for i in range(1, 10)] + ["10+ years"]
PURPOSE_OPTIONS = {
    "Debt consolidation": "debt_consolidation",
    "Credit card refinancing": "credit_card",
    "Home improvement": "home_improvement",
    "Small business": "small_business",
    "Other (car, medical, moving, vacation, etc.)": "other",
}
HOME_OPTIONS = {"Mortgage": "MORTGAGE", "Rent": "RENT", "Own outright": "OWN"}


@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)


def prepare(fico, dti, income, loan_amount, emp_choice, home, purpose):
    """Build one row exactly as the notebook did, in the model's column order."""
    emp_not_reported = int(emp_choice == "Not reported")
    if emp_not_reported:
        emp_years = EMP_MEDIAN
    elif emp_choice == "< 1 year":
        emp_years = 0
    elif emp_choice == "10+ years":
        emp_years = 10
    else:
        emp_years = int(emp_choice.split()[0])

    row = {
        "dti": dti,
        "loan_amount": loan_amount,
        "fico": fico,
        "log_income": np.log(income),
        "loan_to_income": loan_amount / income,
        "emp_not_reported": emp_not_reported,
        "emp_years": emp_years,
        # one-hot columns (drop_first: MORTGAGE and credit_card are the reference levels)
        "home_ownership_OWN": int(home == "OWN"),
        "home_ownership_RENT": int(home == "RENT"),
        "purpose_group_debt_consolidation": int(purpose == "debt_consolidation"),
        "purpose_group_home_improvement": int(purpose == "home_improvement"),
        "purpose_group_other": int(purpose == "other"),
        "purpose_group_small_business": int(purpose == "small_business"),
    }
    return pd.DataFrame([row])


st.set_page_config(page_title="Loan Application Screener", page_icon="💳")
model = load_model()

st.title("Loan Application Screener")
st.write(
    "Enter what the applicant reported on the application. The model estimates the chance the loan "
    "defaults and recommends approve or decline using a cutoff chosen from the model's ROC curve."
)

with st.sidebar:
    st.header("Credit policy")
    threshold = st.slider(
        "Decline if default probability is at least", 0.10, 0.50, DEFAULT_THRESHOLD, 0.01,
        help="0.19 is the point on the validation ROC curve that best balances defaults caught (66%) "
             "against good borrowers approved (57%).",
    )
    st.caption(
        "Lower = stricter (fewer defaults, more good borrowers turned away). "
        "Higher = looser (more volume, more defaults)."
    )

col1, col2 = st.columns(2)
with col1:
    fico = st.slider("FICO score", 640, 850, 700, 5)
    income = st.number_input("Annual income ($)", min_value=10_000, max_value=500_000, value=65_000, step=1_000)
    loan_amount = st.number_input("Loan amount requested ($)", min_value=1_000, max_value=40_000, value=12_000, step=500)
    dti = st.slider("Debt-to-income ratio (%), before this loan", 0.0, 60.0, 18.0, 0.5)
with col2:
    emp_choice = st.selectbox("Years at current job", EMP_OPTIONS, index=len(EMP_OPTIONS) - 1)
    home = HOME_OPTIONS[st.selectbox("Home ownership", list(HOME_OPTIONS))]
    purpose = PURPOSE_OPTIONS[st.selectbox("Loan purpose", list(PURPOSE_OPTIONS))]

if st.button("Score application", type="primary"):
    X = prepare(fico, dti, income, loan_amount, emp_choice, home, purpose)
    p = float(model.predict_proba(X)[:, 1][0])

    st.subheader("Result")
    c1, c2, c3 = st.columns(3)
    c1.metric("Probability of default", f"{p:.1%}")
    c2.metric("Average for all applicants", f"{AVERAGE_DEFAULT:.1%}")
    c3.metric("Policy line (decline at or above)", f"{threshold:.0%}")

    if p < threshold - 0.03:
        st.success(f"**APPROVE.** Estimated default risk {p:.1%} is below the {threshold:.0%} policy line.")
    elif p < threshold:
        st.warning(
            f"**APPROVE, borderline.** Risk {p:.1%} is just under the {threshold:.0%} line. "
            "Verify income and employment before funding."
        )
    elif p < threshold + 0.03:
        st.warning(
            f"**DECLINE, borderline.** Risk {p:.1%} is just over the {threshold:.0%} line. "
            "Consider a counter-offer: a smaller loan amount lowers the risk estimate."
        )
    else:
        st.error(f"**DECLINE.** Estimated default risk {p:.1%} is above the {threshold:.0%} policy line.")

    st.caption(
        "The estimate comes from 100,000 LendingClub loans issued 2007-2018 (test ROC AUC 0.66). It ranks applicants "
        "by risk; it is not a guarantee for any one borrower. Use it alongside, not instead of, underwriting review."
    )
