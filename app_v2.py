"""Loan Default Screener: Streamlit app for the ANOP 330 consumer credit risk project.

Loads the logistic regression pipeline (StandardScaler + LogisticRegression, C = 0.01) saved by
ANOP_330_Credit_Risk_Final_Project_ROC_AUC.ipynb and repeats the notebook's Part 3 feature
engineering on the applicant's inputs.

How the model was chosen (from the notebook):
- Every model was tuned with GridSearchCV on the same 59,974 training loans, 5 folds, scoring='roc_auc'.
- Logistic regression had the best cross-validated ROC AUC (0.661); test ROC AUC was 0.659.
- The decline cutoff (0.19) is the point on the validation ROC curve with the largest
  Youden's J = TPR - FPR, which weighs a missed default and a declined good borrower equally.
"""
import pickle

import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Constants copied from the notebook
# ---------------------------------------------------------------------------
EMP_MEDIAN = 6.0            # training-set median of emp_years, used when tenure is not reported
DEFAULT_THRESHOLD = 0.19    # cutoff chosen from the validation ROC curve (max Youden's J = TPR - FPR)
AVERAGE_DEFAULT = 0.198     # default rate of all applicants in the data
CV_AUC = 0.661              # cross-validated ROC AUC of the selected model
TEST_AUC = 0.659            # ROC AUC on the held-out test set (used once)

# Validation set (19,991 loans): what each cutoff does.
# cutoff: (share of defaulters caught = TPR, share of good borrowers declined = FPR, share of all applicants declined)
CUTOFF_TABLE = {
    0.10: (0.959, 0.860, 0.880), 0.11: (0.939, 0.823, 0.846), 0.12: (0.915, 0.778, 0.805),
    0.13: (0.890, 0.729, 0.761), 0.14: (0.862, 0.678, 0.714), 0.15: (0.825, 0.627, 0.666),
    0.16: (0.783, 0.577, 0.618), 0.17: (0.743, 0.526, 0.569), 0.18: (0.705, 0.480, 0.525),
    0.19: (0.669, 0.435, 0.481), 0.20: (0.623, 0.392, 0.438), 0.21: (0.583, 0.352, 0.398),
    0.22: (0.543, 0.312, 0.358), 0.23: (0.502, 0.276, 0.321), 0.24: (0.458, 0.246, 0.288),
    0.25: (0.422, 0.217, 0.258), 0.26: (0.387, 0.190, 0.229), 0.27: (0.347, 0.166, 0.202),
    0.28: (0.312, 0.146, 0.179), 0.29: (0.282, 0.126, 0.157), 0.30: (0.249, 0.109, 0.137),
    0.31: (0.222, 0.093, 0.118), 0.32: (0.196, 0.080, 0.103), 0.33: (0.173, 0.068, 0.089),
    0.34: (0.150, 0.059, 0.077), 0.35: (0.127, 0.048, 0.064), 0.36: (0.110, 0.040, 0.054),
    0.37: (0.096, 0.034, 0.046), 0.38: (0.083, 0.028, 0.039), 0.39: (0.073, 0.022, 0.032),
    0.40: (0.061, 0.019, 0.027), 0.41: (0.049, 0.015, 0.022), 0.42: (0.040, 0.012, 0.018),
    0.43: (0.034, 0.010, 0.014), 0.44: (0.029, 0.008, 0.012), 0.45: (0.024, 0.006, 0.010),
    0.46: (0.020, 0.005, 0.008), 0.47: (0.016, 0.004, 0.006), 0.48: (0.012, 0.003, 0.005),
    0.49: (0.011, 0.003, 0.004), 0.50: (0.009, 0.002, 0.004),
}

# Test set (19,992 loans): predicted-risk deciles. Upper edges of deciles 1-9, and the
# actual default rate of the loans in each decile (1 = safest, 10 = riskiest).
DECILE_EDGES = [0.0922, 0.1210, 0.1429, 0.1636, 0.1843, 0.2071, 0.2341, 0.2698, 0.3218]
DECILE_ACTUAL = [0.064, 0.106, 0.127, 0.159, 0.175, 0.199, 0.218, 0.264, 0.303, 0.368]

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


def risk_decile(p):
    """1 = safest tenth of test applicants, 10 = riskiest tenth."""
    return int(np.searchsorted(DECILE_EDGES, p, side="right")) + 1


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Loan Default Screener", page_icon="💳")
model = load_model()

st.title("Loan Default Screener")
st.write(
    "Enter what the applicant reported on the application. The model estimates the chance the loan "
    "defaults and recommends approve or decline. The decline cutoff comes from the model's ROC curve: "
    "the point that best balances defaults caught against good borrowers approved."
)

with st.sidebar:
    st.header("Credit policy")
    threshold = st.slider(
        "Decline if default probability is at least", 0.10, 0.50, DEFAULT_THRESHOLD, 0.01,
        help="0.19 is the point on the validation ROC curve with the largest gap between defaults caught "
             "and good borrowers declined (Youden's J = TPR - FPR).",
    )
    tpr, fpr, declined = CUTOFF_TABLE[round(threshold, 2)]
    st.markdown(f"**At a {threshold:.0%} cutoff** (validation loans):")
    st.markdown(
        f"- Defaults caught: **{tpr:.0%}**\n"
        f"- Good borrowers declined: **{fpr:.0%}**\n"
        f"- All applicants declined: **{declined:.0%}**"
    )
    st.caption(
        "Lower = stricter (more defaults caught, more good borrowers turned away). "
        "Higher = looser (more approvals, more defaults missed)."
    )

col1, col2 = st.columns(2)
with col1:
    fico = st.slider("FICO score", 640, 850, 700, 5)
    income = st.number_input("Annual income ($)", min_value=10_000, max_value=500_000, value=65_000, step=1_000)
    loan_amount = st.number_input("Loan amount requested ($)", min_value=1_000, max_value=40_000, value=12_000, step=500)
    dti = st.slider(
        "Debt-to-income ratio (%), before this loan", 0.0, 60.0, 18.0, 0.5,
        help="LendingClub's definition: monthly payments on existing debts (car, student loans, credit cards), "
             "not counting the mortgage or this new loan, divided by the applicant's reported monthly income.",
    )
with col2:
    emp_choice = st.selectbox("Years at current job", EMP_OPTIONS, index=len(EMP_OPTIONS) - 1)
    home = HOME_OPTIONS[st.selectbox("Home ownership", list(HOME_OPTIONS))]
    purpose = PURPOSE_OPTIONS[st.selectbox("Loan purpose", list(PURPOSE_OPTIONS))]

if st.button("Score application", type="primary"):
    X = prepare(fico, dti, income, loan_amount, emp_choice, home, purpose)
    p = float(model.predict_proba(X)[:, 1][0])
    decile = risk_decile(p)

    st.subheader("Result")
    c1, c2, c3 = st.columns(3)
    c1.metric("Probability of default", f"{p:.1%}",
              delta=f"{(p - AVERAGE_DEFAULT) * 100:+.1f} pts vs average", delta_color="inverse")
    c2.metric("Risk group (1 = safest, 10 = riskiest)", f"{decile} of 10")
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

    st.write(
        f"Applicants in risk group {decile} defaulted **{DECILE_ACTUAL[decile - 1]:.1%}** of the time "
        f"on held-out test loans, compared with {AVERAGE_DEFAULT:.1%} for all applicants."
    )
    if emp_choice == "Not reported":
        st.info("Employment length was left blank. Blank applicants default at about 27% vs. 19-20% for others: "
                "verify employment before funding.")

with st.expander("About the model"):
    st.markdown(
        f"""
- **Model:** logistic regression (scaled inputs, C = 0.01), trained on 59,974 LendingClub loans issued 2007-2018.
- **How it was chosen:** decision tree, logistic regression, and logistic regression with polynomial features were
  each tuned with 5-fold `GridSearchCV` on the same loans, scored by **ROC AUC**. Logistic regression ranked risk best.
- **ROC AUC:** {CV_AUC:.3f} cross-validated, {TEST_AUC:.3f} on the held-out test set (0.50 = coin flip). The model ranks
  a random defaulter as riskier than a random good borrower about 66% of the time.
- **At the 19% cutoff (test set):** catches 66% of defaults, approves 57% of good borrowers, and lowers the default
  rate among approved loans from 19.8% to 13.0%. It declines 47% of applicants.
- **Biggest risk drivers:** low FICO, a large loan relative to income, and a high debt-to-income ratio.
- **Why not accuracy?** Approving everyone is 80% accurate but catches no defaults.
- **Not used on purpose:** ZIP code and state (they can stand in for protected groups).
"""
    )

st.caption(
    f"The estimate comes from 100,000 LendingClub loans issued 2007-2018 (test ROC AUC {TEST_AUC:.2f}). It ranks applicants "
    "by risk; it is not a guarantee for any one borrower. Use it alongside, not instead of, underwriting review."
)
