"""
Streamlit demo: CKD risk screening for PHC / ASHA workers.
Run:  streamlit run app.py
Keep this file in the same folder as ckd_screening_pipeline.py and the dataset CSV.
First launch trains the model (about 10 seconds); after that it is cached.
"""
import os

import numpy as np
import pandas as pd
import streamlit as st

import ckd_screening_pipeline as pipe

DATA = "CKD_NHANES_2021_2023.csv"
st.set_page_config(page_title="CKD Early Warning", page_icon="🩺", layout="wide")

LABELS = {
    "age": "Age", "male": "Male sex", "bmi": "BMI",
    "bp_systolic": "Systolic BP", "bp_diastolic": "Diastolic BP",
    "diabetes_diagnosed": "Diabetes", "ever_smoked": "Smoking history",
}
ACTIONS = {
    "Low": ("🟢", "Routine follow-up. Re-screen in 12 months.", "green"),
    "Moderate": ("🟠", "Refer for urine ACR + serum creatinine within 4 weeks. Counsel on BP and sugar control.", "orange"),
    "High": ("🔴", "Priority: ASHA call within 24 h. Urine ACR + creatinine this week, and doctor review.", "red"),
}


@st.cache_resource(show_spinner="Training model on first launch...")
def load_model():
    df = pipe.clean(pipe.load_and_label(DATA))
    tr = df.sample(frac=0.8, random_state=pipe.SEED)
    model = pipe.lr_model().fit(tr[pipe.PHC], tr["ckd"])
    oof = pipe.cross_val_predict(pipe.lr_model(), tr[pipe.PHC], tr["ckd"], cv=5,
                                 method="predict_proba")[:, 1]
    t_low = pipe.threshold_for_sensitivity(tr["ckd"], oof, 0.90)
    t_high = pipe.threshold_for_sensitivity(tr["ckd"], oof, 0.50)
    return model, t_low, t_high


def assess(model, t_low, t_high, row: pd.DataFrame):
    """Return risk, tier, and top contributing factors for one or many patients."""
    risk = model.predict_proba(row[pipe.PHC])[:, 1]
    tiers = np.where(risk >= t_high, "High", np.where(risk >= t_low, "Moderate", "Low"))
    # contribution of each variable = coefficient x standardized value (log-odds)
    imp, sc, lr = (model.named_steps[k] for k in ("simpleimputer", "standardscaler", "logisticregression"))
    z = sc.transform(imp.transform(row[pipe.PHC]))
    contrib = z * lr.coef_[0]
    return risk, tiers, contrib


if not os.path.exists(DATA):
    st.error(f"Put {DATA} in this folder and restart.")
    st.stop()

model, t_low, t_high = load_model()

st.title("🩺 CKD Early Warning System")
st.caption("Decision-support prototype. Trained on 5,552 US NHANES adults. "
           "Screening, not diagnosis. Not for clinical use.")

tab1, tab2, tab3 = st.tabs(["Assess a patient", "ASHA worklist", "About and limits"])

# ---------------------------------------------------------------- TAB 1
with tab1:
    c1, c2 = st.columns([1, 1.2])
    with c1:
        st.subheader("Patient details")
        age = st.slider("Age", 18, 80, 55)
        sex = st.radio("Sex", ["Female", "Male"], horizontal=True)
        height = st.number_input("Height (cm)", 120, 210, 165)
        weight = st.number_input("Weight (kg)", 30, 200, 72)
        sbp = st.number_input("Systolic BP (mmHg)", 70, 230, 135)
        dbp = st.number_input("Diastolic BP (mmHg)", 40, 140, 85)
        diabetes = st.checkbox("Known diabetes")
        smoked = st.checkbox("Ever smoked")
        bmi = weight / (height / 100) ** 2
        st.caption(f"BMI: {bmi:.1f}")

    row = pd.DataFrame([{
        "age": age, "male": int(sex == "Male"), "bmi": bmi, "bp_systolic": sbp,
        "bp_diastolic": dbp, "diabetes_diagnosed": float(diabetes), "ever_smoked": float(smoked)}])
    risk, tier, contrib = assess(model, t_low, t_high, row)
    risk, tier, contrib = risk[0], tier[0], contrib[0]
    icon, action, color = ACTIONS[tier]

    with c2:
        st.subheader("Result")
        st.metric("Estimated chance of CKD", f"{risk:.0%}")
        st.markdown(f"### {icon} {tier} risk")
        st.progress(min(float(risk), 1.0))
        st.info(f"**Recommended action:** {action}")

        st.markdown("**Top factors pushing this patient's risk**")
        order = np.argsort(-np.abs(contrib))[:3]
        for i in order:
            name = LABELS[pipe.PHC[i]]
            arrow = "⬆ raises" if contrib[i] > 0 else "⬇ lowers"
            st.write(f"- {name}: {arrow} risk")
        st.caption("The model is a screening tool: a Low result does not rule out CKD.")

# ---------------------------------------------------------------- TAB 2
with tab2:
    st.subheader("Mock worklist (20 simulated patients, sorted by risk)")
    rs = np.random.default_rng(7)
    n = 20
    w = pd.DataFrame({
        "age": rs.integers(30, 80, n), "male": rs.integers(0, 2, n),
        "bmi": rs.normal(28, 5, n).round(1), "bp_systolic": rs.normal(130, 18, n).round(),
        "bp_diastolic": rs.normal(80, 10, n).round(), "diabetes_diagnosed": rs.integers(0, 2, n).astype(float),
        "ever_smoked": rs.integers(0, 2, n).astype(float)})
    w.insert(0, "Patient", [f"Villager {i + 1:02d}" for i in range(n)])
    r, t, ct = assess(model, t_low, t_high, w)
    w["Risk %"] = (r * 100).round(0).astype(int)
    w["Tier"] = t
    w["Main driver"] = [LABELS[pipe.PHC[int(np.argmax(c))]] for c in ct]
    w["Action"] = [ACTIONS[x][1].split(".")[0] for x in t]
    w = w.sort_values("Risk %", ascending=False)
    show = w[["Patient", "age", "Risk %", "Tier", "Main driver", "Action"]]
    st.dataframe(show, hide_index=True)
    a, b, c = st.columns(3)
    a.metric("High", int((w.Tier == "High").sum()))
    b.metric("Moderate", int((w.Tier == "Moderate").sum()))
    c.metric("Low", int((w.Tier == "Low").sum()))
    st.caption("Simulated patients for demonstration only.")

# ---------------------------------------------------------------- TAB 3
with tab3:
    st.subheader("What this is")
    st.write("A risk-stratification tool that helps ASHA workers decide **who should get a "
             "confirmatory kidney test first**, using only data collectable at a village visit.")
    st.subheader("Honest limits")
    st.markdown(
        "- Trained on cross-sectional US data (NHANES 2021-2023). It estimates **current CKD risk**, "
        "not future deterioration. Deterioration prediction needs longitudinal data (planned next step).\n"
        "- Test AUROC about 0.79. Needs validation on Indian populations.\n"
        "- Performance varies across subgroups; fairness must be checked before any rollout.\n"
        "- Cutoffs favour sensitivity (catch cases) at the cost of many false alarms.")
    st.subheader("Roadmap")
    st.markdown("1. Weekly ASHA check-in (weight, BP, symptoms) to build longitudinal data\n"
                "2. Retrain on repeat visits to predict decline in kidney function\n"
                "3. Pilot in one district; track referral completion and late-stage diagnoses")
