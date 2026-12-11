import pandas as pd
df = pd.read_csv("train_u6lujuX_CVtuZ9i.csv")


df['Gender'] = df['Gender'].fillna(df['Gender'].mode()[0])

df['Married'] = df['Married'].fillna(df['Married'].mode()[0])

df['Dependents'] = df['Dependents'].fillna(df['Dependents'].mode()[0])

df['Self_Employed'] = df['Self_Employed'].fillna(df['Self_Employed'].mode()[0])

df['Loan_Amount_Term'] = df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].mode()[0])

df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].median())

df['Credit_History'] = df['Credit_History'].fillna(df['Credit_History'].mode()[0])

df = df.drop(columns=['Loan_ID'])

df['Dependents'] = df['Dependents'].str.replace('+', '', regex=False)

df['Dependents'] = df['Dependents'].astype(int)   # <-- سطر مضاف: تحويل Dependents لأرقام

mapping = {
    'Loan_Status': {'Y': 1, 'N': 0},
    'Gender': {'Male': 1, 'Female': 0},
    'Married': {'Yes': 1, 'No': 0},
    'Education': {'Graduate': 1, 'Not Graduate': 0},
    'Self_Employed': {'Yes': 1, 'No': 0},
    'Property_Area': {'Semiurban':2,'Urban': 1, 'Rural': 0}
}

for col, values in mapping.items():
    df[col] = df[col].map(values)
    
x = df.drop(columns=['Loan_Status'])
y = df['Loan_Status']
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
        stratify=y
)

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)


from sklearn.linear_model import LogisticRegression

log_model = LogisticRegression(random_state=42)

log_model.fit(x_train_scaled, y_train)
y_pred = log_model.predict(x_test_scaled)


# ===== أسطر مضافة: بناء Pipeline وحفظ الموديل في loan_model.pkl =====
# (الـ app بيبعت بيانات خام، فلازم الـ Scaler والموديل يكونوا في Pipeline واحد)
from sklearn.pipeline import Pipeline

model_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(random_state=42)),
])
model_pipeline.fit(x_train, y_train)

import joblib
joblib.dump(model_pipeline, "loan_model.pkl")
# =====================================================================


# #####################################################################
# ######################  Streamlit App (UI only)  ####################
# #####################################################################

import altair as alt
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Bank Loan Approval Prediction",
    page_icon="🏦",
    layout="wide",
)

GREEN = "#16a34a"
RED = "#e11d48"
ACCENT = "#4f46e5"
MUTED = "#94a3b8"

# --- Load Saved Model ---
@st.cache_resource
def load_model():
    return joblib.load("loan_model.pkl")

try:
    model = load_model()
except FileNotFoundError:
    st.error("ملف 'loan_model.pkl' غير موجود. شغّل كود حفظ الموديل في الـ Notebook الأول وحط الملف جنب app.py.")
    st.stop()


@st.cache_data
def load_raw():
    return pd.read_csv("train_u6lujuX_CVtuZ9i.csv")

df_raw = load_raw()

FEATURES = list(x.columns)
AREA_MAP = {"Semiurban": 2, "Urban": 1, "Rural": 0}

LABELS = {
    "Gender": "Gender",
    "Married": "Marital status",
    "Dependents": "Dependents",
    "Education": "Education",
    "Self_Employed": "Self employed",
    "ApplicantIncome": "Applicant income",
    "CoapplicantIncome": "Coapplicant income",
    "LoanAmount": "Loan amount",
    "Loan_Amount_Term": "Loan term",
    "Credit_History": "Credit history",
    "Property_Area": "Property area",
}

# أرقام عربي/فارسي -> إنجليزي (علشان الكتابة في الخانات تشتغل بأي كيبورد)
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def parse_number(text, minimum=0.0):
    t = str(text).strip().translate(DIGITS)
    t = t.replace(",", "").replace("٬", "").replace("٫", ".")
    try:
        v = float(t)
    except ValueError:
        return None
    return v if v >= minimum else None


def explain_prediction(input_row: pd.DataFrame) -> pd.Series:
    """مساهمة كل خاصية في القرار (coef × القيمة بعد الـ scaling)."""
    scaled = model.named_steps["scaler"].transform(input_row)[0]
    coefs = model.named_steps["clf"].coef_[0]
    return pd.Series(scaled * coefs, index=input_row.columns)


# --- Header ---
st.title("🏦 Bank Loan Approval Prediction System")
st.caption("Machine Learning Course Project — Logistic Regression Pipeline")

tab_predict, tab_why, tab_data = st.tabs([
    "🔮 Loan Prediction",
    "🔍 Why this decision?",
    "📊 Data Relationships",
])

# ==================== TAB 1: PREDICTION ====================
with tab_predict:
    st.subheader("Enter Applicant Information")

    with st.form("loan_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            married = st.selectbox("Married", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
            education = st.selectbox("Education", ["Graduate", "Not Graduate"])

        with col2:
            self_employed = st.selectbox("Self Employed", ["No", "Yes"])
            property_area = st.selectbox("Property Area", ["Semiurban", "Urban", "Rural"])
            credit_history = st.selectbox(
                "Credit History",
                options=[1.0, 0.0],
                format_func=lambda v: "Good Credit History (1)" if v == 1.0 else "No / Bad Credit History (0)",
            )
            loan_term = st.selectbox(
                "Loan Amount Term (Months)",
                [360.0, 180.0, 240.0, 120.0, 300.0, 480.0, 84.0, 60.0],
                format_func=lambda v: f"{int(v)}",
            )

        with col3:
            applicant_income_txt = st.text_input("Applicant Income ($)", value="5000")
            coapplicant_income_txt = st.text_input("Coapplicant Income ($)", value="1500")
            loan_amount_txt = st.text_input("Loan Amount (in thousands)", value="130")

        submitted = st.form_submit_button("Predict Loan Status", type="primary", use_container_width=True)

    if submitted:
        applicant_income = parse_number(applicant_income_txt, 0)
        coapplicant_income = parse_number(coapplicant_income_txt, 0)
        loan_amount = parse_number(loan_amount_txt, 1)

        if applicant_income is None or coapplicant_income is None or loan_amount is None:
            st.error("Please enter valid numbers (income ≥ 0, loan amount ≥ 1).")
        else:
            # نفس الـ Mapping بتاع الـ Notebook بالظبط
            input_df = pd.DataFrame([{
                "Gender": 1 if gender == "Male" else 0,
                "Married": 1 if married == "Yes" else 0,
                "Dependents": 3 if dependents == "3+" else int(dependents),
                "Education": 1 if education == "Graduate" else 0,
                "Self_Employed": 1 if self_employed == "Yes" else 0,
                "ApplicantIncome": applicant_income,
                "CoapplicantIncome": coapplicant_income,
                "LoanAmount": loan_amount,
                "Loan_Amount_Term": loan_term,
                "Credit_History": credit_history,
                "Property_Area": AREA_MAP[property_area],
            }])[FEATURES]

            st.session_state["result"] = {
                "prediction": int(model.predict(input_df)[0]),
                "approve_prob": float(model.predict_proba(input_df)[0][1]),
                "contrib": explain_prediction(input_df),
                "display": {
                    "Gender": gender,
                    "Married": married,
                    "Dependents": dependents,
                    "Education": education,
                    "Self_Employed": self_employed,
                    "ApplicantIncome": f"${applicant_income:,.0f}",
                    "CoapplicantIncome": f"${coapplicant_income:,.0f}",
                    "LoanAmount": f"${loan_amount * 1000:,.0f}",
                    "Loan_Amount_Term": f"{int(loan_term)} months",
                    "Credit_History": "Good" if credit_history == 1.0 else "Bad / none",
                    "Property_Area": property_area,
                },
                "total_income": applicant_income + coapplicant_income,
                "requested": loan_amount * 1000,
                "installment": loan_amount * 1000 / loan_term,
            }

    # ---------- Result (under the form) ----------
    result = st.session_state.get("result")
    if result is not None:
        st.divider()
        approve_prob = result["approve_prob"]
        reject_prob = 1 - approve_prob

        res_col1, res_col2 = st.columns([2, 1])

        with res_col1:
            if result["prediction"] == 1:
                st.success(f"### ✅ Loan Approved\n**Approval Confidence:** {approve_prob:.1%}")
            else:
                st.error(f"### ❌ Loan Rejected\n**Rejection Confidence:** {reject_prob:.1%}")

            st.write("Approval Probability")
            st.progress(approve_prob)
            st.caption("Open the **Why this decision?** tab to see the reasons behind this result.")

        with res_col2:
            st.metric("Total Monthly Income", f"${result['total_income']:,.0f}")
            st.metric("Requested Loan", f"${result['requested']:,.0f}")
            st.metric("Est. Monthly Installment", f"${result['installment']:,.0f}",
                      help="Simple estimate: loan amount ÷ term (no interest).")

# ==================== TAB 2: WHY THIS DECISION ====================
with tab_why:
    result = st.session_state.get("result")

    if result is None:
        st.info("Make a prediction in the **Loan Prediction** tab first, then come back here.")
    else:
        approved = result["prediction"] == 1
        contrib = result["contrib"]
        display = result["display"]
        order = list(contrib.abs().sort_values(ascending=False).index)

        st.subheader("Why this decision?")
        st.markdown(
            f"The model **{'approved' if approved else 'rejected'}** this application "
            f"with an approval probability of **{result['approve_prob']:.1%}**. "
            "The three factors that mattered most:"
        )
        for f in order[:3]:
            effect = "supported approval" if contrib[f] > 0 else "worked against approval"
            st.markdown(f"- **{LABELS[f]}** ({display[f]}) {effect}.")

        c_left, c_right = st.columns([1.25, 1], gap="large")

        with c_left:
            st.write("**Impact of each factor**")
            imp = pd.DataFrame({
                "Factor": [LABELS[f] for f in order],
                "Impact": [float(contrib[f]) for f in order],
            })
            chart = (
                alt.Chart(imp)
                .mark_bar(cornerRadius=4)
                .encode(
                    y=alt.Y("Factor:N", sort=list(imp["Factor"]), title=None),
                    x=alt.X("Impact:Q", title="← against approval        supports approval →"),
                    color=alt.condition(alt.datum.Impact > 0, alt.value(GREEN), alt.value(RED)),
                    tooltip=["Factor:N", alt.Tooltip("Impact:Q", format=".2f")],
                )
                .properties(height=360)
            )
            st.altair_chart(chart, use_container_width=True)

        with c_right:
            st.write("**Details**")
            table = pd.DataFrame({
                "Factor": [LABELS[f] for f in order],
                "Applicant value": [display[f] for f in order],
                "Effect": ["▲ Supports" if contrib[f] > 0 else "▼ Against" for f in order],
                "Impact": [round(float(contrib[f]), 2) for f in order],
            })
            st.dataframe(table, hide_index=True, use_container_width=True, height=360)

        st.caption(
            "Impact = model coefficient × the applicant's standardized value. "
            "Educational model trained on 614 applications — not for real credit decisions."
        )

# ==================== TAB 3: DATA RELATIONSHIPS ====================
def quantile_bins(s: pd.Series, q: int = 4):
    b = pd.qcut(s, q=q, duplicates="drop")
    labels = [f"{max(i.left, 0):,.0f}–{i.right:,.0f}" for i in b.cat.categories]
    out = b.cat.rename_categories(labels).astype(object)
    out = out.where(out.notna(), "Unknown")
    order = labels + (["Unknown"] if s.isna().any() else [])
    return out, order


@st.cache_data
def build_relationship_data():
    d = df_raw.copy()
    d["Status"] = d["Loan_Status"].map({"Y": "Approved", "N": "Rejected"})

    d["Credit_History"] = d["Credit_History"].map({1.0: "Good", 0.0: "Bad"}).fillna("Unknown")
    d["Loan_Amount_Term"] = d["Loan_Amount_Term"].apply(
        lambda v: "Unknown" if pd.isna(v) else str(int(v))
    )
    for c in ["Gender", "Married", "Dependents", "Education", "Self_Employed", "Property_Area"]:
        d[c] = d[c].fillna("Unknown").astype(str)

    d["ApplicantIncome_bin"], order_app = quantile_bins(d["ApplicantIncome"], 4)
    d["LoanAmount_bin"], order_loan = quantile_bins(d["LoanAmount"], 4)

    co = d["CoapplicantIncome"]
    co_bin = pd.Series("None", index=co.index, dtype=object)
    pos = co[co > 0]
    pos_bin, order_pos = quantile_bins(pos, 3)
    co_bin.loc[pos.index] = pos_bin
    d["CoapplicantIncome_bin"] = co_bin
    order_co = ["None"] + order_pos

    terms = sorted([t for t in d["Loan_Amount_Term"].unique() if t != "Unknown"], key=int)

    specs = [
        ("Credit history", "Credit_History", ["Bad", "Good", "Unknown"]),
        ("Property area", "Property_Area", ["Rural", "Semiurban", "Urban"]),
        ("Education", "Education", ["Graduate", "Not Graduate"]),
        ("Marital status", "Married", ["No", "Yes", "Unknown"]),
        ("Dependents", "Dependents", ["0", "1", "2", "3+", "Unknown"]),
        ("Gender", "Gender", ["Female", "Male", "Unknown"]),
        ("Self employed", "Self_Employed", ["No", "Yes", "Unknown"]),
        ("Loan term (months)", "Loan_Amount_Term", terms + ["Unknown"]),
        ("Applicant income ($)", "ApplicantIncome_bin", order_app),
        ("Coapplicant income ($)", "CoapplicantIncome_bin", order_co),
        ("Loan amount (thousands)", "LoanAmount_bin", order_loan),
    ]
    specs = [(t, c, [o for o in order if o in set(d[c])]) for t, c, order in specs]
    return d, specs


def relationship_chart(data, col, order, mode, overall):
    if mode == "Approval rate":
        g = (
            data.groupby(col)["Status"]
            .agg(n="size", rate=lambda s: (s == "Approved").mean() * 100)
            .reset_index()
            .rename(columns={col: "category"})
        )
        base = alt.Chart(g).encode(
            x=alt.X("category:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("rate:Q", title="Approval rate (%)", scale=alt.Scale(domain=[0, 112]),
                    axis=alt.Axis(values=[0, 25, 50, 75, 100])),
            tooltip=[
                alt.Tooltip("category:N", title="Group"),
                alt.Tooltip("rate:Q", title="Approval rate %", format=".1f"),
                alt.Tooltip("n:Q", title="Applicants"),
            ],
        )
        bars = base.mark_bar(color=ACCENT, cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
        labels = base.mark_text(dy=-8, fontSize=12).encode(text=alt.Text("rate:Q", format=".0f"))
        rule = (
            alt.Chart(pd.DataFrame({"y": [overall]}))
            .mark_rule(strokeDash=[5, 4], color=MUTED)
            .encode(y="y:Q")
        )
        return (bars + labels + rule).properties(height=250), g

    g = (
        data.groupby([col, "Status"]).size().reset_index(name="count")
        .rename(columns={col: "category"})
    )
    chart = (
        alt.Chart(g)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("category:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("count:Q", title="Applicants"),
            color=alt.Color(
                "Status:N",
                scale=alt.Scale(domain=["Approved", "Rejected"], range=[GREEN, RED]),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=[
                alt.Tooltip("category:N", title="Group"),
                alt.Tooltip("Status:N"),
                alt.Tooltip("count:Q", title="Applicants"),
            ],
        )
        .properties(height=250)
    )
    return chart, g


with tab_data:
    data, specs = build_relationship_data()
    overall = (data["Status"] == "Approved").mean() * 100

    st.subheader("Dataset Overview")
    k1, k2, k3 = st.columns(3)
    k1.metric("Total Applications", f"{len(data):,}")
    k2.metric("Approval Rate (Y)", f"{overall:.1f}%")
    k3.metric("Rejection Rate (N)", f"{100 - overall:.1f}%")

    st.write("**Correlation of each feature with approval**")
    corr = df.corr()["Loan_Status"].drop("Loan_Status").sort_values()
    cdf = pd.DataFrame({"Feature": [LABELS[f] for f in corr.index], "Correlation": corr.values})
    corr_chart = (
        alt.Chart(cdf)
        .mark_bar(cornerRadius=4)
        .encode(
            y=alt.Y("Feature:N", sort=list(cdf["Feature"][::-1]), title=None),
            x=alt.X("Correlation:Q", title="Correlation with approval (−1 to 1)"),
            color=alt.condition(alt.datum.Correlation > 0, alt.value(GREEN), alt.value(RED)),
            tooltip=["Feature:N", alt.Tooltip("Correlation:Q", format=".2f")],
        )
        .properties(height=300)
    )
    st.altair_chart(corr_chart, use_container_width=True)
    st.caption("Credit history is by far the strongest signal; most other features have a weak relationship.")

    st.divider()
    st.subheader("Relationship of each feature with Loan Status")
    mode = st.radio("Chart type", ["Approval rate", "Applicant counts"], horizontal=True)
    st.caption("The dashed line shows the overall approval rate." if mode == "Approval rate"
               else "Bars show how many applicants were approved or rejected in each group.")

    cols = st.columns(2, gap="large")
    for i, (title, col, order) in enumerate(specs):
        with cols[i % 2]:
            st.write(f"**{title}**")
            chart, g = relationship_chart(data, col, order, mode, overall)
            st.altair_chart(chart, use_container_width=True)
            if mode == "Approval rate":
                known = g[g["category"] != "Unknown"]
                if len(known) > 1:
                    hi = known.loc[known["rate"].idxmax()]
                    lo = known.loc[known["rate"].idxmin()]
                    st.caption(
                        f"Highest: **{hi['category']}** ({hi['rate']:.0f}%) · "
                        f"Lowest: **{lo['category']}** ({lo['rate']:.0f}%)"
                    )
