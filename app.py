import streamlit as st
import numpy as np
import joblib
import plotly.graph_objects as go

# ======================
# CONFIG
# ======================
st.set_page_config(page_title="FinShield AI | Risk Dashboard", layout="wide")

# ======================
# STYLING
# ======================
st.markdown("""
<style>

/* 🔥 APPLY TIMES NEW ROMAN FONT */
html, body, [class*="css"] {
    font-family: "Times New Roman", Times, serif !important;
}

/* 🌌 BACKGROUND */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 40%, #064e3b 100%);
    color: #e5e7eb;
}

/* 🎯 HEADER CARD */
.main-header {
    background: rgba(255,255,255,0.08);
    backdrop-filter: blur(8px);
    padding: 2rem;
    border-radius: 12px;
    text-align: center;
    margin-bottom: 2rem;
    border: 1px solid rgba(255,255,255,0.12);
}

/* 🔥 MAIN TITLE */
.main-title {
    font-size: 38px;
    font-weight: 700;
    letter-spacing: 1px;
    color: #ffffff;
}

/* 🔥 SUBTITLE (INCREASED SIZE) */
.sub-title {
    font-size: 26px;
    font-weight: 600;
    color: #e2e8f0;
    margin-top: 5px;
}

/* INPUT CARD */
.input-card {
    background: rgba(255,255,255,0.06);
    backdrop-filter: blur(6px);
    padding: 25px;
    border-radius: 12px;
    border: 1px solid rgba(255,255,255,0.1);
}

label {
    color: #e5e7eb !important;
    font-weight: 700 !important;
}

input, .stNumberInput input {
    background-color: rgba(255,255,255,0.10) !important;
    color: black !important;
}

/* BUTTON */
.stButton>button {
    width: 100%;
    background: linear-gradient(90deg, #10b981, #3b82f6);
    color: white;
    height: 3.5rem;
    border-radius: 10px;
    font-weight: bold;
}

/* METRICS */
[data-testid="metric-container"] {
    background: rgba(255,255,255,0.07);
    padding: 15px;
    border-radius: 10px;
    border: 1px solid rgba(255,255,255,0.12);
    text-align: center;
}

[data-testid="stMetricValue"] {
    color: #ffffff !important;
}

[data-testid="stMetricLabel"] {
    color: #ffffff !important;
}

/* CHART BOX */
.stPlotlyChart {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 10px;
    margin-bottom: 15px;
}

</style>
""", unsafe_allow_html=True)
# ======================
# LOAD MODEL
# ======================
@st.cache_resource
def load_assets():
    return joblib.load("loan_model.pkl"), joblib.load("scaler.pkl")

model, scaler = load_assets()

# ======================
# HEADER
# ======================
st.markdown('<div class="main-header"><h1>🛡️ FinShield Risk Intelligence</h1><p>Loan Default Prediction Dashboard</p></div>', unsafe_allow_html=True)

# ======================
# INPUT
# ======================
with st.container():
    st.markdown('<div class="input-card">', unsafe_allow_html=True)
    st.subheader("📋 Core Financial Metrics")

    col1, col2, col3 = st.columns(3)

    with col1:
        loan_amnt = st.number_input("Loan Amount ($)", 1000, 50000, 10000)
        annual_inc = st.number_input("Annual Income ($)", 10000, 500000, 60000)
        dti = st.number_input("DTI", 0.0, 50.0, 15.0)

    with col2:
        int_rate = st.slider("Interest Rate (%)", 5.0, 35.0, 12.0)
        revol_util = st.slider("Credit Utilization (%)", 0.0, 100.0, 40.0)
        installment = st.number_input("Installment ($)", 0, 5000, 300)

    with col3:
        revol_bal = st.number_input("Revolving Balance ($)", 0, 100000, 12000)
        bc_open_to_buy = st.number_input("Available Credit ($)", 0, 200000, 8000)

    run_btn = st.button("EXECUTE RISK ASSESSMENT")
    st.markdown('</div>', unsafe_allow_html=True)

# ======================
# PREDICTION
# ======================
if run_btn:

    data = np.array([[
        loan_amnt, int_rate, dti, annual_inc,
        bc_open_to_buy, revol_util, installment, revol_bal
    ]])

    scaled = scaler.transform(data)
    prob = model.predict_proba(scaled)[0][1]

    # Risk logic
    if prob < 0.25:
        decision, risk, color = "APPROVE", "LOW", "#10b981"
    elif prob < 0.55:
        decision, risk, color = "REVIEW", "MEDIUM", "#f59e0b"
    else:
        decision, risk, color = "DECLINE", "HIGH", "#ef4444"

    # KPIs
    k1, k2, k3 = st.columns(3)
    k1.metric("Risk Probability", f"{prob:.2%}")
    k2.markdown(f"### Decision: <span style='color:{color}'>{decision}</span>", unsafe_allow_html=True)
    k3.metric("Risk Level", risk)

    st.markdown("---")

    v1, v2 = st.columns(2)
    v3, v4 = st.columns(2)

    # ======================
    # GAUGE
    # ======================
    with v1:
        fig1 = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob*100,
            gauge={'axis': {'range': [0, 100]}, 'bar': {'color': color}}
        ))
        fig1.update_layout(paper_bgcolor='rgba(0,0,0,0)', font=dict(color="white"))
        st.plotly_chart(fig1, use_container_width=True)

    # ======================
    # BAR
    # ======================
    with v2:
        fig2 = go.Figure(go.Bar(
            x=["Interest", "DTI", "Income", "Util"],
            y=[int_rate, dti, annual_inc/1000, revol_util],
            marker_color="#10b981"
        ))
        fig2.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color="white"),
            xaxis=dict(
                color="white",
                tickfont=dict(color="white"),
                showgrid=False
            ),
            yaxis=dict(
                color="white",
                tickfont=dict(color="white"),
                gridcolor='rgba(255,255,255,0.1)'
            )
        )
        st.plotly_chart(fig2, use_container_width=True)



  

    # ======================
    # RADAR
    # ======================
    with v3:
        fig3 = go.Figure(go.Scatterpolar(
            r=[int_rate/35, dti/50, revol_util/100, 0.5],
            theta=['Rate', 'DTI', 'Utilization', 'Benchmark'],
            fill='toself'
        ))
        fig3.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color="white"),
            polar=dict(bgcolor='rgba(0,0,0,0)')
        )
        st.plotly_chart(fig3, use_container_width=True)

    # ======================
    # DONUT
    # ======================
    with v4:
        fig4 = go.Figure(go.Pie(
            labels=["Safe", "Risk"],
            values=[1-prob, prob],
            hole=0.6,
            marker=dict(colors=["#10b981", "#3b82f6"])
        ))
        fig4.update_layout(paper_bgcolor='rgba(0,0,0,0)', font=dict(color="white"))
        st.plotly_chart(fig4, use_container_width=True)

else:
    st.info("👋 Enter data and click button to analyze risk")