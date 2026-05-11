"""
================================================================================
Smart Warehouse Demand Prediction of Consumer Items (LPG Gas)
A Machine Learning Based Approach

Mitra Bharatgas Agency · Murshidabad, West Bengal

HOW TO RUN LOCALLY:
  pip install -r requirements.txt
  streamlit run app.py

HOW TO DEPLOY ON STREAMLIT CLOUD:
  1. Push this entire folder to a GitHub repository
  2. Go to https://share.streamlit.io
  3. Click "New app" → connect your GitHub repo
  4. Set Main file path: app.py
  5. Click Deploy!
================================================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.graph_objects as go
import plotly.express as px
from sklearn.metrics import confusion_matrix

# ── Must be the VERY FIRST Streamlit command ──────────────────────────────────
st.set_page_config(
    page_title="SmartWarehouse · LPG Demand Prediction",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
#MainMenu, footer, header { visibility: hidden; }
.stApp { background: #0d0f14; }

[data-testid="stSidebar"] {
    background: #13161e !important;
    border-right: 1px solid #252a38;
}
[data-testid="stSidebar"] * { color: #94a3b8; }

[data-testid="metric-container"] {
    background: #13161e;
    border: 1px solid #252a38;
    border-radius: 12px;
    padding: 1rem !important;
}
[data-testid="stMetricValue"] {
    font-family: 'Syne', sans-serif !important;
    font-weight: 800 !important;
    color: #e2e8f0 !important;
    font-size: 1.6rem !important;
}
[data-testid="stMetricLabel"] { color: #64748b !important; font-size: 0.78rem !important; }
[data-testid="stMetricDelta"]  { font-size: 0.72rem !important; }

h1, h2, h3, h4 { font-family: 'Syne', sans-serif !important; color: #e2e8f0 !important; }
p, li           { color: #94a3b8; }

.stSelectbox > div > div,
.stNumberInput > div > div > input {
    background: #1a1e2a !important;
    border: 1px solid #2e3448 !important;
    color: #e2e8f0 !important;
    border-radius: 8px !important;
}
.stSelectbox label, .stNumberInput label { color: #64748b !important; font-size: 0.8rem !important; }

.stButton > button {
    background: #3b82f6 !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    padding: 0.65rem 1.5rem !important;
    width: 100% !important;
}
.stButton > button:hover { background: #2563eb !important; }

.stTabs [data-baseweb="tab-list"] {
    background: #13161e; border-radius: 10px; padding: 4px; gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent; color: #64748b;
    border-radius: 8px; font-family: 'Syne', sans-serif; font-weight: 600;
}
.stTabs [aria-selected="true"] {
    background: #1a1e2a !important; color: #60a5fa !important;
}
.stDataFrame { border: 1px solid #252a38 !important; border-radius: 10px !important; }
div[data-testid="stDataFrameResizable"] { background: #13161e !important; }

.stProgress > div > div { background: #3b82f6 !important; }
hr { border-color: #252a38 !important; }
[data-testid="stMarkdownContainer"] p { color: #94a3b8; }

/* Slider */
[data-testid="stSlider"] [data-testid="stMarkdownContainer"] p { color: #64748b !important; font-size:0.75rem; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
BASE      = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, 'models')

MONTHS    = ['January','February','March','April','May','June',
             'July','August','September','October','November','December']
FESTIVALS = {1:'Makar Sankranti',3:'Holi',4:'Eid',10:'Durga Puja',11:'Diwali/Kali Puja'}
DAYS_MAP  = {1:31,2:28,3:31,4:30,5:31,6:30,7:31,8:31,9:30,10:31,11:30,12:31}

PLOT_BASE = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(color='#94a3b8', family='DM Sans'),
    margin=dict(l=10, r=10, t=40, b=10),
)
COLORS = ['#3b82f6','#22c55e','#f59e0b','#ef4444']

# ── Load Models ───────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading ML models...")
def load_models():
    d = MODEL_DIR
    return {
        'reg'     : joblib.load(f'{d}/best_demand_model.pkl'),
        'clf'     : joblib.load(f'{d}/best_stockout_model.pkl'),
        'scaler'  : joblib.load(f'{d}/scaler.pkl'),
        'encoders': joblib.load(f'{d}/label_encoders.pkl'),
        'features': joblib.load(f'{d}/feature_cols.pkl'),
        'info'    : joblib.load(f'{d}/model_info.pkl'),
    }

@st.cache_data(show_spinner="Loading results...")
def load_outputs():
    d = MODEL_DIR
    return {
        'reg_cmp'  : pd.read_csv(f'{d}/regression_comparison.csv'),
        'clf_cmp'  : pd.read_csv(f'{d}/classification_comparison.csv'),
        'preds'    : pd.read_csv(f'{d}/test_predictions.csv'),
        'zone_sum' : pd.read_csv(f'{d}/zone_summary.csv'),
    }

models  = load_models()
outputs = load_outputs()
info    = models['info']
ZONES   = info['zones']

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div style='padding:0.5rem 0 1.5rem 0'>
      <div style='font-family:Syne,sans-serif;font-size:1.25rem;font-weight:800;color:#e2e8f0'>
        ⬡ SmartWarehouse
      </div>
      <div style='font-size:0.7rem;color:#64748b;letter-spacing:0.1em;text-transform:uppercase;margin-top:3px'>
        LPG Demand · Murshidabad
      </div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio("", [
        "◎  Demand Prediction",
        "▦  Model Performance",
        "▣  Inventory Status",
        "◈  About Project",
    ], label_visibility="collapsed")

    st.markdown("<hr>", unsafe_allow_html=True)

    # Model status card
    st.markdown(f"""
    <div style='background:#1a1e2a;border-radius:10px;padding:0.9rem 1rem;border:1px solid #252a38'>
      <div style='font-size:0.65rem;color:#64748b;text-transform:uppercase;
                  letter-spacing:0.08em;margin-bottom:0.7rem'>Active Models</div>
      <div style='font-size:0.78rem;color:#94a3b8;margin-bottom:3px'>
        Demand → <span style='color:#60a5fa;font-weight:600'>{info["best_regression_model"]}</span>
      </div>
      <div style='font-size:0.78rem;color:#94a3b8'>
        Stockout → <span style='color:#60a5fa;font-weight:600'>{info["best_classification_model"]}</span>
      </div>
      <div style='margin-top:0.8rem;font-size:0.68rem;color:#64748b'>
        Train: <span style='color:#94a3b8'>{info["train_rows"]:,} rows</span> ·
        Test: <span style='color:#94a3b8'>{info["test_rows"]:,} rows</span>
      </div>
      <div style='margin-top:0.5rem;display:flex;align-items:center;gap:6px'>
        <div style='width:7px;height:7px;border-radius:50%;background:#22c55e;
                    box-shadow:0 0 6px #22c55e'></div>
        <span style='font-size:0.7rem;color:#22c55e;font-weight:600'>Models Active</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Dataset info
    st.markdown(f"""
    <div style='font-size:0.7rem;color:#64748b;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.5rem'>
      Dataset Info
    </div>
    <div style='font-size:0.78rem;color:#94a3b8;line-height:1.8'>
      📅 Jan 2022 – Dec 2024<br>
      🏙 10 Warehouse Zones<br>
      📊 5,000 Records Total<br>
      🔀 80 / 20 Train-Test Split
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — DEMAND PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
if "Demand" in page:

    st.markdown("""
    <h1 style='margin-bottom:0.2rem'>LPG Demand Forecasting</h1>
    <p style='color:#64748b;margin-bottom:1.8rem;font-size:0.95rem'>
      Enter warehouse & family parameters to predict monthly cylinder demand and stockout risk
    </p>""", unsafe_allow_html=True)

    left, right = st.columns([1.5, 1], gap="large")

    # ── INPUT FORM ────────────────────────────────────────────────────────────
    with left:
        # Zone & Time
        st.markdown("<p style='font-size:0.7rem;text-transform:uppercase;letter-spacing:0.1em;"
                    "color:#3b82f6;font-weight:600;border-bottom:1px solid #252a38;"
                    "padding-bottom:6px;margin-bottom:12px'>Zone & Time</p>",
                    unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1: zone      = st.selectbox("Warehouse Zone", ZONES)
        with c2: month_lbl = st.selectbox("Month", MONTHS)
        with c3: year      = st.number_input("Year", 2022, 2030, 2025)
        month_num = MONTHS.index(month_lbl) + 1

        # Family Profile
        st.markdown("<p style='font-size:0.7rem;text-transform:uppercase;letter-spacing:0.1em;"
                    "color:#3b82f6;font-weight:600;border-bottom:1px solid #252a38;"
                    "padding-bottom:6px;margin-bottom:12px;margin-top:16px'>Family Profile</p>",
                    unsafe_allow_html=True)
        c4, c5, c6 = st.columns(3)
        with c4: members  = st.number_input("Family Members", 1, 20, 4)
        with c5: adults   = st.number_input("Adults",          1, 15, 2)
        with c6: children = st.number_input("Children",        0, 10, 2)

        c7, c8, c9 = st.columns(3)
        with c7: income    = st.number_input("Monthly Income (₹)", 5000, 100000, 22000, step=500)
        with c8: subsidy   = st.selectbox("Subsidy Type", ["PMUY", "Non-Subsidized"])
        with c9: lpg_price = st.number_input("LPG Price (₹/cyl)",  700, 1200, 903)

        # Warehouse Operations
        st.markdown("<p style='font-size:0.7rem;text-transform:uppercase;letter-spacing:0.1em;"
                    "color:#3b82f6;font-weight:600;border-bottom:1px solid #252a38;"
                    "padding-bottom:6px;margin-bottom:12px;margin-top:16px'>Warehouse Operations</p>",
                    unsafe_allow_html=True)
        c10, c11, c12 = st.columns(3)
        with c10: opening   = st.number_input("Opening Stock",       0, 5000, 800)
        with c11: ordered   = st.number_input("Cylinders Ordered",   0, 5000, 430)
        with c12: lead_time = st.number_input("Lead Time (days)",    1, 30,   5)

        c13, c14, c15 = st.columns(3)
        with c13: delivered = st.number_input("Cylinders Delivered", 0, 5000, 410)
        with c14: damaged   = st.number_input("Damaged Cylinders",   0, 100,  0)
        with c15: closing   = st.number_input("Closing Stock",       0, 5000, 790)

        st.markdown("<br>", unsafe_allow_html=True)
        predict_clicked = st.button("▶  Run Prediction")

    # ── RESULTS ───────────────────────────────────────────────────────────────
    with right:
        if predict_clicked:
            is_winter   = 1 if month_num in [12, 1, 2] else 0
            is_festival = 1 if month_num in FESTIVALS  else 0
            days        = DAYS_MAP.get(month_num, 30)

            zone_enc    = int(models['encoders']['Warehouse_Zone'].transform([zone])[0])
            subsidy_enc = int(models['encoders']['Subsidy_Type'].transform([subsidy])[0])

            row = {
                'Warehouse_Zone'            : zone_enc,
                'Year'                      : year,
                'Month_Number'              : month_num,
                'Is_Winter'                 : is_winter,
                'Is_Festival_Month'         : is_festival,
                'Days_in_Month'             : days,
                'No_of_Family_Members'      : members,
                'No_of_Adults'              : adults,
                'No_of_Children'            : children,
                'Monthly_Income (₹)'        : income,
                'Subsidy_Type'              : subsidy_enc,
                'LPG_Price_per_Cylinder (₹)': lpg_price,
                'Zone_Opening_Stock'        : opening,
                'Zone_Cylinders_Ordered'    : ordered,
                'Lead_Time_Days'            : lead_time,
                'Zone_Cylinders_Delivered'  : delivered,
                'Damaged_Cylinders'         : damaged,
                'Zone_Closing_Stock'        : closing,
            }

            feat_cols   = models['features']
            X_in        = pd.DataFrame([[row[c] for c in feat_cols]], columns=feat_cols)
            X_sc        = models['scaler'].transform(X_in)

            demand      = float(max(0.5, round(models['reg'].predict(X_sc)[0], 2)))
            stock_prob  = float(models['clf'].predict_proba(X_sc)[0][1] * 100)
            risk        = 'HIGH' if stock_prob > 60 else ('MEDIUM' if stock_prob > 30 else 'LOW')

            safety_stock = max(1, int(demand * 0.15))
            reorder_pt   = max(1, int(demand * 0.25))
            rec_order    = int(demand * 1.10 + safety_stock)

            st.session_state['pred'] = dict(
                demand=demand, stock_prob=stock_prob, risk=risk,
                safety_stock=safety_stock, reorder_pt=reorder_pt, rec_order=rec_order,
                zone=zone, month=month_lbl, year=year,
                is_winter=is_winter, is_festival=is_festival,
                festival_name=FESTIVALS.get(month_num, '')
            )

            # Save to history
            if 'history' not in st.session_state:
                st.session_state['history'] = []
            st.session_state['history'].insert(0, {
                'Zone': zone, 'Month': f"{month_lbl[:3]} {year}",
                'Predicted Demand': f"{demand} cyl",
                'Stockout Prob': f"{stock_prob:.1f}%",
                'Risk Level': risk,
                'Rec. Order': f"{rec_order} cyl",
            })
            st.session_state['history'] = st.session_state['history'][:10]

        p = st.session_state.get('pred')

        # ── Empty state ──
        if not p:
            st.markdown("""
            <div style='background:#13161e;border:1px dashed #252a38;border-radius:14px;
                        padding:4rem 2rem;text-align:center;margin-top:1rem'>
              <div style='font-size:3rem;opacity:0.25;margin-bottom:1rem'>◎</div>
              <div style='color:#64748b;font-size:0.9rem'>
                Fill in the parameters<br>and click <strong style='color:#94a3b8'>Run Prediction</strong>
              </div>
            </div>""", unsafe_allow_html=True)

        else:
            # ── Demand result card ──
            tags = ""
            if p['is_winter']:
                tags += "<span style='background:#3b82f620;color:#60a5fa;border:1px solid #3b82f640;" \
                        "border-radius:20px;font-size:0.72rem;padding:3px 10px;margin:2px'>❄ Winter</span> "
            if p['is_festival']:
                tags += f"<span style='background:#f59e0b20;color:#f59e0b;border:1px solid #f59e0b40;" \
                        f"border-radius:20px;font-size:0.72rem;padding:3px 10px;margin:2px'>🎉 {p['festival_name']}</span>"

            st.markdown(f"""
            <div style='background:linear-gradient(135deg,#13161e 0%,#1a1e2a 100%);
                        border:1px solid #3b82f6;border-radius:14px;padding:1.8rem;
                        text-align:center;margin-bottom:1rem'>
              <div style='font-size:0.68rem;color:#60a5fa;text-transform:uppercase;
                          letter-spacing:0.1em;margin-bottom:0.5rem'>
                {p['zone']} · {p['month']} {p['year']}
              </div>
              <div style='font-family:Syne,sans-serif;font-size:4.5rem;font-weight:800;
                          color:#60a5fa;line-height:1'>{p['demand']}</div>
              <div style='font-size:0.82rem;color:#64748b;margin-top:4px'>cylinders / month</div>
              <div style='margin-top:10px'>{tags}</div>
            </div>""", unsafe_allow_html=True)

            # KPI chips
            m1, m2, m3 = st.columns(3)
            m1.metric("Safety Stock",      f"{p['safety_stock']} cyl")
            m2.metric("Reorder Point",     f"{p['reorder_pt']} cyl")
            m3.metric("Recommended Order", f"{p['rec_order']} cyl")

            # Risk gauge
            risk_color = {'HIGH':'#ef4444','MEDIUM':'#f59e0b','LOW':'#22c55e'}[p['risk']]
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number",
                value=p['stock_prob'],
                number={'suffix':'%','font':{'size':26,'color':'#e2e8f0','family':'Syne'}},
                title={'text':'Stockout Probability','font':{'size':12,'color':'#64748b'}},
                gauge={
                    'axis': {'range':[0,100],'tickcolor':'#252a38','tickfont':{'color':'#64748b','size':10}},
                    'bar':  {'color':risk_color,'thickness':0.22},
                    'bgcolor': '#1a1e2a', 'bordercolor': '#252a38',
                    'steps': [
                        {'range':[0,30],  'color':'#22c55e12'},
                        {'range':[30,60], 'color':'#f59e0b12'},
                        {'range':[60,100],'color':'#ef444412'},
                    ],
                }
            ))
            fig_g.update_layout(**PLOT_BASE, height=200, margin=dict(l=20,r=20,t=40,b=10))
            st.plotly_chart(fig_g, use_container_width=True, config={'displayModeBar':False})

            verdicts = {
                'LOW'   : '🟢 Low risk. Stock is adequate for predicted demand.',
                'MEDIUM': '🟡 Moderate risk. Consider topping up the order quantity.',
                'HIGH'  : '🔴 High risk! Place an urgent replenishment order now.'
            }
            risk_bg   = {'HIGH':'#ef444415','MEDIUM':'#f59e0b15','LOW':'#22c55e15'}[p['risk']]
            risk_bord = {'HIGH':'#ef444440','MEDIUM':'#f59e0b40','LOW':'#22c55e40'}[p['risk']]
            st.markdown(f"""
            <div style='background:{risk_bg};border:1px solid {risk_bord};border-radius:10px;
                        padding:0.85rem 1rem;display:flex;align-items:center;gap:0.8rem;margin-top:0.5rem'>
              <span style='background:{risk_color}30;color:{risk_color};border:1px solid {risk_bord};
                           padding:3px 12px;border-radius:20px;font-size:0.75rem;font-weight:700;
                           white-space:nowrap'>{p['risk']} RISK</span>
              <span style='color:#94a3b8;font-size:0.85rem'>{verdicts[p['risk']]}</span>
            </div>""", unsafe_allow_html=True)

    # ── Prediction History ────────────────────────────────────────────────────
    if st.session_state.get('history'):
        st.markdown("<hr>", unsafe_allow_html=True)
        hcol1, hcol2 = st.columns([4,1])
        hcol1.markdown("#### 🕐 Prediction History")
        with hcol2:
            if st.button("Clear History"):
                st.session_state['history'] = []
                st.session_state.pop('pred', None)
                st.rerun()
        hist_df = pd.DataFrame(st.session_state['history'])
        st.dataframe(hist_df, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
elif "Performance" in page:
    st.markdown("""
    <h1 style='margin-bottom:0.2rem'>Model Performance</h1>
    <p style='color:#64748b;margin-bottom:1.8rem;font-size:0.95rem'>
      Comparison of all 8 trained ML models evaluated on the 20% test set
    </p>""", unsafe_allow_html=True)

    reg_cmp = outputs['reg_cmp']
    clf_cmp = outputs['clf_cmp']
    preds   = outputs['preds']

    # ── KPI Row ───────────────────────────────────────────────────────────────
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Best Demand Model",    info['best_regression_model'])
    k2.metric("R² Score",             f"{info['regression_r2']:.4f}")
    k3.metric("MAE",                  f"{info['regression_mae']:.4f} cyl")
    k4.metric("Best Stockout Model",  info['best_classification_model'])
    k5.metric("Stockout Accuracy",    f"{info['classification_accuracy']*100:.1f}%")

    st.markdown("<hr>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊  Model Comparison",
        "◌  Prediction Analysis",
        "⊞  Confusion Matrix",
        "▤  Full Metrics Table",
    ])

    # ── Tab 1: Model Comparison ───────────────────────────────────────────────
    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            fig_r = go.Figure(go.Bar(
                x=reg_cmp['R2_Score'], y=reg_cmp['Model'], orientation='h',
                marker=dict(color=COLORS[:len(reg_cmp)], cornerradius=6),
                text=[f"  {v:.4f}" for v in reg_cmp['R2_Score']],
                textposition='outside', textfont=dict(color='#94a3b8', size=11),
            ))
            fig_r.update_layout(**PLOT_BASE, title='Regression — R² Score',
                title_font=dict(color='#e2e8f0', size=13), height=280,
                xaxis=dict(range=[0,1.1], gridcolor='#1a1e2a', color='#64748b', tickfont=dict(size=10)),
                yaxis=dict(gridcolor='rgba(0,0,0,0)', color='#94a3b8', tickfont=dict(size=11)),
            )
            st.plotly_chart(fig_r, use_container_width=True, config={'displayModeBar':False})

        with c2:
            fig_c = go.Figure(go.Bar(
                x=clf_cmp['F1_Score'], y=clf_cmp['Model'], orientation='h',
                marker=dict(color=COLORS[:len(clf_cmp)], cornerradius=6),
                text=[f"  {v:.4f}" for v in clf_cmp['F1_Score']],
                textposition='outside', textfont=dict(color='#94a3b8', size=11),
            ))
            fig_c.update_layout(**PLOT_BASE, title='Classification — F1 Score',
                title_font=dict(color='#e2e8f0', size=13), height=280,
                xaxis=dict(range=[0,1.1], gridcolor='#1a1e2a', color='#64748b', tickfont=dict(size=10)),
                yaxis=dict(gridcolor='rgba(0,0,0,0)', color='#94a3b8', tickfont=dict(size=11)),
            )
            st.plotly_chart(fig_c, use_container_width=True, config={'displayModeBar':False})

        # Combined multi-metric bar
        fig_m = go.Figure()
        for col, color, label in [
            ('R2_Score','#3b82f6','R² Score'),
            ('MAE','#f59e0b','MAE'),
            ('RMSE','#ef4444','RMSE'),
        ]:
            fig_m.add_trace(go.Bar(
                name=label, x=reg_cmp['Model'], y=reg_cmp[col],
                marker_color=color, opacity=0.85,
                text=[f"{v:.4f}" for v in reg_cmp[col]],
                textposition='outside', textfont=dict(color='#94a3b8', size=9),
            ))
        fig_m.update_layout(**PLOT_BASE, barmode='group', title='Regression — All Metrics Compared',
            title_font=dict(color='#e2e8f0', size=13), height=320,
            legend=dict(font=dict(color='#94a3b8', size=11)),
            xaxis=dict(gridcolor='rgba(0,0,0,0)', color='#94a3b8'),
            yaxis=dict(gridcolor='#1a1e2a', color='#64748b'),
        )
        st.plotly_chart(fig_m, use_container_width=True, config={'displayModeBar':False})

    # ── Tab 2: Prediction Analysis ────────────────────────────────────────────
    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            sample = preds.sample(min(500, len(preds)), random_state=42)
            lim = [
                min(sample['Actual_Demand'].min(), sample['Predicted_Demand'].min()) - 0.1,
                max(sample['Actual_Demand'].max(), sample['Predicted_Demand'].max()) + 0.1,
            ]
            fig_s = go.Figure()
            fig_s.add_trace(go.Scatter(
                x=sample['Actual_Demand'], y=sample['Predicted_Demand'],
                mode='markers',
                marker=dict(color='#3b82f6', opacity=0.5, size=5),
                name='Predictions',
            ))
            fig_s.add_trace(go.Scatter(
                x=lim, y=lim, mode='lines',
                line=dict(color='#ef4444', dash='dash', width=1.5),
                name='Perfect Prediction',
            ))
            fig_s.update_layout(**PLOT_BASE, title='Actual vs Predicted Demand',
                title_font=dict(color='#e2e8f0', size=13), height=320,
                xaxis=dict(title='Actual (cylinders)', gridcolor='#1a1e2a', color='#64748b'),
                yaxis=dict(title='Predicted (cylinders)', gridcolor='#1a1e2a', color='#64748b'),
                legend=dict(font=dict(color='#94a3b8')),
            )
            st.plotly_chart(fig_s, use_container_width=True, config={'displayModeBar':False})

        with c2:
            errors = preds['Actual_Demand'] - preds['Predicted_Demand']
            fig_e = go.Figure(go.Histogram(
                x=errors, nbinsx=30, opacity=0.8,
                marker=dict(color='#3b82f6', line=dict(color='rgba(0,0,0,0)')),
            ))
            fig_e.add_vline(x=0,            line_color='#ef4444', line_dash='dash', line_width=1.5,
                            annotation_text='Zero Error', annotation_font_color='#ef4444')
            fig_e.add_vline(x=errors.mean(), line_color='#f59e0b', line_dash='dot', line_width=1.5,
                            annotation_text=f'Mean: {errors.mean():.4f}', annotation_font_color='#f59e0b')
            fig_e.update_layout(**PLOT_BASE, title='Prediction Error Distribution',
                title_font=dict(color='#e2e8f0', size=13), height=320,
                xaxis=dict(title='Error (Actual − Predicted)', gridcolor='#1a1e2a', color='#64748b'),
                yaxis=dict(title='Frequency', gridcolor='#1a1e2a', color='#64748b'),
            )
            st.plotly_chart(fig_e, use_container_width=True, config={'displayModeBar':False})

        # Error stats
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Mean Error",     f"{errors.mean():.4f}")
        e2.metric("Std of Error",   f"{errors.std():.4f}")
        e3.metric("Max |Error|",    f"{errors.abs().max():.4f}")
        e4.metric("Within ±0.1",   f"{(errors.abs()<=0.1).mean()*100:.1f}%")

    # ── Tab 3: Confusion Matrix ────────────────────────────────────────────────
    with tab3:
        cm = confusion_matrix(preds['Actual_Stockout'], preds['Predicted_Stockout'])
        tn, fp, fn, tp = cm.ravel()
        precision = tp/(tp+fp) if (tp+fp)>0 else 0
        recall    = tp/(tp+fn) if (tp+fn)>0 else 0
        f1_val    = 2*precision*recall/(precision+recall) if (precision+recall)>0 else 0

        c1, c2 = st.columns([1, 1.2])
        with c1:
            fig_cm = go.Figure(go.Heatmap(
                z=cm, x=['Pred: No Stockout','Pred: Stockout'],
                y=['Act: No Stockout','Act: Stockout'],
                colorscale=[[0,'#13161e'],[0.5,'#1e3a5f'],[1,'#3b82f6']],
                text=[[str(v) for v in row] for row in cm],
                texttemplate='<b>%{text}</b>', textfont=dict(size=24, color='white'),
                showscale=False,
            ))
            fig_cm.update_layout(**PLOT_BASE, title='Confusion Matrix — Stockout Prediction',
                title_font=dict(color='#e2e8f0', size=13), height=360,
                xaxis=dict(color='#94a3b8', side='bottom'),
                yaxis=dict(color='#94a3b8', autorange='reversed'),
            )
            st.plotly_chart(fig_cm, use_container_width=True, config={'displayModeBar':False})

        with c2:
            st.markdown("#### What each cell means")
            cells = [
                (f"{tp}", "True Positive",  "#22c55e", "Correctly identified a real stockout"),
                (f"{tn}", "True Negative",  "#3b82f6", "Correctly identified no stockout"),
                (f"{fp}", "False Positive", "#f59e0b", "Predicted stockout — was actually fine"),
                (f"{fn}", "False Negative", "#ef4444", "Missed a real stockout — most costly!"),
            ]
            for val, label, color, desc in cells:
                st.markdown(f"""
                <div style='background:{color}15;border:1px solid {color}35;border-radius:10px;
                            padding:0.75rem 1rem;margin-bottom:0.5rem;
                            display:flex;align-items:center;gap:1rem'>
                  <div style='font-family:Syne,sans-serif;font-size:1.8rem;font-weight:800;
                              color:{color};min-width:50px;text-align:center'>{val}</div>
                  <div>
                    <div style='font-size:0.8rem;font-weight:600;color:#e2e8f0'>{label}</div>
                    <div style='font-size:0.75rem;color:#64748b'>{desc}</div>
                  </div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            r1, r2, r3 = st.columns(3)
            r1.metric("Precision", f"{precision:.4f}", help="Of all stockout predictions, how many were correct?")
            r2.metric("Recall",    f"{recall:.4f}",    help="Of all real stockouts, how many did we catch?")
            r3.metric("F1 Score",  f"{f1_val:.4f}",    help="Harmonic mean of Precision & Recall")

    # ── Tab 4: Full Metrics Table ──────────────────────────────────────────────
    with tab4:
        st.markdown("#### Regression Models — Full Metrics")
        st.dataframe(
            reg_cmp.round(4).style
            .highlight_max(subset=['R2_Score'], color='#1e3a5f')
            .highlight_min(subset=['MAE','RMSE'], color='#1e3a5f'),
            use_container_width=True, hide_index=True,
        )
        st.markdown("#### Classification Models — Full Metrics")
        st.dataframe(
            clf_cmp.round(4).style
            .highlight_max(subset=['F1_Score','Accuracy','Precision','Recall'], color='#1e3a5f'),
            use_container_width=True, hide_index=True,
        )
        st.markdown("#### Sample Predictions (first 50 rows of test set)")
        st.dataframe(preds.head(50).round(3), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — INVENTORY STATUS
# ══════════════════════════════════════════════════════════════════════════════
elif "Inventory" in page:
    st.markdown("""
    <h1 style='margin-bottom:0.2rem'>Inventory Status</h1>
    <p style='color:#64748b;margin-bottom:1.8rem;font-size:0.95rem'>
      Zone-wise stock levels across all 10 Murshidabad warehouse zones (from Zone Summary data)
    </p>""", unsafe_allow_html=True)

    zone_sum = outputs['zone_sum'].copy()

    # Simulate current stock status from summary data
    np.random.seed(7)
    zone_sum['Current_Stock']  = (zone_sum['Avg_Zone_Closing_Stock'] * np.random.uniform(0.5, 1.2, len(zone_sum))).astype(int)
    zone_sum['Est_Demand']     = zone_sum['Avg_Monthly_Demand'].round(0).astype(int)
    zone_sum['Reorder_Point']  = (zone_sum['Est_Demand'] * 0.25).astype(int)
    zone_sum['Safety_Stock']   = (zone_sum['Est_Demand'] * 0.15).astype(int)
    zone_sum['Fill_Rate']      = (zone_sum['Current_Stock'] / zone_sum['Est_Demand'].clip(1) * 100).clip(0, 150).round(1)
    zone_sum['Status']         = zone_sum.apply(
        lambda r: 'Critical' if r['Current_Stock'] < r['Safety_Stock']
                  else ('Low' if r['Current_Stock'] < r['Reorder_Point'] else 'Good'), axis=1)

    critical = (zone_sum['Status']=='Critical').sum()
    low      = (zone_sum['Status']=='Low').sum()
    good     = (zone_sum['Status']=='Good').sum()

    # Summary KPIs
    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("🔴 Critical Zones",  critical)
    s2.metric("🟡 Low Stock Zones", low)
    s3.metric("🟢 Good Zones",      good)
    s4.metric("Avg Fill Rate",      f"{zone_sum['Fill_Rate'].mean():.1f}%")
    s5.metric("Total Stock",        f"{zone_sum['Current_Stock'].sum():,} cyl")

    st.markdown("<hr>", unsafe_allow_html=True)

    # Zone cards — 2 columns
    cols = st.columns(2)
    for i, row in zone_sum.iterrows():
        color_map = {'Critical':'#ef4444','Low':'#f59e0b','Good':'#22c55e'}
        emoji_map = {'Critical':'🔴','Low':'🟡','Good':'🟢'}
        c = color_map[row['Status']]
        e = emoji_map[row['Status']]
        fill = min(row['Fill_Rate'], 100)

        with cols[i % 2]:
            st.markdown(f"""
            <div style='background:#13161e;border:1px solid #252a38;border-left:4px solid {c};
                        border-radius:0 12px 12px 0;padding:1.1rem 1.2rem;margin-bottom:0.8rem'>
              <div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:0.8rem'>
                <span style='font-family:Syne,sans-serif;font-weight:700;color:#e2e8f0;font-size:1rem'>
                  {row['Warehouse_Zone']}
                </span>
                <span style='background:{c}20;color:{c};border:1px solid {c}40;border-radius:20px;
                             font-size:0.7rem;padding:2px 10px;font-weight:700'>{e} {row["Status"]}</span>
              </div>
              <div style='display:grid;grid-template-columns:repeat(4,1fr);gap:0.5rem;margin-bottom:0.8rem'>
                <div>
                  <div style='font-size:0.62rem;color:#64748b;margin-bottom:2px'>STOCK</div>
                  <div style='font-family:JetBrains Mono,monospace;color:#e2e8f0;font-size:0.9rem;font-weight:500'>
                    {row['Current_Stock']}
                  </div>
                </div>
                <div>
                  <div style='font-size:0.62rem;color:#64748b;margin-bottom:2px'>DEMAND</div>
                  <div style='font-family:JetBrains Mono,monospace;color:#e2e8f0;font-size:0.9rem;font-weight:500'>
                    {row['Est_Demand']}
                  </div>
                </div>
                <div>
                  <div style='font-size:0.62rem;color:#64748b;margin-bottom:2px'>REORDER PT</div>
                  <div style='font-family:JetBrains Mono,monospace;color:#e2e8f0;font-size:0.9rem;font-weight:500'>
                    {row['Reorder_Point']}
                  </div>
                </div>
                <div>
                  <div style='font-size:0.62rem;color:#64748b;margin-bottom:2px'>SAFETY</div>
                  <div style='font-family:JetBrains Mono,monospace;color:#e2e8f0;font-size:0.9rem;font-weight:500'>
                    {row['Safety_Stock']}
                  </div>
                </div>
              </div>
              <div style='font-size:0.7rem;color:#64748b;margin-bottom:4px'>
                Fill Rate: <span style='color:{c};font-weight:600'>{row["Fill_Rate"]}%</span>
              </div>
              <div style='height:5px;background:#1a1e2a;border-radius:3px;overflow:hidden'>
                <div style='height:100%;width:{fill}%;background:{c};border-radius:3px'></div>
              </div>
            </div>""", unsafe_allow_html=True)

    # Zone overview chart
    st.markdown("### Zone-wise Stock Overview")
    fig_inv = go.Figure()
    bar_colors = [color_map[s] for s in zone_sum['Status']]
    fig_inv.add_trace(go.Bar(
        x=zone_sum['Warehouse_Zone'], y=zone_sum['Current_Stock'],
        name='Current Stock', marker_color=bar_colors, opacity=0.85,
        text=[f"{v}%" for v in zone_sum['Fill_Rate']],
        textposition='outside', textfont=dict(color='#94a3b8', size=10),
    ))
    fig_inv.add_trace(go.Scatter(
        x=zone_sum['Warehouse_Zone'], y=zone_sum['Est_Demand'],
        name='Est. Monthly Demand', mode='lines+markers',
        line=dict(color='#60a5fa', width=2, dash='dot'),
        marker=dict(size=7, color='#60a5fa'),
    ))
    fig_inv.add_trace(go.Scatter(
        x=zone_sum['Warehouse_Zone'], y=zone_sum['Reorder_Point'],
        name='Reorder Point', mode='lines',
        line=dict(color='#f59e0b', width=1.5, dash='dash'),
    ))
    fig_inv.update_layout(**PLOT_BASE, height=380,
        title='Current Stock vs Demand vs Reorder Point — All Zones',
        title_font=dict(color='#e2e8f0', size=13),
        xaxis=dict(gridcolor='rgba(0,0,0,0)', color='#94a3b8', tickangle=-20),
        yaxis=dict(title='Cylinders', gridcolor='#1a1e2a', color='#64748b'),
        legend=dict(font=dict(color='#94a3b8')),
    )
    st.plotly_chart(fig_inv, use_container_width=True, config={'displayModeBar':False})

    # Stockout records chart
    st.markdown("### Historical Stockout Records by Zone")
    fig_so = px.bar(
        zone_sum.sort_values('Stockout_Records', ascending=False),
        x='Warehouse_Zone', y='Stockout_Records',
        color='Stockout_Records',
        color_continuous_scale=['#22c55e','#f59e0b','#ef4444'],
        text='Stockout_Records',
    )
    fig_so.update_traces(textposition='outside', textfont=dict(color='#94a3b8', size=10))
    fig_so.update_layout(**PLOT_BASE, height=320, showlegend=False,
        title_font=dict(color='#e2e8f0', size=13),
        xaxis=dict(gridcolor='rgba(0,0,0,0)', color='#94a3b8', tickangle=-20),
        yaxis=dict(title='Stockout Records', gridcolor='#1a1e2a', color='#64748b'),
        coloraxis_showscale=False,
    )
    st.plotly_chart(fig_so, use_container_width=True, config={'displayModeBar':False})


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — ABOUT
# ══════════════════════════════════════════════════════════════════════════════
elif "About" in page:
    st.markdown("""
    <h1 style='margin-bottom:0.2rem'>About This Project</h1>
    <p style='color:#64748b;margin-bottom:1.8rem;font-size:0.95rem'>
      Smart Warehouse Demand Prediction of Consumer Items (LPG Gas) — A Machine Learning Based Approach
    </p>""", unsafe_allow_html=True)

    # Project info cards
    c1, c2 = st.columns(2)
    for col, icon, title, body in [
        (c1, "◉", "Project Goal",
         "Predict future LPG cylinder demand for Mitra Bharatgas Agency across 10 warehouse zones "
         "in Murshidabad, West Bengal. The system analyzes demand patterns, seasonal variations, "
         "festival effects, and supply chain factors to generate accurate forecasts. "
         "Goal: minimize stockouts and overstocking through a data-driven approach."),
        (c2, "◈", "Dataset",
         "5,000 records (Jan 2022 – Dec 2024) across 10 zones. Features include seasonality, "
         "festival periods (Durga Puja, Eid, Diwali etc.), family demographics (income, members, adults), "
         "LPG pricing, subsidy type, and warehouse inventory operations. "
         "Split: 80% training (4,000 rows) / 20% testing (1,000 rows) via stratified sampling."),
    ]:
        with col:
            st.markdown(f"""
            <div style='background:#13161e;border:1px solid #252a38;border-radius:12px;
                        padding:1.5rem;margin-bottom:1rem;height:100%'>
              <div style='font-size:1.6rem;margin-bottom:0.7rem'>{icon}</div>
              <h3 style='margin-bottom:0.6rem;font-size:1rem'>{title}</h3>
              <p style='color:#94a3b8;font-size:0.875rem;line-height:1.7'>{body}</p>
            </div>""", unsafe_allow_html=True)

    c3, c4 = st.columns(2)
    for col, icon, title, body in [
        (c3, "▦", "ML Models Used",
         "<strong style='color:#e2e8f0'>Regression (Demand Prediction):</strong><br>"
         "Linear Regression · Decision Tree · Random Forest ✓ · Gradient Boosting<br><br>"
         "<strong style='color:#e2e8f0'>Classification (Stockout Risk):</strong><br>"
         "Logistic Regression · Decision Tree · Random Forest · Gradient Boosting ✓<br><br>"
         "Best models selected by R² (regression) and F1-Score (classification)."),
        (c4, "⬡", "5-Step ML Pipeline",
         "Step 1 → Data Preprocessing (encode, scale, clean)<br>"
         "Step 2 → Model Training (4 models each task)<br>"
         "Step 3 → Visualization (charts, error analysis)<br>"
         "Step 4 → Prediction on new data<br>"
         "Step 5 → Dashboard Report<br><br>"
         "All models serialized as .pkl files and loaded into this Streamlit app."),
    ]:
        with col:
            st.markdown(f"""
            <div style='background:#13161e;border:1px solid #252a38;border-radius:12px;
                        padding:1.5rem;margin-bottom:1rem'>
              <div style='font-size:1.6rem;margin-bottom:0.7rem'>{icon}</div>
              <h3 style='margin-bottom:0.6rem;font-size:1rem'>{title}</h3>
              <p style='color:#94a3b8;font-size:0.875rem;line-height:1.85'>{body}</p>
            </div>""", unsafe_allow_html=True)

    # Tech stack
    st.markdown("""
    <div style='background:#13161e;border:1px solid #252a38;border-radius:12px;padding:1.5rem;margin-bottom:1.5rem'>
      <div style='font-size:1.6rem;margin-bottom:0.7rem'>◷</div>
      <h3 style='margin-bottom:1rem;font-size:1rem'>Technology Stack</h3>
      <div style='display:flex;flex-wrap:wrap;gap:0.5rem'>
    """ + "".join([
        f"<span style='background:#1a1e2a;border:1px solid #2e3448;color:#94a3b8;"
        f"font-size:0.78rem;padding:4px 14px;border-radius:20px;"
        f"font-family:JetBrains Mono,monospace'>{t}</span>"
        for t in ['Python 3.12','scikit-learn','pandas','numpy',
                  'Streamlit','Plotly','joblib','openpyxl','matplotlib','seaborn']
    ]) + "</div></div>", unsafe_allow_html=True)

    # Best model summary row
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("#### 🏆 Best Model Performance Summary")
    b1, b2, b3, b4, b5, b6 = st.columns(6)
    b1.metric("Demand Model",   info['best_regression_model'].split()[0])
    b2.metric("R² Score",       f"{info['regression_r2']:.4f}")
    b3.metric("MAE",            f"{info['regression_mae']:.4f}")
    b4.metric("Stockout Model", info['best_classification_model'].split()[0])
    b5.metric("Accuracy",       f"{info['classification_accuracy']*100:.2f}%")
    b6.metric("F1 Score",       f"{info['classification_f1']:.4f}")

    # Deployment guide
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("#### 🚀 How to Deploy on Streamlit Cloud")
    st.markdown("""
    <div style='background:#13161e;border:1px solid #252a38;border-radius:12px;padding:1.5rem'>
      <ol style='color:#94a3b8;font-size:0.9rem;line-height:2.2;margin:0;padding-left:1.2rem'>
        <li>Push the entire <code style='background:#1a1e2a;padding:2px 6px;border-radius:4px;color:#60a5fa'>warehouse_streamlit_app/</code> folder to a <strong style='color:#e2e8f0'>GitHub repository</strong></li>
        <li>Go to <a href='https://share.streamlit.io' style='color:#60a5fa'>https://share.streamlit.io</a> and sign in with GitHub</li>
        <li>Click <strong style='color:#e2e8f0'>"New app"</strong> → connect your repository</li>
        <li>Set <strong style='color:#e2e8f0'>Main file path</strong> to: <code style='background:#1a1e2a;padding:2px 6px;border-radius:4px;color:#60a5fa'>app.py</code></li>
        <li>Click <strong style='color:#22c55e'>"Deploy!"</strong> — done! Your app gets a public URL instantly</li>
      </ol>
      <div style='margin-top:1rem;padding:0.75rem 1rem;background:#22c55e12;border:1px solid #22c55e30;
                  border-radius:8px;font-size:0.82rem;color:#94a3b8'>
        ✅ <strong style='color:#e2e8f0'>Important:</strong> Make sure the <code style='color:#60a5fa'>models/</code> folder
        (with all .pkl and .csv files) is included in the repo — the app loads models from there.
        The <code style='color:#60a5fa'>requirements.txt</code> file tells Streamlit Cloud which packages to install automatically.
      </div>
    </div>
    """, unsafe_allow_html=True)
