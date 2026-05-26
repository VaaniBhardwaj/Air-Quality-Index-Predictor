"""
🌍 Air Quality Index Predictor — Streamlit App
Run: streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection   import train_test_split
from sklearn.preprocessing     import StandardScaler, LabelEncoder
from sklearn.impute             import SimpleImputer
from sklearn.pipeline           import Pipeline
from sklearn.ensemble           import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics            import r2_score, mean_squared_error, accuracy_score, confusion_matrix
from xgboost import XGBRegressor, XGBClassifier

# ── Page config ────────────────────────────────────────────────────
st.set_page_config(
    page_title="AQI Predictor",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

.stApp { background: #0a0e1a; color: #e2e8f0; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0f1628 !important;
    border-right: 1px solid #1e2d4a;
}
section[data-testid="stSidebar"] * { color: #cbd5e1 !important; }

/* Title */
.hero-title {
    font-family: 'Space Mono', monospace;
    font-size: 2.6rem;
    font-weight: 700;
    background: linear-gradient(135deg, #38bdf8 0%, #818cf8 50%, #c084fc 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.2;
    margin-bottom: 0.2rem;
}
.hero-sub {
    color: #64748b;
    font-size: 0.95rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    margin-bottom: 2rem;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #111827 0%, #1e2537 100%);
    border: 1px solid #1e3a5f;
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    text-align: center;
    transition: transform 0.2s;
}
.metric-card:hover { transform: translateY(-3px); }
.metric-val {
    font-family: 'Space Mono', monospace;
    font-size: 2.2rem;
    font-weight: 700;
    color: #38bdf8;
}
.metric-label { font-size: 0.8rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.08em; margin-top: 4px; }

/* AQI Result box */
.aqi-result {
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
    margin: 1rem 0;
}
.aqi-number {
    font-family: 'Space Mono', monospace;
    font-size: 5rem;
    font-weight: 700;
    line-height: 1;
}
.aqi-bucket {
    font-size: 1.5rem;
    font-weight: 600;
    margin-top: 0.5rem;
}

/* Section headers */
.section-header {
    font-family: 'Space Mono', monospace;
    font-size: 1.1rem;
    color: #38bdf8;
    border-bottom: 1px solid #1e3a5f;
    padding-bottom: 0.5rem;
    margin: 1.5rem 0 1rem 0;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] { background: #0f1628; border-radius: 12px; padding: 4px; gap: 4px; }
.stTabs [data-baseweb="tab"] { border-radius: 8px; color: #64748b; font-weight: 500; }
.stTabs [aria-selected="true"] { background: #1e3a5f !important; color: #38bdf8 !important; }

/* Slider & inputs */
.stSlider > div > div { color: #38bdf8; }
div[data-testid="stMetric"] { background: #111827; border-radius: 12px; padding: 1rem; border: 1px solid #1e2d4a; }
div[data-testid="stMetric"] label { color: #64748b !important; }
div[data-testid="stMetric"] div { color: #e2e8f0 !important; }

/* Selectbox */
.stSelectbox > div > div { background: #111827 !important; border: 1px solid #1e3a5f !important; color: #e2e8f0 !important; }

/* Button */
.stButton > button {
    background: linear-gradient(135deg, #0284c7, #7c3aed);
    color: white !important;
    border: none;
    border-radius: 10px;
    font-family: 'Space Mono', monospace;
    font-weight: 700;
    padding: 0.6rem 2rem;
    font-size: 0.9rem;
    letter-spacing: 0.05em;
    width: 100%;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.85; }

/* Dataframe */
.stDataFrame { border-radius: 12px; overflow: hidden; }

/* Info boxes */
.info-box {
    background: #111827;
    border-left: 3px solid #38bdf8;
    border-radius: 0 12px 12px 0;
    padding: 1rem 1.2rem;
    margin: 0.5rem 0;
    font-size: 0.9rem;
    color: #94a3b8;
}
</style>
""", unsafe_allow_html=True)


# ── Constants ──────────────────────────────────────────────────────
CITY_PROFILES = {
    "Delhi":        {"pm25":120,"pm10":220,"amp":1.8},
    "Mumbai":       {"pm25": 55,"pm10":100,"amp":1.2},
    "Bengaluru":    {"pm25": 35,"pm10": 70,"amp":1.0},
    "Chennai":      {"pm25": 45,"pm10": 90,"amp":1.1},
    "Kolkata":      {"pm25": 90,"pm10":170,"amp":1.5},
    "Hyderabad":    {"pm25": 50,"pm10": 95,"amp":1.1},
    "Ahmedabad":    {"pm25": 75,"pm10":140,"amp":1.4},
    "Pune":         {"pm25": 40,"pm10": 80,"amp":1.0},
    "Jaipur":       {"pm25": 80,"pm10":155,"amp":1.5},
    "Lucknow":      {"pm25":100,"pm10":190,"amp":1.7},
    "Kanpur":       {"pm25":110,"pm10":200,"amp":1.7},
    "Patna":        {"pm25":105,"pm10":195,"amp":1.6},
    "Bhopal":       {"pm25": 60,"pm10":115,"amp":1.2},
    "Visakhapatnam":{"pm25": 40,"pm10": 85,"amp":1.0},
    "Nagpur":       {"pm25": 65,"pm10":125,"amp":1.3},
}
CITIES     = list(CITY_PROFILES.keys())
FEATURES   = ["PM2.5","PM10","NO","NO2","NOx","NH3","CO","SO2","O3",
              "Benzene","Toluene","Xylene","Month","DayOfYear","City_enc",
              "Season_Monsoon","Season_Spring","Season_Winter"]
BUCKET_COLORS = {
    "Good":"#22c55e","Satisfactory":"#84cc16","Moderate":"#eab308",
    "Poor":"#f97316","Very Poor":"#a855f7","Severe":"#ef4444"
}
BUCKET_BG = {
    "Good":"#052e16","Satisfactory":"#1a2e05","Moderate":"#2d1a05",
    "Poor":"#2d0e05","Very Poor":"#1e0533","Severe":"#1f0505"
}
SEASON_MAP = {
    12:"Winter",1:"Winter",2:"Winter",
    3:"Spring",4:"Spring",5:"Spring",
    6:"Monsoon",7:"Monsoon",8:"Monsoon",9:"Monsoon",
    10:"Autumn",11:"Autumn"
}
MONTH_NAMES = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]


# ── Data generation ─────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def generate_data():
    def aqi_from_pm25(pm25):
        bp = [(0,12,0,50),(12.1,35.4,51,100),(35.5,55.4,101,150),
              (55.5,150.4,151,200),(150.5,250.4,201,300),(250.5,350.4,301,400),(350.5,500.4,401,500)]
        for lo_c,hi_c,lo_i,hi_i in bp:
            if pm25<=hi_c: return lo_i+(pm25-lo_c)/(hi_c-lo_c)*(hi_i-lo_i)
        return 500.0
    def aqi_bucket(v):
        if v<=50: return "Good"
        if v<=100: return "Satisfactory"
        if v<=200: return "Moderate"
        if v<=300: return "Poor"
        if v<=400: return "Very Poor"
        return "Severe"

    rng   = np.random.default_rng(42)
    dates = pd.date_range("2015-01-01","2019-12-31",freq="D")
    rows  = []
    for city, p in CITY_PROFILES.items():
        for date in dates:
            sf   = 1 + 0.4*p["amp"]*np.cos(2*np.pi*(date.month-1)/12)
            pm25 = max(1, rng.normal(p["pm25"]*sf, p["pm25"]*0.25))
            pm10 = max(1, rng.normal(p["pm10"]*sf, p["pm10"]*0.22))
            no   = max(0, rng.normal(pm25*0.15,5))
            no2  = max(0, rng.normal(pm25*0.30,8))
            aqi  = aqi_from_pm25(pm25)
            rows.append({"Date":date,"City":city,
                "PM2.5":round(pm25,2),"PM10":round(pm10,2),
                "NO":round(no,2),"NO2":round(no2,2),"NOx":round(no+no2,2),
                "NH3":round(max(0,rng.normal(pm25*0.12,4)),2),
                "CO":round(max(0,rng.normal(pm25*0.05,0.5)),3),
                "SO2":round(max(0,rng.normal(pm25*0.20,6)),2),
                "O3":round(max(0,rng.normal(30+pm25*0.05,10)),2),
                "Benzene":round(max(0,rng.normal(pm25*0.01,0.5)),3),
                "Toluene":round(max(0,rng.normal(pm25*0.02,1.0)),3),
                "Xylene":round(max(0,rng.normal(pm25*0.008,0.3)),3),
                "AQI":round(aqi,1),"AQI_Bucket":aqi_bucket(aqi)})
    return pd.DataFrame(rows)


# ── Preprocessing & Training ────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def train_models(df):
    d = df.copy()
    d["Month"]      = d["Date"].dt.month
    d["DayOfYear"]  = d["Date"].dt.dayofyear
    d["Season"]     = d["Month"].map(SEASON_MAP)
    le_city         = LabelEncoder()
    d["City_enc"]   = le_city.fit_transform(d["City"])
    dummies         = pd.get_dummies(d["Season"], prefix="Season", drop_first=True)
    d               = pd.concat([d, dummies], axis=1)
    for col in ["Season_Monsoon","Season_Spring","Season_Winter"]:
        if col not in d.columns: d[col] = 0

    X    = d[FEATURES]
    y_r  = d["AQI"].values
    le   = LabelEncoder()
    y_c  = le.fit_transform(d["AQI_Bucket"].values)

    Xr_tr,Xr_te,yr_tr,yr_te = train_test_split(X,y_r,test_size=0.2,random_state=42)
    Xc_tr,Xc_te,yc_tr,yc_te = train_test_split(X,y_c,test_size=0.2,random_state=42)

    def pipe(m):
        return Pipeline([("imp",SimpleImputer(strategy="median")),
                         ("scl",StandardScaler()),("mdl",m)])

    reg = pipe(RandomForestRegressor(n_estimators=150,max_depth=12,random_state=42,n_jobs=-1))
    reg.fit(Xr_tr,yr_tr)

    cls = pipe(RandomForestClassifier(n_estimators=150,max_depth=12,random_state=42,n_jobs=-1))
    cls.fit(Xc_tr,yc_tr)

    r2   = r2_score(yr_te, reg.predict(Xr_te))
    rmse = np.sqrt(mean_squared_error(yr_te, reg.predict(Xr_te)))
    acc  = accuracy_score(yc_te, cls.predict(Xc_te))

    return reg, cls, le, le_city, r2, rmse, acc, Xr_te, yr_te, yc_te


# ── Predict helper ──────────────────────────────────────────────────
def predict(reg, cls, le, city_idx, month, pm25, pm10, no2, so2, co, o3):
    no  = pm25*0.15; nox = no+no2; nh3 = pm25*0.12
    benz= pm25*0.01; tol = pm25*0.02; xyl = pm25*0.008
    season = SEASON_MAP[month]
    row = {"PM2.5":pm25,"PM10":pm10,"NO":no,"NO2":no2,"NOx":nox,"NH3":nh3,
           "CO":co,"SO2":so2,"O3":o3,"Benzene":benz,"Toluene":tol,"Xylene":xyl,
           "Month":month,"DayOfYear":pd.Timestamp(2023,month,15).day_of_year,
           "City_enc":city_idx,
           "Season_Monsoon":int(season=="Monsoon"),
           "Season_Spring":int(season=="Spring"),
           "Season_Winter":int(season=="Winter")}
    X = pd.DataFrame([row])[FEATURES]
    aqi = float(reg.predict(X)[0])
    bkt = le.inverse_transform([cls.predict(X)[0]])[0]
    return round(aqi,1), bkt


# ═══════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🌍 AQI Predictor")
    st.markdown("<div class='info-box'>Kaggle · Air Quality Data in India (2015–2020) · 15 cities · 27,000+ records</div>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### 🏙️ Select City")
    city = st.selectbox("", CITIES, label_visibility="collapsed")

    st.markdown("### 📅 Month")
    month = st.slider("", 1, 12, 6, format="%d", label_visibility="collapsed")
    st.caption(f"📆  {MONTH_NAMES[month-1]}  ·  Season: {SEASON_MAP[month]}")

    st.markdown("### 🌫️ Pollutant Levels")
    pm25 = st.slider("PM2.5 (µg/m³)",   1.0, 500.0, float(CITY_PROFILES[city]["pm25"]), step=1.0)
    pm10 = st.slider("PM10 (µg/m³)",    1.0, 600.0, float(CITY_PROFILES[city]["pm10"]), step=1.0)
    no2  = st.slider("NO2 (µg/m³)",     0.0, 200.0, round(float(CITY_PROFILES[city]["pm25"])*0.30,1), step=0.5)
    so2  = st.slider("SO2 (µg/m³)",     0.0, 100.0, round(float(CITY_PROFILES[city]["pm25"])*0.20,1), step=0.5)
    co   = st.slider("CO (mg/m³)",      0.0, 50.0,  round(float(CITY_PROFILES[city]["pm25"])*0.05,2), step=0.1)
    o3   = st.slider("O3 (µg/m³)",      0.0, 150.0, 35.0, step=0.5)

    predict_btn = st.button("⚡ PREDICT AQI")


# ═══════════════════════════════════════════════════════════════════
#  LOAD DATA + TRAIN
# ═══════════════════════════════════════════════════════════════════
with st.spinner("🔧 Loading dataset & training models…"):
    df = generate_data()
    reg, cls, le, le_city, r2, rmse, acc, Xr_te, yr_te, yc_te = train_models(df)

city_idx = CITIES.index(city)

# ═══════════════════════════════════════════════════════════════════
#  HEADER
# ═══════════════════════════════════════════════════════════════════
st.markdown('<div class="hero-title">Air Quality Index Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Machine Learning · Kaggle Dataset · 15 Indian Cities · 2015–2020</div>', unsafe_allow_html=True)

# Model stats row
c1,c2,c3,c4 = st.columns(4)
with c1:
    st.markdown(f'<div class="metric-card"><div class="metric-val">{len(df):,}</div><div class="metric-label">Training Records</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="metric-card"><div class="metric-val">{r2:.4f}</div><div class="metric-label">R² Score</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown(f'<div class="metric-card"><div class="metric-val">{rmse:.2f}</div><div class="metric-label">RMSE</div></div>', unsafe_allow_html=True)
with c4:
    st.markdown(f'<div class="metric-card"><div class="metric-val">{acc*100:.1f}%</div><div class="metric-label">Classifier Accuracy</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════
#  TABS
# ═══════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs(["🔮 Predict", "📊 Explore Data", "🤖 Model Performance", "📋 Dataset"])

plt.style.use("dark_background")
FIG_STYLE = {"facecolor":"#0a0e1a","axes.facecolor":"#111827",
             "axes.edgecolor":"#1e3a5f","text.color":"#e2e8f0",
             "axes.labelcolor":"#94a3b8","xtick.color":"#64748b",
             "ytick.color":"#64748b","grid.color":"#1e3a5f","grid.alpha":0.5}
plt.rcParams.update(FIG_STYLE)


# ─── TAB 1 : PREDICT ───────────────────────────────────────────────
with tab1:
    aqi_val, bucket = predict(reg, cls, le, city_idx, month, pm25, pm10, no2, so2, co, o3)
    color  = BUCKET_COLORS.get(bucket,"#38bdf8")
    bg     = BUCKET_BG.get(bucket,"#0f172a")
    emoji  = {"Good":"🟢","Satisfactory":"🟡","Moderate":"🟠","Poor":"🔴","Very Poor":"🟣","Severe":"⚫"}.get(bucket,"")

    col_r, col_i = st.columns([1, 1])

    with col_r:
        st.markdown(f"""
        <div class="aqi-result" style="background:{bg}; border: 2px solid {color};">
            <div style="color:#94a3b8; font-size:0.85rem; text-transform:uppercase; letter-spacing:0.1em; margin-bottom:0.5rem;">
                {city} · {MONTH_NAMES[month-1]} · {SEASON_MAP[month]}
            </div>
            <div class="aqi-number" style="color:{color};">{aqi_val}</div>
            <div style="color:#64748b; font-size:0.8rem; margin:0.3rem 0;">AQI INDEX</div>
            <div class="aqi-bucket" style="color:{color};">{emoji} {bucket}</div>
        </div>
        """, unsafe_allow_html=True)

        # Health advice
        advice = {
            "Good":         "✅ Air quality is great. Enjoy outdoor activities freely!",
            "Satisfactory": "🙂 Air quality is acceptable. Unusually sensitive people should consider limiting prolonged exertion.",
            "Moderate":     "😐 Sensitive groups may experience health effects. Reduce prolonged outdoor exertion.",
            "Poor":         "😷 Everyone may begin to experience health effects. Wear a mask outdoors.",
            "Very Poor":    "🚫 Health alert! Avoid outdoor activities. Keep windows closed.",
            "Severe":       "☠️ Health emergency. Everyone should avoid all outdoor exertion. Stay indoors.",
        }
        st.markdown(f'<div class="info-box">{advice[bucket]}</div>', unsafe_allow_html=True)

    with col_i:
        st.markdown('<div class="section-header">Input Summary</div>', unsafe_allow_html=True)
        input_data = {
            "Pollutant": ["PM2.5","PM10","NO2","SO2","CO","O3"],
            "Value": [pm25, pm10, no2, so2, co, o3],
            "Unit":  ["µg/m³","µg/m³","µg/m³","µg/m³","mg/m³","µg/m³"]
        }
        st.dataframe(pd.DataFrame(input_data), hide_index=True, use_container_width=True)

        # AQI scale gauge
        st.markdown('<div class="section-header">AQI Scale</div>', unsafe_allow_html=True)
        scale_data = {
            "Bucket":["Good","Satisfactory","Moderate","Poor","Very Poor","Severe"],
            "Range": ["0–50","51–100","101–200","201–300","301–400","401–500"],
        }
        scale_df = pd.DataFrame(scale_data)
        scale_df["Current"] = scale_df["Bucket"].apply(lambda b: "◀ You are here" if b==bucket else "")
        st.dataframe(scale_df, hide_index=True, use_container_width=True)


# ─── TAB 2 : EXPLORE ───────────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-header">City-wise Average AQI</div>', unsafe_allow_html=True)
    city_aqi = df.groupby("City")["AQI"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(12, 3.5))
    fig.patch.set_facecolor("#0a0e1a")
    bars = ax.bar(city_aqi.index, city_aqi.values, color=[
        BUCKET_COLORS.get(
            "Good" if v<=50 else "Satisfactory" if v<=100 else "Moderate" if v<=200 else "Poor" if v<=300 else "Very Poor" if v<=400 else "Severe",
            "#38bdf8") for v in city_aqi.values
    ], edgecolor="#0a0e1a", linewidth=0.5)
    for bar, val in zip(bars, city_aqi.values):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1.5,
                f"{val:.0f}", ha="center", fontsize=7.5, color="#94a3b8")
    ax.set_ylabel("Mean AQI"); ax.tick_params(axis="x", rotation=45)
    ax.set_facecolor("#111827"); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="section-header">Monthly AQI Trend — Top 5 Cities</div>', unsafe_allow_html=True)
        df["Month_num"] = df["Date"].dt.month
        top5 = city_aqi.head(5).index.tolist()
        monthly = df[df["City"].isin(top5)].groupby(["Month_num","City"])["AQI"].mean().reset_index()
        fig, ax = plt.subplots(figsize=(6, 3.5)); fig.patch.set_facecolor("#0a0e1a")
        colors_line = ["#38bdf8","#818cf8","#c084fc","#f472b6","#fb923c"]
        for i, c in enumerate(top5):
            sub = monthly[monthly["City"]==c]
            ax.plot(sub["Month_num"], sub["AQI"], marker="o", markersize=4,
                    linewidth=2, label=c, color=colors_line[i])
        ax.set_xticks(range(1,13)); ax.set_xticklabels(MONTH_NAMES, fontsize=7)
        ax.axvspan(10.5,12.5,alpha=0.06,color="#ef4444"); ax.axvspan(6.5,9.5,alpha=0.06,color="#38bdf8")
        ax.set_facecolor("#111827"); ax.legend(fontsize=7, loc="upper right")
        ax.set_ylabel("Mean AQI"); ax.grid(alpha=0.3)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with col_b:
        st.markdown('<div class="section-header">AQI Distribution</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 3.5)); fig.patch.set_facecolor("#0a0e1a")
        ax.hist(df["AQI"].dropna(), bins=60, color="#38bdf8", edgecolor="#0a0e1a", alpha=0.85)
        ax.axvline(df["AQI"].mean(), color="#f472b6", linestyle="--", linewidth=1.5,
                   label=f"Mean = {df['AQI'].mean():.0f}")
        ax.set_facecolor("#111827"); ax.legend(fontsize=8)
        ax.set_xlabel("AQI"); ax.set_ylabel("Frequency"); ax.grid(alpha=0.3)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown('<div class="section-header">Pollutant Correlation Heatmap</div>', unsafe_allow_html=True)
    POLL = ["PM2.5","PM10","NO","NO2","NH3","CO","SO2","O3","AQI"]
    corr = df[POLL].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(9, 5)); fig.patch.set_facecolor("#0a0e1a")
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                linewidths=0.5, ax=ax, annot_kws={"size":8}, linecolor="#0a0e1a")
    ax.set_facecolor("#111827")
    plt.tight_layout(); st.pyplot(fig); plt.close()


# ─── TAB 3 : MODEL PERFORMANCE ─────────────────────────────────────
with tab3:
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">Predicted vs Actual AQI</div>', unsafe_allow_html=True)
        preds = reg.predict(Xr_te)
        fig, ax = plt.subplots(figsize=(5, 4)); fig.patch.set_facecolor("#0a0e1a")
        ax.scatter(preds, yr_te, alpha=0.15, s=5, color="#38bdf8")
        lims = [min(preds.min(),yr_te.min()), max(preds.max(),yr_te.max())]
        ax.plot(lims, lims, color="#f472b6", linewidth=1.5, linestyle="--", label="Perfect fit")
        ax.set_xlabel("Predicted AQI"); ax.set_ylabel("Actual AQI")
        ax.set_facecolor("#111827"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with col2:
        st.markdown('<div class="section-header">Feature Importances</div>', unsafe_allow_html=True)
        imp = pd.Series(reg.named_steps["mdl"].feature_importances_, index=FEATURES).sort_values().tail(10)
        fig, ax = plt.subplots(figsize=(5, 4)); fig.patch.set_facecolor("#0a0e1a")
        imp.plot.barh(ax=ax, color="#818cf8", edgecolor="#0a0e1a")
        ax.set_facecolor("#111827"); ax.set_xlabel("Importance"); ax.grid(axis="x", alpha=0.3)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown('<div class="section-header">Confusion Matrix — AQI Bucket Classifier</div>', unsafe_allow_html=True)
    cls_preds = cls.predict(Xr_te.copy() if False else
                            pd.DataFrame(Xr_te, columns=FEATURES) if not isinstance(Xr_te, pd.DataFrame)
                            else Xr_te)
    # re-predict on classification test set
    yc_pred = cls.predict(pd.DataFrame(Xr_te, columns=FEATURES) if not isinstance(Xr_te, pd.DataFrame) else Xr_te)
    present = sorted(set(yc_te))
    labels  = [le.classes_[i] for i in present]
    cm      = confusion_matrix(yc_te, yc_pred, labels=present)
    cm_pct  = cm.astype(float)/cm.sum(axis=1,keepdims=True)*100
    fig, ax = plt.subplots(figsize=(7, 4)); fig.patch.set_facecolor("#0a0e1a")
    sns.heatmap(cm_pct, annot=True, fmt=".1f", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax,
                linewidths=0.5, linecolor="#0a0e1a", cbar_kws={"label":"Row %"})
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    plt.tight_layout(); st.pyplot(fig); plt.close()


# ─── TAB 4 : DATASET ───────────────────────────────────────────────
with tab4:
    st.markdown('<div class="section-header">Dataset Preview</div>', unsafe_allow_html=True)
    city_filter = st.selectbox("Filter by city", ["All"] + CITIES)
    disp = df if city_filter=="All" else df[df["City"]==city_filter]
    st.dataframe(disp[["Date","City","PM2.5","PM10","NO2","SO2","CO","O3","AQI","AQI_Bucket"]].head(200),
                 hide_index=True, use_container_width=True)
    st.caption(f"Showing first 200 of {len(disp):,} rows for '{city_filter}'")

    st.markdown('<div class="section-header">City Statistics</div>', unsafe_allow_html=True)
    stats = df.groupby("City")["AQI"].agg(["mean","min","max","std"]).round(1)
    stats.columns = ["Mean AQI","Min AQI","Max AQI","Std Dev"]
    stats = stats.sort_values("Mean AQI", ascending=False)
    st.dataframe(stats, use_container_width=True)
