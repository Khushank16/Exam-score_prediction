"""
Exam Score Predictor — Streamlit app
Run:  streamlit run app.py

Keep these files in the SAME folder as app.py:
    best_xgb_model.pkl   (or best_xgb_model.json)
    label_encoders.pkl         (any name starting with "label_encoder" works)
    Exam_Score_Prediction.csv
"""

from __future__ import annotations

import io
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

# `use_container_width` was replaced by `width="stretch"` in newer Streamlit; support both.
_v = tuple(int(x) for x in st.__version__.split(".")[:2])
STRETCH = {"width": "stretch"} if _v >= (1, 50) else {"use_container_width": True}

# ──────────────────────────────────────────────────────────────────────────────
# Page + design tokens
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Exam Score Predictor",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="collapsed",
)

INK = "#F3EFF8"      # main text (light, on dark)
PAPER = "#0B0910"    # page background (near black)
PANEL = "#17141F"    # cards / panels
COBALT = "#8B5CF6"   # main accent (violet)
MARKER = "#FFB997"   # highlighter peach
MINT = "#3DDC97"
CORAL = "#FF7A59"
MUTED = "#A59BB8"
LINE = "#2A2536"
DIM = "#4A3F73"      # unselected bars

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

html, body, [class*="css"], .stApp {{
    font-family: 'IBM Plex Sans', system-ui, sans-serif;
    color: {INK};
}}
.stApp {{ background: {PAPER}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
#MainMenu, footer {{ visibility: hidden; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1240px; }}

h1, h2, h3, h4 {{ font-family: 'Bricolage Grotesque', sans-serif; color: {INK}; letter-spacing: -0.02em; }}

/* hero */
.hero {{ display:flex; justify-content:space-between; align-items:flex-end; gap:2rem; margin-bottom:1.6rem; }}
.hero h1 {{ font-size: clamp(2.2rem, 4.6vw, 3.6rem); line-height:1.02; margin:0; font-weight:800; }}
.hero p {{ color:{MUTED}; max-width: 34rem; margin:.7rem 0 0; font-size:1.02rem; line-height:1.5; }}
.hero .meta {{ text-align:right; color:{MUTED}; font-size:.85rem; line-height:1.6; white-space:nowrap; }}
.hero .meta b {{ color:{INK}; font-family:'Bricolage Grotesque',sans-serif; font-size:1.25rem; }}
@media (max-width: 820px) {{ .hero {{ flex-direction:column; align-items:flex-start; }} .hero .meta {{ text-align:left; }} }}

/* panels */
.panel {{ background:{PANEL}; border:1px solid {LINE}; border-radius:18px; padding:1.4rem 1.5rem; }}
.panel-title {{ font-family:'Bricolage Grotesque',sans-serif; font-weight:700; font-size:1.15rem; margin:0 0 .2rem; }}
.panel-sub {{ color:{MUTED}; font-size:.9rem; margin:0 0 1rem; }}

/* score card */
.score-wrap {{ text-align:center; margin-top:-.5rem; }}
.score-num {{ font-family:'Bricolage Grotesque',sans-serif; font-weight:800; font-size:5.2rem; line-height:1; letter-spacing:-0.04em; }}
.score-num span {{ text-decoration: underline; text-decoration-color:{MARKER}; text-decoration-thickness:7px; text-underline-offset:8px; }}
.score-of {{ color:{MUTED}; font-size:1rem; margin-top:.2rem; }}
.chips {{ display:flex; flex-wrap:wrap; gap:.5rem; justify-content:center; margin-top:1rem; }}
.chip {{ border:1px solid {LINE}; background:{PAPER}; border-radius:999px; padding:.35rem .8rem; font-size:.86rem; }}
.chip b {{ font-weight:600; }}
.grade {{ display:inline-block; font-family:'Bricolage Grotesque',sans-serif; font-weight:800; font-size:1.05rem;
         background:{INK}; color:{PAPER}; border-radius:10px; padding:.15rem .7rem; margin-right:.4rem; }}

/* lever rows */
.lever {{ display:flex; justify-content:space-between; align-items:center; gap:1rem; padding:.85rem 0; border-bottom:1px solid {LINE}; }}
.lever:last-child {{ border-bottom:none; }}
.lever .what {{ font-weight:600; }}
.lever .how {{ color:{MUTED}; font-size:.88rem; }}
.delta {{ font-family:'Bricolage Grotesque',sans-serif; font-weight:800; font-size:1.35rem; white-space:nowrap; }}
.delta.up {{ color:{MINT}; }} .delta.down {{ color:{CORAL}; }} .delta.flat {{ color:{MUTED}; }}

.note {{ color:{MUTED}; font-size:.84rem; line-height:1.5; }}

/* widgets */
label, [data-testid="stWidgetLabel"] p {{ font-weight:600 !important; color:{INK} !important; }}
div[data-baseweb="slider"] [role="slider"] {{ background:{COBALT}; border-color:{COBALT}; box-shadow:none; }}
.stSlider [data-testid="stTickBarMin"], .stSlider [data-testid="stTickBarMax"] {{ color:{MUTED}; }}
.stButton > button, .stDownloadButton > button {{
    background:{COBALT}; color:#FFFFFF; border:none; border-radius:12px; padding:.6rem 1.2rem; font-weight:600;
    transition: transform .12s ease, background .12s ease;
}}
.stButton > button p, .stDownloadButton > button p {{ color:inherit !important; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ background:{MARKER}; color:{PAPER}; transform:translateY(-1px); }}
.stButton > button:disabled {{ opacity:.45; transform:none; }}
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible {{ outline:3px solid {MARKER}; outline-offset:2px; }}
button[data-baseweb="tab"] {{ font-family:'Bricolage Grotesque',sans-serif; font-weight:700; font-size:1.02rem; }}
div[data-baseweb="tab-highlight"] {{ background:{COBALT} !important; }}
[data-testid="stMetric"] {{ background:{PANEL}; border:1px solid {LINE}; border-radius:14px; padding:.9rem 1rem; }}
[data-testid="stMetricValue"] {{ font-family:'Bricolage Grotesque',sans-serif; font-weight:800; }}
[data-testid="stDataFrame"] {{ border:1px solid {LINE}; border-radius:12px; overflow:hidden; }}
@media (prefers-reduced-motion: reduce) {{ * {{ transition:none !important; animation:none !important; }} }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# Loading model, encoders, data
# ──────────────────────────────────────────────────────────────────────────────
APP_DIR = Path(__file__).resolve().parent


def _find(patterns: list[str]) -> Path:
    for pat in patterns:
        hits = sorted(APP_DIR.glob(pat))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"Could not find any of {patterns} next to app.py ({APP_DIR}).")


@st.cache_resource(show_spinner="Loading model…")
def load_artifacts():
    enc_path = _find(["label_encoders.pkl", "label_encoder*.pkl", "label_encoders*.pkl"])
    with open(enc_path, "rb") as f:
        encoders = pickle.load(f)

    model = None
    pkl_error = None
    # 1) the pickle you trained (can fail if your xgboost version differs from the one that saved it)
    try:
        model_path = _find(["best_xgb_model.pkl", "best_xgb_model*.pkl"])
        with open(model_path, "rb") as f:
            model = pickle.load(f)
    except Exception as e:  # noqa: BLE001
        pkl_error = e
    # 2) portable fallback: best_xgb_model.json (version-independent format)
    if model is None:
        try:
            from xgboost import XGBRegressor

            model = XGBRegressor()
            model.load_model(str(_find(["best_xgb_model.json"])))
        except FileNotFoundError:
            raise RuntimeError(
                f"The model pickle could not be loaded ({pkl_error}) and best_xgb_model.json was not found next to app.py."
            ) from pkl_error
    return model, encoders


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame | None:
    try:
        return pd.read_csv(_find(["Exam_Score_Prediction.csv", "Exam_Score_Prediction*.csv"]))
    except FileNotFoundError:
        return None


try:
    MODEL, ENCODERS = load_artifacts()
except (FileNotFoundError, RuntimeError) as e:
    st.error(f"{e}\n\nPut the model .pkl, the label-encoder .pkl and the CSV in the same folder as app.py.")
    st.stop()

DATA = load_data()
FEATURES: list[str] = list(MODEL.feature_names_in_)  # exactly what the model was trained on
NUMERIC = [f for f in FEATURES if f not in ENCODERS]
CATEGORICAL = [f for f in FEATURES if f in ENCODERS]

LABELS = {
    "study_hours": "Study hours per day",
    "class_attendance": "Class attendance (%)",
    "sleep_hours": "Sleep hours per night",
    "sleep_quality": "Sleep quality",
    "study_method": "Study method",
    "facility_rating": "Campus facilities",
}
# natural order for ordinal options; anything else keeps the encoder's order
ORDER = {
    "sleep_quality": ["poor", "average", "good"],
    "facility_rating": ["low", "medium", "high"],
}


def options_for(col: str) -> list[str]:
    classes = [str(c) for c in ENCODERS[col].classes_]
    pref = ORDER.get(col)
    return [c for c in pref if c in classes] if pref else classes


def nice(v: str) -> str:
    return v.replace("-", " ").title() if v not in ("bca", "bba", "ba") else v.upper()


# numeric ranges seen in training data (fallbacks if CSV is missing)
RANGES = {
    "study_hours": (0.0, 8.0, 0.1),
    "class_attendance": (40.0, 100.0, 0.5),
    "sleep_hours": (4.0, 10.0, 0.1),
}
if DATA is not None:
    for c in NUMERIC:
        if c in DATA:
            RANGES[c] = (float(np.floor(DATA[c].min())), float(np.ceil(DATA[c].max())), RANGES.get(c, (0, 0, 0.1))[2])


# ──────────────────────────────────────────────────────────────────────────────
# Prediction helpers
# ──────────────────────────────────────────────────────────────────────────────
def encode(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURES].copy()
    for c in CATEGORICAL:
        X[c] = ENCODERS[c].transform(X[c].astype(str).str.strip().str.lower())
    return X


def predict(df: pd.DataFrame) -> np.ndarray:
    return np.clip(MODEL.predict(encode(df)), 0, 100)


def predict_one(profile: dict) -> float:
    return float(predict(pd.DataFrame([profile]))[0])


@st.cache_data(show_spinner=False)
def model_error() -> tuple[float, float] | None:
    """MAE and R² of the model on the provided CSV (it's the data it was built from, so treat as optimistic)."""
    if DATA is None or "exam_score" not in DATA:
        return None
    d = DATA.copy()
    for c in CATEGORICAL:
        d[c] = d[c].astype(str).str.strip().str.lower()
    pred = predict(d)
    y = d["exam_score"].to_numpy()
    mae = float(np.mean(np.abs(pred - y)))
    r2 = float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
    return mae, r2


def grade(score: float) -> tuple[str, str, str]:
    if score >= 90:
        return "A+", "Outstanding", MINT
    if score >= 80:
        return "A", "Excellent", MINT
    if score >= 70:
        return "B", "Good", COBALT
    if score >= 60:
        return "C", "Fair", COBALT
    if score >= 50:
        return "D", "Borderline", "#F2B84B"
    return "F", "At risk", CORAL


def plot_layout(fig: go.Figure, height: int = 300, **kw) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, sans-serif", color=INK, size=12),
        hoverlabel=dict(bgcolor=PANEL, bordercolor=LINE, font=dict(color=INK)),
        **kw,
    )
    fig.update_xaxes(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE)
    fig.update_yaxes(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE)
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# Session state
# ──────────────────────────────────────────────────────────────────────────────
st.session_state.setdefault("scenarios", [])

# ──────────────────────────────────────────────────────────────────────────────
# Hero
# ──────────────────────────────────────────────────────────────────────────────
err = model_error()
meta_html = ""
if err:
    meta_html = (
        f'<div class="meta">Typical error<br><b>± {err[0]:.1f} points</b><br>'
        f'R² {err[1]:.2f} on {len(DATA):,} students</div>'
    )

st.markdown(
    f"""
<div class="hero">
  <div>
    <h1>What will you score?</h1>
    <p>Describe a student's habits and environment. An XGBoost model trained on {len(DATA) if DATA is not None else 'thousands of'} real
    records estimates the exam score, then shows which habit moves it the most.</p>
  </div>
  {meta_html}
</div>
""",
    unsafe_allow_html=True,
)

# ──────────────────────────────────────────────────────────────────────────────
# Inputs  |  Result
# ──────────────────────────────────────────────────────────────────────────────
left, right = st.columns([1.05, 1], gap="large")


def pick(label: str, options: list[str], key: str, default: str):
    """Segmented control when available (Streamlit ≥1.40), radio otherwise."""
    fmt = nice
    if hasattr(st, "segmented_control"):
        val = st.segmented_control(label, options, default=default, format_func=fmt, key=key)
        return val or default
    return st.radio(label, options, index=options.index(default), format_func=fmt, horizontal=True, key=key)


with left:
    st.markdown('<div class="panel"><div class="panel-title">Student profile</div>'
                '<div class="panel-sub">Every field below is an input the model actually uses.</div>', unsafe_allow_html=True)

    profile: dict = {}
    lo, hi, step = RANGES["study_hours"]
    profile["study_hours"] = st.slider(LABELS["study_hours"], lo, hi, 4.0, step, key="study_hours")
    lo, hi, step = RANGES["class_attendance"]
    profile["class_attendance"] = st.slider(LABELS["class_attendance"], lo, hi, 70.0, step, key="class_attendance")
    lo, hi, step = RANGES["sleep_hours"]
    profile["sleep_hours"] = st.slider(LABELS["sleep_hours"], lo, hi, 7.0, step, key="sleep_hours")

    c1, c2 = st.columns(2)
    with c1:
        profile["sleep_quality"] = pick(LABELS["sleep_quality"], options_for("sleep_quality"), "sleep_quality", "average")
    with c2:
        profile["facility_rating"] = pick(LABELS["facility_rating"], options_for("facility_rating"), "facility_rating", "medium")
    profile["study_method"] = pick(LABELS["study_method"], options_for("study_method"), "study_method", options_for("study_method")[0])
    st.markdown("</div>", unsafe_allow_html=True)

score = predict_one(profile)
g_letter, g_label, g_color = grade(score)
mae = err[0] if err else 7.7
band_lo, band_hi = max(0.0, score - mae), min(100.0, score + mae)
pct = float((DATA["exam_score"] < score).mean() * 100) if DATA is not None else None

with right:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    gauge = go.Figure(
        go.Indicator(
            mode="gauge",
            value=score,
            gauge=dict(
                axis=dict(range=[0, 100], tickvals=[0, 50, 60, 70, 80, 90, 100], tickcolor=MUTED, tickfont=dict(size=11)),
                bar=dict(color=INK, thickness=0.22),
                bgcolor="rgba(0,0,0,0)",
                borderwidth=0,
                steps=[
                    dict(range=[0, 50], color="#4A2A26"),
                    dict(range=[50, 70], color="#2F2748"),
                    dict(range=[70, 100], color="#1E3D31"),
                ],
                threshold=dict(line=dict(color=COBALT, width=4), thickness=0.85, value=score),
            ),
            domain=dict(x=[0, 1], y=[0, 1]),
        )
    )
    plot_layout(gauge, height=230)
    gauge.update_layout(margin=dict(l=20, r=20, t=10, b=0))
    st.plotly_chart(gauge, **STRETCH, config={"displayModeBar": False})

    st.markdown(
        f"""
<div class="score-wrap">
  <div class="score-num"><span>{score:.1f}</span></div>
  <div class="score-of">predicted score out of 100</div>
  <div class="chips">
    <div class="chip"><span class="grade" style="background:{g_color};color:{PAPER}">{g_letter}</span><b>{g_label}</b></div>
    <div class="chip">Likely range <b>{band_lo:.0f}–{band_hi:.0f}</b></div>
    {f'<div class="chip">Ahead of <b>{pct:.0f}%</b> of students</div>' if pct is not None else ''}
  </div>
</div>
""",
        unsafe_allow_html=True,
    )
    st.write("")
    b1, b2 = st.columns([1, 1])
    with b1:
        if st.button("Save to Scenarios", **STRETCH):
            st.session_state.scenarios.append(
                {"Name": f"Scenario {len(st.session_state.scenarios) + 1}", **profile, "Predicted score": round(score, 1)}
            )
            st.toast("Saved. Open the Scenarios tab to compare.", icon="✅")
    with b2:
        if st.button("Clear Scenarios", **STRETCH, disabled=not st.session_state.scenarios):
            st.session_state.scenarios = []
            st.rerun()
    st.markdown(
        f'<p class="note" style="margin-top:.8rem">The range is the model\'s average miss (± {mae:.1f} points). '
        "Individual students can land outside it.</p></div>",
        unsafe_allow_html=True,
    )

st.write("")

# ──────────────────────────────────────────────────────────────────────────────
# Tabs
# ──────────────────────────────────────────────────────────────────────────────
tab_levers, tab_explore, tab_peers, tab_scen, tab_batch = st.tabs(
    ["Biggest levers", "Explore", "Compare to peers", "Scenarios", "Batch predict"]
)

# ---- Biggest levers ---------------------------------------------------------
with tab_levers:
    st.markdown("#### What would raise this score the most?")
    st.markdown(
        '<p class="note">For each input, the app tries every realistic alternative while keeping the other five fixed, '
        "and reports the best one. These are patterns the model learned, not guaranteed cause-and-effect.</p>",
        unsafe_allow_html=True,
    )

    rows = []
    # numeric levers: scan the observed range
    for col in NUMERIC:
        lo, hi, step = RANGES[col]
        grid = np.round(np.arange(lo, hi + step / 2, step), 2)
        trial = pd.DataFrame([profile] * len(grid))
        trial[col] = grid
        preds = predict(trial)
        best = int(np.argmax(preds))
        rows.append((col, float(grid[best]), float(preds[best]) - score, float(profile[col])))
    # categorical levers: try each option
    for col in CATEGORICAL:
        opts = options_for(col)
        trial = pd.DataFrame([profile] * len(opts))
        trial[col] = opts
        preds = predict(trial)
        best = int(np.argmax(preds))
        rows.append((col, opts[best], float(preds[best]) - score, profile[col]))

    rows.sort(key=lambda r: r[2], reverse=True)

    def describe(col: str, best, current) -> str:
        if col in NUMERIC:
            unit = "%" if col == "class_attendance" else " h"
            if abs(best - current) < 1e-9:
                return "You're already at the model's best value for this input."
            return f"Move from {current:g}{unit} to {best:g}{unit}"
        if best == current:
            return "You're already on the model's best option."
        return f"Switch from {nice(str(current))} to {nice(str(best))}"

    html = '<div class="panel">'
    for col, best, delta, current in rows:
        cls = "up" if delta > 0.05 else ("down" if delta < -0.05 else "flat")
        sign = "+" if delta > 0.05 else ""
        shown = f"{sign}{delta:.1f}" if cls != "flat" else "0.0"
        html += (
            f'<div class="lever"><div><div class="what">{LABELS[col]}</div>'
            f'<div class="how">{describe(col, best, current)}</div></div>'
            f'<div class="delta {cls}">{shown}</div></div>'
        )
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)

    imp = pd.Series(MODEL.feature_importances_, index=FEATURES).sort_values()
    fig = go.Figure(
        go.Bar(
            x=imp.values * 100,
            y=[LABELS[i] for i in imp.index],
            orientation="h",
            marker_color=[COBALT if i == imp.index[-1] else DIM for i in imp.index],
            hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
        )
    )
    plot_layout(fig, height=290, title=dict(text="How much the model relies on each input (all students)", x=0, font=dict(size=14)))
    fig.update_xaxes(title="Share of model importance (%)")
    st.plotly_chart(fig, **STRETCH, config={"displayModeBar": False})

# ---- Explore ----------------------------------------------------------------
with tab_explore:
    st.markdown("#### How the score responds to each input")
    st.markdown('<p class="note">One input changes at a time. Everything else stays at your current profile. The dot is you.</p>',
                unsafe_allow_html=True)

    cols = st.columns(len(NUMERIC))
    for ui, col in zip(cols, NUMERIC):
        lo, hi, step = RANGES[col]
        grid = np.linspace(lo, hi, 60)
        trial = pd.DataFrame([profile] * len(grid))
        trial[col] = grid
        ys = predict(trial)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=grid, y=ys, mode="lines", line=dict(color=COBALT, width=3),
                                 hovertemplate=f"{LABELS[col]}: %{{x:.1f}}<br>Score: %{{y:.1f}}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[profile[col]], y=[score], mode="markers",
                                 marker=dict(size=13, color=MARKER, line=dict(color=INK, width=2)), hoverinfo="skip"))
        plot_layout(fig, height=260, showlegend=False, title=dict(text=LABELS[col], x=0, font=dict(size=14)))
        fig.update_yaxes(title="Predicted score" if col == NUMERIC[0] else None)
        ui.plotly_chart(fig, **STRETCH, config={"displayModeBar": False})

    cols = st.columns(len(CATEGORICAL))
    for ui, col in zip(cols, CATEGORICAL):
        opts = options_for(col)
        trial = pd.DataFrame([profile] * len(opts))
        trial[col] = opts
        ys = predict(trial)
        fig = go.Figure(
            go.Bar(
                x=[nice(o) for o in opts],
                y=ys,
                marker_color=[COBALT if o == profile[col] else DIM for o in opts],
                text=[f"{v:.1f}" for v in ys],
                textposition="outside",
                hovertemplate="%{x}: %{y:.1f}<extra></extra>",
            )
        )
        plot_layout(fig, height=280, showlegend=False, title=dict(text=LABELS[col], x=0, font=dict(size=14)))
        fig.update_yaxes(range=[max(0, ys.min() - 8), min(105, ys.max() + 6)], title="Predicted score" if col == CATEGORICAL[0] else None)
        ui.plotly_chart(fig, **STRETCH, config={"displayModeBar": False})

# ---- Compare to peers -------------------------------------------------------
with tab_peers:
    if DATA is None:
        st.info("Put Exam_Score_Prediction.csv next to app.py to unlock this tab.")
    else:
        st.markdown("#### Where this prediction sits among real students")
        m1, m2, m3 = st.columns(3)
        m1.metric("Your predicted score", f"{score:.1f}")
        m2.metric("Average student", f"{DATA['exam_score'].mean():.1f}", f"{score - DATA['exam_score'].mean():+.1f} vs average")
        peers = DATA[
            (DATA["study_method"].str.lower() == str(profile["study_method"]).lower())
            & (DATA["study_hours"].between(profile["study_hours"] - 1, profile["study_hours"] + 1))
        ]
        if len(peers) >= 20:
            m3.metric(f"Similar students ({len(peers):,})", f"{peers['exam_score'].mean():.1f}",
                      f"{score - peers['exam_score'].mean():+.1f} vs this group")
        else:
            m3.metric("Similar students", "Too few")

        fig = go.Figure()
        fig.add_trace(go.Histogram(x=DATA["exam_score"], nbinsx=40, marker_color=DIM, name="All students",
                                   hovertemplate="Score %{x}<br>%{y} students<extra></extra>"))
        fig.add_vline(x=score, line=dict(color=INK, width=3), annotation_text=f"You: {score:.1f}",
                      annotation_position="top", annotation_font=dict(color=INK, size=13))
        fig.add_vrect(x0=band_lo, x1=band_hi, fillcolor=MARKER, opacity=0.35, line_width=0)
        plot_layout(fig, height=340, showlegend=False, bargap=0.04)
        fig.update_xaxes(title="Exam score")
        fig.update_yaxes(title="Students")
        st.plotly_chart(fig, **STRETCH, config={"displayModeBar": False})

        by_method = DATA.groupby(DATA["study_method"].str.lower())["exam_score"].mean().sort_values()
        fig2 = go.Figure(
            go.Bar(
                x=by_method.values,
                y=[nice(i) for i in by_method.index],
                orientation="h",
                marker_color=[COBALT if i == str(profile["study_method"]).lower() else DIM for i in by_method.index],
                text=[f"{v:.1f}" for v in by_method.values],
                textposition="outside",
            )
        )
        plot_layout(fig2, height=280, title=dict(text="Average actual score by study method", x=0, font=dict(size=14)))
        fig2.update_xaxes(range=[0, 100])
        st.plotly_chart(fig2, **STRETCH, config={"displayModeBar": False})

# ---- Scenarios --------------------------------------------------------------
with tab_scen:
    st.markdown("#### Compare what-ifs side by side")
    if not st.session_state.scenarios:
        st.info("Set up a profile above, press **Save to Scenarios**, change a few inputs, and save again.")
    else:
        sdf = pd.DataFrame(st.session_state.scenarios)
        fig = go.Figure(
            go.Bar(
                x=sdf["Name"],
                y=sdf["Predicted score"],
                marker_color=COBALT,
                text=sdf["Predicted score"],
                textposition="outside",
            )
        )
        plot_layout(fig, height=320, showlegend=False)
        fig.update_yaxes(range=[0, 105], title="Predicted score")
        st.plotly_chart(fig, **STRETCH, config={"displayModeBar": False})
        st.dataframe(sdf, **STRETCH, hide_index=True)
        st.download_button("Download scenarios (CSV)", sdf.to_csv(index=False).encode(), "scenarios.csv", "text/csv")

# ---- Batch ------------------------------------------------------------------
with tab_batch:
    st.markdown("#### Predict for many students at once")
    st.markdown(
        f'<p class="note">Upload a CSV with these columns: <b>{", ".join(FEATURES)}</b>. '
        "Extra columns are kept and ignored by the model.</p>",
        unsafe_allow_html=True,
    )
    template = pd.DataFrame(
        [
            {"study_hours": 4.0, "class_attendance": 75.0, "sleep_hours": 7.0, "sleep_quality": "average",
             "study_method": options_for("study_method")[0], "facility_rating": "medium"},
        ]
    )[FEATURES]
    st.download_button("Download CSV template", template.to_csv(index=False).encode(), "template.csv", "text/csv")

    up = st.file_uploader("Drop a CSV here", type=["csv"])
    if up is not None:
        try:
            batch = pd.read_csv(up)
            missing = [c for c in FEATURES if c not in batch.columns]
            if missing:
                st.error(f"Missing columns: {', '.join(missing)}. Add them and upload again.")
            else:
                for c in CATEGORICAL:
                    bad = sorted(set(batch[c].astype(str).str.strip().str.lower()) - set(map(str, ENCODERS[c].classes_)))
                    if bad:
                        raise ValueError(f"Column '{c}' has values the model doesn't know: {bad}. "
                                         f"Allowed: {list(map(str, ENCODERS[c].classes_))}")
                out = batch.copy()
                out["predicted_exam_score"] = np.round(predict(batch), 1)
                k1, k2, k3 = st.columns(3)
                k1.metric("Students", f"{len(out):,}")
                k2.metric("Average predicted", f"{out['predicted_exam_score'].mean():.1f}")
                k3.metric("Below 50 (at risk)", f"{(out['predicted_exam_score'] < 50).sum():,}")
                st.dataframe(out, **STRETCH, hide_index=True)
                buf = io.StringIO()
                out.to_csv(buf, index=False)
                st.download_button("Download predictions (CSV)", buf.getvalue().encode(), "predictions.csv", "text/csv")
        except Exception as e:  # noqa: BLE001
            st.error(f"Couldn't process that file. {e}")

# ──────────────────────────────────────────────────────────────────────────────
# Footer — honest scope statement
# ──────────────────────────────────────────────────────────────────────────────
st.markdown(
    f'<p class="note" style="margin-top:2.5rem">The model uses {len(FEATURES)} inputs: '
    f'{", ".join(LABELS[f].lower() for f in FEATURES)}. Age, gender, course, internet access and exam difficulty were left out when it was trained. '
    "Predictions are statistical estimates for planning, not a guarantee of any individual result.</p>",
    unsafe_allow_html=True,
)