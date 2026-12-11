"""
E-commerce Customer Intelligence
Streamlit dashboard: business overview, customer segmentation,
repeat-purchase prediction and product / demand insights.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import re
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ============================================================
# 1. PAGE CONFIG (must be the first Streamlit call)
# ============================================================

st.set_page_config(
    page_title="E-commerce Customer Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# 2. PATHS: tolerant lookup so folder layout mistakes don't crash the app
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
SEARCH_ROOTS = [BASE_DIR, BASE_DIR.parent, BASE_DIR.parent.parent]
DATA_SUBDIRS = ["processed", "data/processed", "data", ""]
OUTPUT_SUBDIRS = ["outputs", "output", ""]
MODEL_SUBDIRS = ["models", "model", ""]


def find_file(filename: str, subdirs: list[str]) -> Path | None:
    for root in SEARCH_ROOTS:
        for sub in subdirs:
            candidate = root / sub / filename
            if candidate.is_file():
                return candidate
    return None


# ============================================================
# 3. STREAMLIT VERSION COMPATIBILITY
#    `use_container_width` was replaced by `width="stretch"`.
# ============================================================

_ver = [int(x) for x in re.findall(r"\d+", st.__version__)[:2]]
STRETCH = {"width": "stretch"} if _ver >= [1, 50] else {"use_container_width": True}

# ============================================================
# 4. THEMES (three professional dashboard looks)
# ============================================================

THEMES = {
    "Liquid Glass (Light)": dict(
        bg=(
            "radial-gradient(ellipse at 8% 0%, rgba(191,219,254,.34), transparent 34%),"
            "radial-gradient(ellipse at 92% 8%, rgba(221,214,254,.26), transparent 30%),"
            "linear-gradient(145deg,#F8FAFD 0%,#F3F6FB 48%,#F8FAFD 100%)"
        ),
        card="rgba(255,255,255,.80)", border="rgba(255,255,255,.95)",
        sidebar="rgba(255,255,255,.76)", text="#101B2E", muted="#34435A",
        accent="#0A74F0", accent2="#2992FF", shadow="0 8px 26px rgba(37,55,86,.06)",
        plotly="plotly_white", dark=False, glass=True,
        colors=["#0A74F0", "#7C6CF0", "#14B8A6", "#F59E0B", "#EF4444",
                "#64748B", "#EC4899", "#22C55E", "#06B6D4", "#A855F7"],
    ),
    "Corporate Slate": dict(
        bg="#F1F4F9", card="#FFFFFF", border="#DCE3ED", sidebar="#FFFFFF",
        text="#0B1F38", muted="#3A4B63", accent="#0F4C81", accent2="#1B6BB5",
        shadow="0 2px 10px rgba(15,39,66,.07)", plotly="plotly_white", dark=False,
        colors=["#0F4C81", "#2E86C1", "#F39C12", "#16A085", "#C0392B",
                "#7F8C8D", "#8E44AD", "#27AE60", "#D35400", "#34495E"],
    ),
    "Executive Dark": dict(
        bg="linear-gradient(145deg,#0B1220 0%,#111B2E 100%)",
        card="rgba(22,32,52,.88)", border="rgba(255,255,255,.08)", sidebar="#0D1526",
        text="#E8EEF8", muted="#B8C4D8", accent="#3B82F6", accent2="#60A5FA",
        shadow="0 8px 28px rgba(0,0,0,.35)", plotly="plotly_dark", dark=True,
        colors=["#3B82F6", "#A78BFA", "#2DD4BF", "#FBBF24", "#F87171",
                "#94A3B8", "#F472B6", "#4ADE80", "#22D3EE", "#C084FC"],
    ),
}

PAGES = [
    "Business Overview",
    "Customer Segmentation",
    "Repeat Purchase Prediction",
    "Product & Inventory Insights",
    "Methodology & Notes",
]

# Sidebar is built first because the chosen theme drives the CSS and charts.
st.sidebar.title("E-commerce Analytics")
theme_name = st.sidebar.selectbox("Dashboard theme", list(THEMES), index=0)
T = THEMES[theme_name]
page = st.sidebar.radio("NAVIGATION", PAGES)


def inject_css(t: dict) -> None:
    variables = (
        f":root{{--bg:{t['bg']};--card:{t['card']};--border:{t['border']};"
        f"--sidebar:{t['sidebar']};--text:{t['text']};--muted:{t['muted']};"
        f"--accent:{t['accent']};--accent2:{t['accent2']};--shadow:{t['shadow']};}}"
    )
    dark_fix = (
        '[data-testid="stDataFrame"]{filter:invert(.92) hue-rotate(180deg);}'
        if t["dark"] else ""
    )
    glass = GLASS_CSS if t.get("glass") else ""
    st.markdown(f"<style>{variables}{dark_fix}{STATIC_CSS}{glass}</style>", unsafe_allow_html=True)


STATIC_CSS = """
html, body, .stApp { font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text","Segoe UI",Roboto,sans-serif;
    -webkit-font-smoothing:antialiased; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background:var(--bg) !important; }
[data-testid="stHeader"] { background:transparent !important; }
.block-container { max-width:1500px; padding-top:2rem; padding-bottom:3rem; }

[data-testid="stSidebar"] { background:var(--sidebar) !important; border-right:1px solid var(--border);
    backdrop-filter:blur(24px) saturate(160%); -webkit-backdrop-filter:blur(24px) saturate(160%); }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] p, [data-testid="stSidebar"] label { color:var(--text) !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background:color-mix(in srgb, var(--accent) 12%, transparent); border-radius:12px; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background:color-mix(in srgb, var(--accent) 7%, transparent); border-radius:12px; }

h1 { color:var(--text) !important; font-weight:720 !important; letter-spacing:-1px !important; }
h2, h3 { color:var(--text) !important; letter-spacing:-.3px !important; }
.stApp p, .stApp li, .stApp label, .stMarkdown { color:var(--muted); line-height:1.6; }
[data-testid="stWidgetLabel"] p, .stApp label p { color:var(--text) !important; font-weight:600 !important; }
[data-testid="stMetricLabel"] p { font-weight:650 !important; }
.stApp strong, .stApp b { color:var(--text); }
[data-testid="stCaptionContainer"] { color:var(--muted) !important; }
hr { border-color:var(--border) !important; }

[data-testid="stMetric"] { background:var(--card) !important; border:1px solid var(--border) !important;
    border-radius:18px !important; padding:18px 20px !important; box-shadow:var(--shadow);
    transition:transform .2s ease, box-shadow .2s ease; }
[data-testid="stMetric"]:hover { transform:translateY(-3px); }
[data-testid="stMetricLabel"] p { color:var(--muted) !important; font-weight:600; }
[data-testid="stMetricValue"] { color:var(--text) !important; font-weight:720 !important; letter-spacing:-.6px; }

.stButton button, .stDownloadButton button, .stFormSubmitButton button {
    background:linear-gradient(180deg,var(--accent2),var(--accent)) !important; color:#fff !important;
    border:none !important; border-radius:12px !important; font-weight:620 !important; min-height:42px;
    box-shadow:0 3px 10px rgba(0,0,0,.14); transition:transform .18s ease, filter .18s ease; }
.stButton button *, .stDownloadButton button *, .stFormSubmitButton button * { color:#fff !important; }
.stButton button:hover, .stDownloadButton button:hover, .stFormSubmitButton button:hover {
    transform:translateY(-2px); filter:brightness(1.07); }
.stButton button:active, .stDownloadButton button:active, .stFormSubmitButton button:active {
    transform:scale(.975); }

.stTextInput input, .stNumberInput input, .stDateInput input, .stTextArea textarea {
    background:var(--card) !important; color:var(--text) !important;
    border:1px solid var(--border) !important; border-radius:12px !important; }
[data-baseweb="select"] > div { background:var(--card) !important; border-color:var(--border) !important;
    border-radius:12px !important; }

[data-testid="stForm"], [data-testid="stExpander"], [data-testid="stAlert"] {
    background:var(--card) !important; border:1px solid var(--border) !important;
    border-radius:16px !important; box-shadow:var(--shadow); }
[data-testid="stForm"] { padding:22px !important; }
[data-testid="stDataFrame"] { border:1px solid var(--border); border-radius:14px; overflow:hidden; }
[data-testid="stPlotlyChart"] { background:var(--card); border:1px solid var(--border);
    border-radius:16px; padding:8px; box-shadow:var(--shadow); }
button[data-baseweb="tab"][aria-selected="true"] { color:var(--accent) !important; }

.insight { background:var(--card); border:1px solid var(--border); border-left:4px solid var(--accent);
    border-radius:12px; padding:12px 16px; margin-bottom:10px; color:var(--text); font-size:.94rem; }

@media (prefers-reduced-motion: reduce) { * { transition-duration:.01ms !important; animation-duration:.01ms !important; } }
@media (max-width:768px) { .block-container { padding:1.2rem 1rem; } h1 { font-size:1.8rem !important; } }
"""

# Strong glass layer: animated colour orbs behind frosted, highlighted panels.
GLASS_CSS = """
/* --- animated light behind the glass --- */
.stApp { isolation:isolate; }
[data-testid="stAppViewContainer"], [data-testid="stMain"] { background:transparent !important; }
.stApp::before { content:""; position:fixed; inset:-10%; z-index:-1; pointer-events:none;
    background:
        radial-gradient(circle at 15% 20%, rgba(96,165,250,.55) 0, transparent 28%),
        radial-gradient(circle at 85% 15%, rgba(167,139,250,.45) 0, transparent 26%),
        radial-gradient(circle at 70% 85%, rgba(45,212,191,.35) 0, transparent 28%),
        radial-gradient(circle at 20% 80%, rgba(244,114,182,.28) 0, transparent 26%);
    filter:blur(30px); animation:glassDrift 22s ease-in-out infinite alternate; }
@keyframes glassDrift {
    0%   { transform:translate3d(0,0,0) scale(1); }
    50%  { transform:translate3d(2%,-3%,0) scale(1.06); }
    100% { transform:translate3d(-3%,2%,0) scale(1.1); } }
@media (prefers-reduced-motion: reduce) { .stApp::before { animation:none !important; } }

/* --- frosted header and sidebar --- */
[data-testid="stHeader"] { background:rgba(255,255,255,.35) !important;
    backdrop-filter:blur(24px) saturate(180%); -webkit-backdrop-filter:blur(24px) saturate(180%); }
[data-testid="stSidebar"] {
    background:linear-gradient(160deg, rgba(255,255,255,.72), rgba(255,255,255,.38)) !important;
    backdrop-filter:blur(34px) saturate(190%); -webkit-backdrop-filter:blur(34px) saturate(190%);
    border-right:1px solid rgba(255,255,255,.75);
    box-shadow:10px 0 40px rgba(31,45,71,.08), inset -1px 0 0 rgba(255,255,255,.9); }
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background:linear-gradient(145deg, rgba(255,255,255,.85), rgba(255,255,255,.4));
    border:1px solid rgba(255,255,255,.9);
    box-shadow:0 4px 14px rgba(10,116,240,.14), inset 0 1px 0 #fff; }

/* --- glass cards: blur, top highlight, sheen, hover sweep --- */
[data-testid="stMetric"] {
    background:linear-gradient(145deg, rgba(255,255,255,.82), rgba(255,255,255,.46)) !important;
    border:1px solid rgba(255,255,255,.75) !important;
    backdrop-filter:blur(28px) saturate(185%); -webkit-backdrop-filter:blur(28px) saturate(185%);
    box-shadow:0 12px 36px rgba(31,45,71,.10), inset 0 1.5px 0 rgba(255,255,255,.95),
               inset 0 -1px 0 rgba(255,255,255,.35), inset 0 0 24px rgba(255,255,255,.25);
    position:relative; overflow:hidden; }
[data-testid="stMetric"] > * { position:relative; z-index:1; }
[data-testid="stMetric"]::before { content:""; position:absolute; inset:0 0 55% 0; z-index:0;
    background:linear-gradient(180deg, rgba(255,255,255,.55), rgba(255,255,255,0));
    border-radius:inherit; pointer-events:none; }
[data-testid="stMetric"]::after { content:""; position:absolute; inset:0; z-index:0; pointer-events:none;
    background:linear-gradient(115deg, transparent 30%, rgba(255,255,255,.55) 50%, transparent 70%);
    transform:translateX(-120%); transition:transform .8s ease; }
[data-testid="stMetric"]:hover { transform:translateY(-4px);
    box-shadow:0 18px 44px rgba(31,45,71,.14), inset 0 1.5px 0 #fff, inset 0 0 28px rgba(255,255,255,.35); }
[data-testid="stMetric"]:hover::after { transform:translateX(120%); }

[data-testid="stForm"], [data-testid="stExpander"], [data-testid="stAlert"], .insight,
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {
    background:linear-gradient(145deg, rgba(255,255,255,.80), rgba(255,255,255,.48)) !important;
    border:1px solid rgba(255,255,255,.75) !important;
    backdrop-filter:blur(26px) saturate(180%); -webkit-backdrop-filter:blur(26px) saturate(180%);
    box-shadow:0 10px 32px rgba(31,45,71,.08), inset 0 1.5px 0 rgba(255,255,255,.95),
               inset 0 0 20px rgba(255,255,255,.22); }
.insight { border-left:4px solid var(--accent) !important; }

/* --- glossy glass buttons --- */
.stButton button, .stDownloadButton button, .stFormSubmitButton button {
    background:linear-gradient(180deg, rgba(255,255,255,.38) 0%, rgba(255,255,255,0) 52%),
               linear-gradient(180deg, var(--accent2), var(--accent)) !important;
    border:1px solid rgba(255,255,255,.45) !important;
    box-shadow:0 8px 22px rgba(10,116,240,.32), inset 0 1.5px 0 rgba(255,255,255,.6),
               inset 0 -2px 6px rgba(0,60,160,.25) !important; }
.stButton button:hover, .stDownloadButton button:hover, .stFormSubmitButton button:hover {
    box-shadow:0 12px 28px rgba(10,116,240,.40), inset 0 1.5px 0 rgba(255,255,255,.7),
               inset 0 -2px 6px rgba(0,60,160,.25) !important; }

/* --- glass inputs --- */
.stTextInput input, .stNumberInput input, .stDateInput input, .stTextArea textarea,
[data-baseweb="select"] > div {
    background:rgba(255,255,255,.55) !important; border:1px solid rgba(255,255,255,.85) !important;
    backdrop-filter:blur(14px); -webkit-backdrop-filter:blur(14px);
    box-shadow:inset 0 1px 3px rgba(31,45,71,.08), 0 1px 0 rgba(255,255,255,.9) !important; }
.stTextInput input:focus, .stNumberInput input:focus, .stDateInput input:focus {
    box-shadow:0 0 0 3px rgba(10,116,240,.18), inset 0 1px 3px rgba(31,45,71,.08) !important; }
"""

inject_css(T)

# ============================================================
# 5. HELPERS
# ============================================================


def format_currency(value) -> str:
    return "£0.00" if pd.isna(value) else f"£{value:,.2f}"


def find_column(data: pd.DataFrame | None, names: list[str]) -> str | None:
    if data is None:
        return None
    return next((n for n in names if n in data.columns), None)


def style_fig(fig: go.Figure, height: int = 420) -> go.Figure:
    ink = T["text"]
    grid = "rgba(255,255,255,.14)" if T["dark"] else "rgba(16,27,46,.14)"
    fig.update_layout(
        template=T["plotly"], height=height, colorway=T["colors"],
        margin=dict(l=20, r=20, t=60, b=20), hovermode="closest",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=ink, size=14),
        title_font=dict(color=ink, size=19),
        legend=dict(font=dict(color=ink, size=13), title_font=dict(color=ink)),
    )
    axis = dict(tickfont=dict(color=ink, size=13), title_font=dict(color=ink, size=14),
                gridcolor=grid, linecolor=grid, zerolinecolor=grid)
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    fig.update_traces(textfont=dict(size=13), selector=dict(type="pie"))
    return fig


def plot(fig: go.Figure, height: int = 420) -> None:
    # theme=None stops Streamlit overriding our dark chart fonts with its own colours
    st.plotly_chart(style_fig(fig, height), theme=None, **STRETCH)


def show_df(data: pd.DataFrame, rows: int | None = None) -> None:
    st.dataframe(data.head(rows) if rows else data, hide_index=True, **STRETCH)


def show_download(data: pd.DataFrame, filename: str, label: str = "Download CSV") -> None:
    st.download_button(label, data.to_csv(index=False).encode("utf-8"),
                       file_name=filename, mime="text/csv", key=f"dl_{filename}_{label}")


def insight(text: str) -> None:
    st.markdown(f'<div class="insight">{text}</div>', unsafe_allow_html=True)


def page_header(title: str, subtitle: str) -> None:
    st.title(title)
    st.markdown(subtitle)
    st.divider()


# ============================================================
# 6. DATA LOADING (each file loads independently)
# ============================================================

MISSING_FILES: list[str] = []
LOADED_FILES: list[str] = []


@st.cache_data(show_spinner="Loading data...")
def _read_csv(path: str) -> pd.DataFrame:
    data = pd.read_csv(path)
    data.columns = data.columns.str.strip().str.lower()
    return data


def get_csv(filename: str, subdirs: list[str]) -> pd.DataFrame | None:
    path = find_file(filename, subdirs)
    if path is None:
        MISSING_FILES.append(filename)
        return None
    LOADED_FILES.append(filename)
    return _read_csv(str(path)).copy()


@st.cache_data(show_spinner="Loading transactions...")
def _read_transactions(path: str) -> pd.DataFrame:
    data = pd.read_csv(path)
    data.columns = data.columns.str.strip().str.lower()
    if "invoicedate" in data.columns:
        data["invoicedate"] = pd.to_datetime(data["invoicedate"], errors="coerce")
    if "totalprice" not in data.columns and {"quantity", "unitprice"} <= set(data.columns):
        data["totalprice"] = data["quantity"] * data["unitprice"]
    if "customerid" in data.columns:
        data["customerid"] = pd.to_numeric(data["customerid"], errors="coerce")
    return data


def get_transactions() -> pd.DataFrame | None:
    path = find_file("cleaned_retail_data.csv", DATA_SUBDIRS)
    if path is None:
        MISSING_FILES.append("cleaned_retail_data.csv")
        return None
    LOADED_FILES.append("cleaned_retail_data.csv")
    return _read_transactions(str(path)).copy()


@st.cache_resource(show_spinner="Loading models...")
def _load_model(path: str):
    return joblib.load(path)


def get_model(filename: str):
    path = find_file(filename, MODEL_SUBDIRS)
    if path is None:
        MISSING_FILES.append(filename)
        return None
    LOADED_FILES.append(filename)
    return _load_model(str(path))


SEGMENT_ACTIONS = {
    "Champions": "Reward and retain: loyalty tiers, early access, referral programmes.",
    "Loyal Customers": "Upsell and cross-sell; nurture towards Champion status.",
    "At Risk": "Re-engage quickly with personalised offers before they lapse.",
    "Lost / Inactive": "Low-cost win-back campaigns; avoid heavy discounting.",
}


def prepare_segments(seg: pd.DataFrame | None) -> pd.DataFrame | None:
    """Normalise ID column, add readable segment names derived from RFM medians."""
    if seg is None:
        return None
    seg = seg.copy()
    if "customerid" not in seg.columns:
        alt = find_column(seg, ["customer_id", "customerid.1", "unnamed: 0"])
        if alt:
            seg = seg.rename(columns={alt: "customerid"})
    if "customerid" in seg.columns:
        seg["customerid"] = pd.to_numeric(seg["customerid"], errors="coerce").astype("Int64")
    if "cluster" not in seg.columns:
        return seg

    names: dict = {}
    if {"recency", "monetary"} <= set(seg.columns):
        prof = seg.groupby("cluster")[["recency", "monetary"]].median()
        remaining = list(prof.index)
        champ = prof.loc[remaining, "monetary"].idxmax()
        names[champ] = "Champions"
        remaining.remove(champ)
        if remaining:
            lost = prof.loc[remaining, "recency"].idxmax()
            names[lost] = "Lost / Inactive"
            remaining.remove(lost)
        for c in remaining:
            names[c] = "Loyal Customers" if prof.loc[c, "recency"] <= prof["recency"].median() else "At Risk"
    for c in seg["cluster"].unique():
        names.setdefault(c, f"Cluster {c}")
    if len(set(names.values())) < len(names):  # avoid ambiguous duplicate labels
        names = {c: f"{n} (C{c})" for c, n in names.items()}
    seg["segment"] = seg["cluster"].map(names)
    return seg


# ============================================================
# 7. PAGES
# ============================================================


def page_overview() -> None:
    page_header(
        "Business Overview",
        "**Performance at a glance:** revenue, orders, customers and product sales.",
    )
    df = get_transactions()
    required = {"totalprice", "invoiceno", "customerid", "stockcode", "quantity"}
    if df is None:
        st.warning("`cleaned_retail_data.csv` was not found. Check the `processed/` folder.")
        return
    if not required <= set(df.columns):
        st.error(f"Transaction file is missing columns: {sorted(required - set(df.columns))}")
        return

    # ---- filters
    f1, f2 = st.columns([3, 1])
    filtered = df
    if "invoicedate" in df.columns and df["invoicedate"].notna().any():
        lo, hi = df["invoicedate"].min().date(), df["invoicedate"].max().date()
        picked = f1.date_input("Transaction date range", value=(lo, hi), min_value=lo, max_value=hi)
        if isinstance(picked, (tuple, list)) and len(picked) == 2:
            filtered = df[df["invoicedate"].dt.date.between(*picked)]
        else:
            f1.caption("Select an end date to apply the filter.")
    exclude_uk = f2.checkbox("Exclude UK from country charts", value=True)

    if filtered.empty:
        st.warning("No transactions in the selected date range. Please widen the range.")
        return

    # ---- KPIs
    revenue = filtered["totalprice"].sum()
    orders = filtered["invoiceno"].nunique()
    customers = filtered["customerid"].nunique()
    st.subheader("Key Performance Indicators")
    a, b, c = st.columns(3)
    a.metric("Total Revenue", format_currency(revenue))
    b.metric("Total Orders", f"{orders:,}")
    c.metric("Total Customers", f"{customers:,}")
    d, e, f = st.columns(3)
    d.metric("Unique Products", f"{filtered['stockcode'].nunique():,}")
    e.metric("Units Sold", f"{filtered['quantity'].sum():,.0f}")
    f.metric("Average Order Value", format_currency(revenue / orders if orders else 0))

    # ---- precompute
    country_all = (filtered.groupby("country")["totalprice"].sum().sort_values(ascending=False)
                   if "country" in filtered.columns else None)
    monthly = None
    if "invoicedate" in filtered.columns:
        tmp = filtered.dropna(subset=["invoicedate"]).copy()
        tmp["month"] = tmp["invoicedate"].dt.to_period("M").astype(str)
        monthly = (tmp.groupby("month").agg(revenue=("totalprice", "sum"),
                                            orders=("invoiceno", "nunique")).reset_index())
    cust_orders = filtered.dropna(subset=["customerid"]).groupby("customerid")["invoiceno"].nunique()

    # ---- key insights
    st.subheader("Key Insights")
    if monthly is not None and not monthly.empty:
        best = monthly.loc[monthly["revenue"].idxmax()]
        insight(f"<b>Peak month:</b> {best['month']} with {format_currency(best['revenue'])} in revenue.")
    if country_all is not None and not country_all.empty:
        insight(f"<b>Market concentration:</b> {country_all.index[0]} generates "
                f"{country_all.iloc[0] / revenue:.1%} of revenue.")
    if len(cust_orders):
        insight(f"<b>Repeat behaviour:</b> {(cust_orders > 1).mean():.1%} of identified customers "
                "placed more than one order.")
    st.divider()

    # ---- monthly trend
    if monthly is not None and not monthly.empty:
        st.subheader("Monthly Trend")
        l, r = st.columns(2)
        with l:
            fig = px.line(monthly, x="month", y="revenue", markers=True, title="Monthly Revenue",
                          labels={"month": "Month", "revenue": "Revenue (£)"})
            fig.update_traces(line=dict(width=3))
            plot(fig)
        with r:
            plot(px.bar(monthly, x="month", y="orders", title="Monthly Orders",
                        labels={"month": "Month", "orders": "Orders"}))

    # ---- countries
    if country_all is not None:
        st.subheader("Geographic Performance")
        pool = country_all.drop("United Kingdom", errors="ignore") if exclude_uk else country_all
        top = pool.head(10).reset_index()
        scope = "excluding UK" if exclude_uk else "all countries"
        l, r = st.columns(2)
        with l:
            fig = px.bar(top, x="totalprice", y="country", orientation="h",
                         title=f"Top 10 Countries by Revenue ({scope})",
                         labels={"totalprice": "Revenue (£)", "country": "Country"})
            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            plot(fig)
        with r:
            plot(px.pie(top, names="country", values="totalprice", hole=0.45,
                        title=f"Share of Top-10 Countries ({scope})"))

    # ---- products
    if "description" in filtered.columns:
        st.subheader("Top 10 Products by Revenue")
        top_products = (filtered.groupby(["stockcode", "description"])["totalprice"].sum()
                        .nlargest(10).reset_index())
        fig = px.bar(top_products, x="totalprice", y="description", orientation="h",
                     title="Top Revenue-Generating Products",
                     labels={"totalprice": "Revenue (£)", "description": "Product"})
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        plot(fig, 500)
        show_download(top_products, "top_revenue_products.csv")


def page_segmentation() -> None:
    page_header("Customer Segmentation",
                "**K-Means clustering on RFM features**, with segment names derived from cluster medians.")
    seg = prepare_segments(get_csv("customer_segments.csv", OUTPUT_SUBDIRS))
    if seg is None:
        st.warning("`customer_segments.csv` was not found. Check the `outputs/` folder.")
        return
    if "cluster" not in seg.columns:
        st.error("The customer segments file does not contain a `cluster` column.")
        return

    counts = seg["segment"].value_counts()
    st.subheader("Customer Distribution")
    a, b, c = st.columns(3)
    a.metric("Segmented Customers", f"{len(seg):,}")
    b.metric("Number of Segments", f"{seg['segment'].nunique()}")
    c.metric("Largest Segment", counts.idxmax())

    l, r = st.columns(2)
    with l:
        plot(px.pie(values=counts.values, names=counts.index, hole=0.45,
                    title="Customer Share by Segment"))
    with r:
        plot(px.bar(x=counts.index, y=counts.values, title="Customers per Segment",
                    labels={"x": "Segment", "y": "Customers"}))
    st.divider()

    # ---- profiles
    st.subheader("Segment Profiles (median values)")
    cols = [c for c in ["recency", "frequency", "monetary", "total_quantity",
                        "unique_products", "average_order_value"] if c in seg.columns]
    if cols:
        profile = seg.groupby("segment")[cols].median().round(2)
        profile.insert(0, "customers", seg.groupby("segment").size())
        profile = profile.reset_index()
        show_df(profile)
        show_download(profile, "customer_segment_profiles.csv")

    # ---- recommended actions
    st.subheader("Recommended Actions")
    for name in counts.index:
        base = name.split(" (C")[0]
        if base in SEGMENT_ACTIONS:
            insight(f"<b>{name}:</b> {SEGMENT_ACTIONS[base]}")
    st.caption("Segment names are a rule-based interpretation of RFM medians. Validate them with the business.")

    # ---- revenue contribution
    if "monetary" in seg.columns:
        st.subheader("Revenue Contribution by Segment")
        rev = seg.groupby("segment")["monetary"].sum().reset_index()
        rev["revenue_share_%"] = (rev["monetary"] / rev["monetary"].sum() * 100).round(2)
        l, r = st.columns([2, 1])
        with l:
            plot(px.bar(rev, x="segment", y="monetary", color="segment",
                        title="Total Revenue by Segment", labels={"monetary": "Revenue (£)", "segment": "Segment"}))
        with r:
            show_df(rev)
    st.divider()

    # ---- behaviour distribution
    if {"recency", "frequency", "monetary"} <= set(seg.columns):
        st.subheader("Customer Behaviour by Segment")
        m1, m2 = st.columns([2, 1])
        metric = m1.selectbox("Metric", ["recency", "frequency", "monetary"])
        log_scale = m2.checkbox("Log scale (skewed data)", value=metric != "recency")
        fig = px.box(seg, x="segment", y=metric, color="segment",
                     title=f"{metric.title()} Distribution by Segment", log_y=log_scale)
        plot(fig)
    st.divider()

    # ---- lookup
    st.subheader("Customer Lookup")
    if "customerid" in seg.columns:
        ids = sorted(seg["customerid"].dropna().astype(int).unique())
        chosen = st.selectbox("Customer ID", ids)
        record = seg[seg["customerid"] == chosen]
        if not record.empty:
            name = record["segment"].iloc[0]
            st.markdown(f"**Segment:** {name}")
            action = SEGMENT_ACTIONS.get(name.split(" (C")[0])
            if action:
                st.caption(f"Suggested action: {action}")
            show_df(record)
    else:
        st.info("No customer ID column found in the segments file.")


PRESETS = {
    "Custom": (30, 3, 1000.0, 100, 20, 180),
    "Loyal high-value customer": (7, 25, 12000.0, 6000, 150, 600),
    "At-risk customer": (200, 4, 800.0, 300, 30, 400),
    "New one-time buyer": (15, 1, 150.0, 60, 8, 0),
}


def page_prediction() -> None:
    page_header("Repeat Purchase Prediction",
                "**Gradient Boosting classifier** estimating whether a customer will purchase again.")
    model = get_model("repeat_purchase_prediction_model.pkl")
    features = get_model("prediction_feature_names.pkl")
    if model is None or features is None:
        st.warning("Prediction model files were not found. Check the `models/` folder.")
        return
    features = list(features)

    st.info("Enter historical behaviour. Average order value is calculated automatically "
            "(monetary ÷ frequency) so inputs always stay consistent.")
    preset = st.selectbox("Start from a scenario", list(PRESETS))
    rec0, freq0, mon0, qty0, uniq0, life0 = PRESETS[preset]
    k = preset  # widget keys change with the preset so defaults refresh

    with st.form("prediction_form"):
        c1, c2 = st.columns(2)
        with c1:
            recency = st.number_input("Recency (days since last purchase)", 0, 1000, rec0, key=f"rec_{k}")
            frequency = st.number_input("Frequency (number of orders)", 1, 10000, freq0, key=f"freq_{k}")
            monetary = st.number_input("Total monetary value (£)", 0.0, value=mon0, step=100.0, key=f"mon_{k}")
        with c2:
            total_quantity = st.number_input("Total quantity purchased", 1, 1_000_000, qty0, key=f"qty_{k}")
            unique_products = st.number_input("Unique products purchased", 1, 100_000, uniq0, key=f"uniq_{k}")
            lifespan = st.number_input("Customer lifespan (days)", 0, 10_000, life0, key=f"life_{k}")
        st.caption(f"Calculated average order value: {format_currency(monetary / frequency)}")
        submitted = st.form_submit_button("Predict Repeat Purchase", type="primary", **STRETCH)

    if submitted:
        values = {
            "recency": recency, "frequency": frequency, "monetary": monetary,
            "total_quantity": total_quantity, "unique_products": unique_products,
            "customer_lifespan": lifespan, "average_order_value": monetary / frequency,
        }
        unknown = [f for f in features if f not in values]
        if unknown:
            st.error(f"The model expects features this form does not provide: {unknown}")
            return
        X = pd.DataFrame([values])[features]  # exact training order

        pred = model.predict(X)[0]
        classes = list(model.classes_)
        idx = classes.index(1) if 1 in classes else len(classes) - 1
        p_repeat = float(model.predict_proba(X)[0][idx]) * 100

        st.divider()
        st.subheader("Prediction Result")
        l, r = st.columns(2)
        l.metric("Repeat Purchase Probability", f"{p_repeat:.2f}%")
        r.metric("No Repeat Purchase Probability", f"{100 - p_repeat:.2f}%")

        if pred == 1:
            st.success("The model predicts this customer is likely to purchase again.")
            st.write("**Suggested action:** loyalty rewards, personalised recommendations, retention campaigns.")
        else:
            st.warning("The model predicts this customer may not purchase again.")
            st.write("**Suggested action:** win-back campaign, targeted offers, personalised communication.")

        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=p_repeat, number={"suffix": "%", "valueformat": ".1f"},
            title={"text": "Repeat Purchase Likelihood"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": T["accent"]},
                   "steps": [{"range": [0, 40], "color": "rgba(239,68,68,.25)"},
                             {"range": [40, 70], "color": "rgba(245,158,11,.25)"},
                             {"range": [70, 100], "color": "rgba(34,197,94,.25)"}]}))
        plot(gauge, 320)

        st.subheader("Input Features Used")
        show_df(X)
        show_download(X.assign(predicted_repeat_purchase=int(pred),
                               repeat_purchase_probability=round(p_repeat, 2)),
                      "customer_prediction.csv", "Download Prediction")

    st.caption("This is a model estimate based on historical data, not a guarantee of future behaviour.")


def page_products() -> None:
    page_header("Product & Inventory Insights",
                "**Product performance, demand stability and baseline forecasts.**")
    products = get_csv("product_analysis.csv", OUTPUT_SUBDIRS)
    monthly_products = get_csv("monthly_product_sales.csv", OUTPUT_SUBDIRS)
    demand_summary = get_csv("product_demand_summary.csv", OUTPUT_SUBDIRS)
    demand_stats = get_csv("demand_statistics.csv", OUTPUT_SUBDIRS)
    priority = get_csv("priority_products.csv", OUTPUT_SUBDIRS)
    stable = get_csv("stable_high_demand_products.csv", OUTPUT_SUBDIRS)
    forecast = get_csv("product_demand_forecast.csv", OUTPUT_SUBDIRS)

    rev_col = find_column(products, ["total_revenue", "revenue", "monetary"])
    qty_col = find_column(products, ["total_quantity_sold", "quantity", "total_quantity"])
    desc_col = find_column(products, ["description", "product_name"])
    code_col = find_column(products, ["stockcode", "product_id"])

    if products is not None:
        a, b, c = st.columns(3)
        a.metric("Products Analysed", f"{len(products):,}")
        if rev_col:
            b.metric("Product Revenue", format_currency(products[rev_col].sum()))
        if qty_col:
            c.metric("Total Units Sold", f"{products[qty_col].sum():,.0f}")
        st.divider()

        if desc_col:
            st.subheader("Product Search")
            term = st.text_input("Search by product description or code")
            results = products
            if term:
                mask = products[desc_col].astype(str).str.contains(term, case=False, na=False, regex=False)
                if code_col:
                    mask |= products[code_col].astype(str).str.contains(term, case=False, na=False, regex=False)
                results = products[mask]
            st.caption(f"{len(results):,} matching products (showing up to 100)")
            show_df(results, 100)
            show_download(results, "product_search_results.csv")
            st.divider()

            st.subheader("Top Performing Products")
            for col, title, label in [(rev_col, "Top 15 Products by Revenue", "Revenue (£)"),
                                      (qty_col, "Top 15 Products by Quantity Sold", "Quantity Sold")]:
                if col:
                    fig = px.bar(products.nlargest(15, col), x=col, y=desc_col, orientation="h",
                                 title=title, labels={col: label, desc_col: "Product"})
                    fig.update_layout(yaxis={"categoryorder": "total ascending"})
                    plot(fig, 550)
            st.divider()
    else:
        st.warning("`product_analysis.csv` was not found.")

    # ---- demand stability
    st.subheader("Product Demand Stability")
    cat_col = find_column(demand_summary, ["demand_category", "demand_stability", "category"])
    if cat_col:
        cats = demand_summary[cat_col].fillna("Insufficient Data").value_counts().reset_index()
        cats.columns = ["Demand Category", "Number of Products"]
        l, r = st.columns(2)
        with l:
            plot(px.pie(cats, names="Demand Category", values="Number of Products", hole=0.45,
                        title="Demand Stability Distribution"))
        with r:
            plot(px.bar(cats, x="Demand Category", y="Number of Products", title="Products by Demand Category"))
    else:
        st.caption("Demand summary not available.")

    for title, data, fname, blurb in [
        ("Demand Statistics", demand_stats, "demand_statistics.csv", None),
        ("Priority Products", priority, "priority_products.csv",
         "Products flagged for closer monitoring based on sales volume and demand behaviour."),
        ("Stable High-Demand Products", stable, "stable_high_demand_products.csv",
         "Products with relatively stable demand and strong historical sales."),
    ]:
        st.subheader(title)
        if blurb:
            st.write(blurb)
        if data is not None:
            show_df(data)
            show_download(data, fname)
        else:
            st.caption(f"`{fname}` not available.")

    st.divider()

    # ---- monthly product trend
    st.subheader("Monthly Product Sales")
    m_desc = find_column(monthly_products, ["description", "product_name"])
    m_qty = find_column(monthly_products, ["total_quantity_sold", "quantity", "total_quantity"])
    m_month = find_column(monthly_products, ["month", "invoicemonth"])
    if m_desc and m_qty and m_month:
        options = sorted(monthly_products[m_desc].dropna().astype(str).unique())
        chosen = st.selectbox("Choose a product (type to search)", options)
        sel = monthly_products[monthly_products[m_desc].astype(str) == chosen].sort_values(m_month)
        plot(px.line(sel, x=m_month, y=m_qty, markers=True, title=f"Monthly Demand: {chosen}",
                     labels={m_month: "Month", m_qty: "Units Sold"}))
    else:
        st.caption("Monthly product sales not available.")
    st.divider()

    # ---- forecast
    st.subheader("Product Demand Forecast")
    st.info("Baseline forecasts from a three-month moving average. They are not validated "
            "stock-reorder recommendations.")
    if forecast is not None:
        show_df(forecast)
        show_download(forecast, "product_demand_forecast.csv")
    else:
        st.caption("`product_demand_forecast.csv` not available.")


def page_methodology() -> None:
    page_header("Methodology & Notes", "**How this project works, and where its limits are.**")
    st.subheader("Pipeline")
    st.markdown(
        "1. **Cleaning:** transactional retail data cleaned and enriched with `totalprice`.\n"
        "2. **Segmentation:** RFM features scaled, then clustered with K-Means.\n"
        "3. **Prediction:** Gradient Boosting classifier on seven behavioural features.\n"
        "4. **Demand analysis:** monthly product sales, demand stability and a 3-month moving-average baseline."
    )
    st.subheader("Known Limitations")
    st.markdown(
        "- Segment names are a rule-based reading of cluster medians, not a ground truth.\n"
        "- The repeat-purchase label and features must be built from non-overlapping time windows "
        "to avoid target leakage.\n"
        "- The forecast is a naive baseline; it is not validated for inventory decisions.\n"
        "- Transactions without a customer ID are excluded from customer-level analysis."
    )
    st.subheader("Possible Next Steps")
    st.markdown(
        "- Time-based train / test split with calibrated probabilities and SHAP explanations.\n"
        "- Compare against ARIMA or Prophet for product-level forecasting.\n"
        "- Add CLV estimation (BG/NBD) per segment."
    )


PAGE_FUNCS = {
    "Business Overview": page_overview,
    "Customer Segmentation": page_segmentation,
    "Repeat Purchase Prediction": page_prediction,
    "Product & Inventory Insights": page_products,
    "Methodology & Notes": page_methodology,
}

# ============================================================
# 8. RUN
# ============================================================

try:
    PAGE_FUNCS[page]()
except Exception as error:  # keep the app usable and show a clear message
    st.error("Something went wrong while rendering this page.")
    st.exception(error)

# Sidebar footer and data status (populated after the page has loaded its files)
st.sidebar.divider()
with st.sidebar.expander("Data & model status"):
    for name in sorted(set(LOADED_FILES)):
        st.write(f"✅ {name}")
    for name in sorted(set(MISSING_FILES)):
        st.write(f"⚠️ {name} (not found)")
st.sidebar.caption("E-commerce Customer Intelligence · Machine Learning Project")

st.divider()
st.caption("E-commerce Customer Segmentation and Prediction | "
           "Built with Python, Pandas, Plotly, Scikit-learn and Streamlit")
