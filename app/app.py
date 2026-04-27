import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from sqlalchemy import create_engine
import numpy as np

# ── Config ────────────────────────────────────────────────────────────────
RDS_HOST     = "mlba-finalproject-jiaweig2.cbndp74u65v7.us-east-1.rds.amazonaws.com"
RDS_PORT     = 3306
RDS_USER     = "admin"
RDS_PASSWORD = "mlbafinalproject!"
RDS_DB       = "finalprojectdb"

engine = create_engine(
    f"mysql+pymysql://admin:{RDS_PASSWORD}@{RDS_HOST}:3306/{RDS_DB}"
)

# ── Data loaders ──────────────────────────────────────────────────────────
@st.cache_data(ttl=300)
def load_monthly_ic():
    return pd.read_sql(
        "SELECT * FROM monthly_ic ORDER BY obs_date", engine,
        parse_dates=["obs_date"]
    )

@st.cache_data(ttl=300)
def load_model_comparison():
    return pd.read_sql(
        "SELECT * FROM model_comparison", engine
    )

@st.cache_data(ttl=300)
def load_monthly_performance():
    return pd.read_sql(
        "SELECT * FROM monthly_performance ORDER BY obs_date", engine,
        parse_dates=["obs_date"]
    )

@st.cache_data(ttl=300)
def load_portfolio_weights():
    return pd.read_sql(
        "SELECT * FROM portfolio_weights ORDER BY obs_date, rank_pos", engine,
        parse_dates=["obs_date"]
    )

# ── Load all data ─────────────────────────────────────────────────────────
ic_df      = load_monthly_ic()
models_df  = load_model_comparison()
perf_df    = load_monthly_performance()
weights_df = load_portfolio_weights()

# ── Page layout ───────────────────────────────────────────────────────────
st.set_page_config(page_title="ML Portfolio System", layout="wide")
st.title("Two-Stage ML Portfolio Construction")
st.caption("Stage 1: XGBoost + Elastic Net signal  →  Stage 2: Markowitz MVO (25% vol cap)")

tab1, tab2 = st.tabs(["Stage 1 — ML Signal", "Stage 2 — Portfolio"])

# ══════════════════════════════════════════════════════════════════════════
# TAB 1 — Stage 1
# ══════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Monthly Information Coefficient (2022–2025)")

    # Chart 1: IC time series
    fig1 = go.Figure()
    fig1.add_bar(
        x=ic_df["obs_date"], y=ic_df["ic_raw"],
        name="IC (raw)",
        marker_color=["#d62728" if v < 0 else "#1f77b4"
                      for v in ic_df["ic_raw"]],
        opacity=0.5,
    )
    fig1.add_scatter(
        x=ic_df["obs_date"], y=ic_df["ic_smooth"],
        name="IC (EMA smoothed)",
        line=dict(color="#ff7f0e", width=2),
    )
    fig1.add_hline(y=0, line_color="grey", line_width=0.8)
    fig1.update_layout(height=400, hovermode="x unified",
                       yaxis_title="Spearman IC")
    st.plotly_chart(fig1, use_container_width=True)

    # IC summary metrics
    mean_ic  = ic_df["ic_smooth"].mean()
    std_ic   = ic_df["ic_smooth"].std()
    t_stat   = mean_ic / (std_ic / np.sqrt(len(ic_df)))
    hit_rate = (ic_df["ic_smooth"] > 0).mean()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Mean IC (smoothed)", f"{mean_ic:.4f}")
    col2.metric("IC t-stat",          f"{t_stat:.2f}")
    col3.metric("Hit Rate",           f"{hit_rate:.1%}")
    col4.metric("Test Months",        len(ic_df))

    st.divider()

    # Chart 2: Model comparison
    st.subheader("Model Comparison — Test Period")
    fig2 = px.bar(
        models_df.sort_values("mean_ic", ascending=True),
        x="mean_ic", y="model_name",
        orientation="h",
        color="mean_ic",
        color_continuous_scale="RdYlGn",
        labels={"mean_ic": "Mean IC", "model_name": "Model"},
        text=models_df.sort_values("mean_ic", ascending=True)["mean_ic"].map("{:.4f}".format),
    )
    fig2.update_layout(height=350, coloraxis_showscale=False)
    st.plotly_chart(fig2, use_container_width=True)

    st.dataframe(
        models_df[["model_name","mean_ic","std_ic","ir","t_stat","hit_rate"]]
        .sort_values("mean_ic", ascending=False)
        .style.format({
            "mean_ic" : "{:.4f}",
            "std_ic"  : "{:.4f}",
            "ir"      : "{:.3f}",
            "t_stat"  : "{:.2f}",
            "hit_rate": "{:.1%}",
        }),
        use_container_width=True,
    )

# ══════════════════════════════════════════════════════════════════════════
# TAB 2 — Stage 2
# ══════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Cumulative Returns (2022–2025)")

    # Chart 3: Cumulative returns
    fig3 = go.Figure()
    for col, name, color, dash in [
        ("ret_mvo",      "MVO (ML Top-10)", "steelblue", "solid"),
        ("ret_ew_top10", "EW Top-10 (ML)",  "orange",    "dash"),
        ("ret_ew_all",   "EW All-95",       "green",     "dot"),
        ("ret_sp500",    "S&P 500",         "red",       "dashdot"),
    ]:
        cum = (1 + perf_df[col]).cumprod()
        fig3.add_scatter(
            x=perf_df["obs_date"], y=cum,
            name=name,
            line=dict(color=color, dash=dash, width=2),
        )
    fig3.add_hline(y=1.0, line_color="grey", line_width=0.8)
    fig3.update_layout(
        height=450, hovermode="x unified",
        yaxis_tickformat=".0%", yaxis_title="Cumulative Return"
    )
    st.plotly_chart(fig3, use_container_width=True)

    # Performance summary metrics
    st.subheader("Performance Summary")
    def summary_row(name, col):
        r   = perf_df[col].dropna()
        cum = (1 + r).prod() - 1
        ann = (1 + cum) ** (12 / len(r)) - 1
        vol = r.std() * np.sqrt(12)
        sr  = ann / vol if vol > 0 else np.nan
        dd  = ((( 1 + r).cumprod() / (1 + r).cumprod().cummax()) - 1).min()
        wr  = (r > 0).mean()
        return {"Strategy": name, "Cum Return": f"{cum:.1%}",
                "Ann Return": f"{ann:.1%}", "Ann Vol": f"{vol:.1%}",
                "Sharpe": f"{sr:.2f}", "Max DD": f"{dd:.1%}",
                "Win Rate": f"{wr:.1%}"}

    summary = pd.DataFrame([
        summary_row("MVO (ML Top-10)", "ret_mvo"),
        summary_row("EW Top-10 (ML)",  "ret_ew_top10"),
        summary_row("EW All-95",       "ret_ew_all"),
        summary_row("S&P 500",         "ret_sp500"),
    ])
    st.dataframe(summary, use_container_width=True, hide_index=True)

    st.divider()

    # Chart 4: Monthly portfolio weights
    st.subheader("Portfolio Weights — Selected Month")
    months = sorted(weights_df["obs_date"].dt.date.unique(), reverse=True)
    selected = st.selectbox("Select month", months)
    w_month  = weights_df[weights_df["obs_date"].dt.date == selected]\
                .sort_values("rank_pos")

    fig4 = go.Figure()
    fig4.add_bar(
        x=w_month["ticker"], y=w_month["weight_mvo"],
        name="MVO Weight", marker_color="steelblue"
    )
    fig4.add_bar(
        x=w_month["ticker"], y=w_month["weight_ew"],
        name="Equal Weight", marker_color="orange", opacity=0.5
    )
    fig4.update_layout(
        barmode="group", height=400,
        yaxis_tickformat=".0%",
        yaxis_title="Weight",
        title=f"Top-10 Portfolio Weights — {selected}"
    )
    st.plotly_chart(fig4, use_container_width=True)

    # Realized returns for selected month
    st.caption("Realized returns for selected month")
    st.dataframe(
        w_month[["ticker","rank_pos","weight_mvo","weight_ew","ret_realized"]]
        .style.format({
            "weight_mvo"  : "{:.1%}",
            "weight_ew"   : "{:.1%}",
            "ret_realized": "{:.2%}",
        }),
        use_container_width=True,
        hide_index=True,
    )