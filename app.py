"""Broadway Box Office Seasonality: Team 7, BANA 212.

This app only reads files written by train_and_save.py (models/ and data/).
It never fits or retrains a model.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from statsmodels.tsa.statespace.sarimax import SARIMAXResults

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"

# Chart colors (validated for color-vision deficiency and contrast on the cream background)
RED = "#A8262F"      # brand / selected model / above average
BLUE = "#2f6db5"     # second series / below average
GOLD = "#9a6a0c"     # third series
INK = "#231A16"      # actuals
MUTED = "#8a7f72"    # context lines
GRID = "#E6DCCB"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MODEL_COLORS = {"SARIMAX": RED, "Linear regression": BLUE, "Random forest": GOLD,
                "Same as last week": MUTED, "Same week last year": MUTED}

st.set_page_config(page_title="Broadway Box Office Seasonality", page_icon="🎭", layout="wide")


# --------------------------------------------------------------------------
# Loading (cached; nothing is trained here)
# --------------------------------------------------------------------------
@st.cache_data
def load_tables():
    weekly = pd.read_csv(DATA / "weekly_market.csv", parse_dates=["week_ending"])
    test = pd.read_csv(DATA / "test_predictions.csv", parse_dates=["week_ending"])
    metrics = pd.read_csv(DATA / "metrics.csv")
    val = pd.read_csv(DATA / "validation_metrics.csv")
    by_month = pd.read_csv(DATA / "sarimax_error_by_month.csv")
    hyper = json.loads((DATA / "hyperparameters.json").read_text())
    means = json.loads((DATA / "feature_means.json").read_text())
    meta = json.loads((DATA / "forecast_meta.json").read_text())
    return weekly, test, metrics, val, by_month, hyper, means, meta


@st.cache_resource
def load_models():
    return {
        "SARIMAX": SARIMAXResults.load(MODELS / "sarimax.pkl"),
        "Linear regression": joblib.load(MODELS / "linear_regression.joblib"),
        "Random forest": joblib.load(MODELS / "random_forest.joblib"),
    }


weekly, test, metrics, val, by_month, hyper, means, meta = load_tables()
models = load_models()

seasonal = weekly[weekly["complete"] == True].copy()  # noqa: E712 (CSV holds True/False/NaN)
seasonal["month"] = seasonal["month"].astype(int)
seasonal["week_number"] = seasonal["week_number"].astype(int)
BAND_HALF = meta["band_halfwidth"]
WEEKS_PER_YEAR = meta["weeks_per_year"]
TIME_ORIGIN = pd.Timestamp(meta["time_origin"])
FEATURES = meta["features"]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def money(x: float, digits: int = 2) -> str:
    return f"${x / 1e6:,.{digits}f}M"


def style(fig: go.Figure, height: int = 380, y_title: str = "", x_title: str = "",
          legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK, size=13), showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hoverlabel=dict(bgcolor="#FFF9F0", font_color=INK, bordercolor=GRID),
        bargap=0.25,
    )
    fig.update_xaxes(title=x_title, gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(title=y_title, gridcolor=GRID, zeroline=False, linecolor=GRID)
    return fig


def caption(text: str):
    st.markdown(f"<div style='font-size:0.95rem; color:#4a3f38; margin:-0.4rem 0 1.6rem 0'>{text}</div>",
                unsafe_allow_html=True)


def calendar_row(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Same calendar features as train_and_save.py."""
    out = pd.DataFrame(index=dates)
    week = dates.isocalendar().week.to_numpy().astype(float)
    out["week_sin"] = np.sin(2 * np.pi * week / WEEKS_PER_YEAR)
    out["week_cos"] = np.cos(2 * np.pi * week / WEEKS_PER_YEAR)
    out["month_sin"] = np.sin(2 * np.pi * dates.month / 12)
    out["month_cos"] = np.cos(2 * np.pi * dates.month / 12)
    out["time_years"] = (dates - TIME_ORIGIN).days / 365.25
    return out


def holiday_flags(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Same holiday flags as train_and_save.py (week = Monday through the Sunday week-ending date)."""
    rows = []
    for end in dates:
        days = pd.date_range(end - pd.Timedelta(days=6), end)
        rows.append({
            "christmas": int(any((d.month, d.day) == (12, 25) for d in days)),
            "new_year": int(any((d.month, d.day) == (1, 1) for d in days)),
            "thanksgiving": int(any(d.month == 11 and d.dayofweek == 3 and 22 <= d.day <= 28 for d in days)),
        })
    return pd.DataFrame(rows, index=dates)


def sunday_of_iso_week(week: int, year: int = 2019) -> pd.Timestamp:
    return pd.Timestamp.fromisocalendar(year, week, 7)


# Numbers used in the text (computed from the saved files, so they always match)
m = metrics.set_index("model")
best = m["MAE"].idxmin()
monthly = seasonal.groupby("month")[["gross_idx", "seats_idx", "price_idx", "shows_idx",
                                     "per_show_idx", "avg_capacity"]].mean()
week_idx = seasonal[seasonal["week_number"] <= 52].groupby("week_number")[["gross_idx", "seats_idx"]].mean()
by_season = seasonal.groupby("season")["real_gross"].mean()
overall_capacity = seasonal["avg_capacity"].mean() * 100


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.title("Broadway Box Office Seasonality")
st.markdown("**Seasonal patterns and next-week revenue forecasts, 1985–2020** · "
            "Team 7, BANA 212 (Data and Programming for Analytics): "
            "Brandt Tabula, Celine Sun, Huong Le, Mikhail Orlov")

tab1, tab2, tab3, tab4 = st.tabs(["Executive summary", "Descriptive analytics",
                                  "Model performance", "Interactive prediction"])

# --------------------------------------------------------------------------
# Tab 1: Executive summary
# --------------------------------------------------------------------------
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Weekly records", "47,524", help="Show-weeks from Playbill, June 1985 to March 1, 2020")
    c2.metric("Biggest week of the season", f"+{week_idx.loc[31, 'gross_idx'] - 100:.0f}%",
              help="Week 31 (Christmas to New Year's) vs. an average week")
    c3.metric("Best model's average miss", money(m.loc[best, "MAE"], 1), help=f"{best}, 204 holdout weeks")
    c4.metric("Better than 'same as last week'", f"{m.loc[best, 'MAE_vs_last_week_pct']:.0f}%")

    st.subheader("The data and what we predict")
    st.write(
        "We used Playbill's weekly box office reports for every Broadway show from 1985 to March 2020: "
        "47,524 weekly records across 1,122 shows. We combined them into one weekly total for the whole "
        "Broadway market and forecast next week's total revenue."
    )
    st.subheader("Why it matters")
    st.write(
        "Producers set ticket prices, budgets and closing dates before they know how many tickets will sell. "
        "Broadway follows a strong yearly rhythm, so a reliable forecast helps them plan for strong and weak "
        "weeks instead of reacting after the fact."
    )
    st.subheader("How we did it and what we found")
    st.write(
        "We studied how revenue, attendance and prices move through the year, then compared forecasting "
        "methods on four years of data the models never saw. Revenue peaks the week between Christmas and "
        f"New Year's, at {week_idx.loc[31, 'gross_idx'] - 100:.0f}% above an average week, and is lowest in "
        "September. SARIMAX, a time-series model built for trends and yearly cycles, forecast best, missing an "
        f"average week by about {money(m.loc['SARIMAX', 'MAE'], 1)}. That's "
        f"{m.loc['SARIMAX', 'MAE_vs_last_week_pct']:.0f}% better than assuming next week matches this week. "
        "It's least accurate around the holidays, so budgets need extra room in December and January."
    )
    st.info("Data source: Playbill weekly grosses compiled by Alex Cookson (tacookson/data on GitHub). "
            "The data ends on March 1, 2020, just before COVID-19 closed Broadway. The 2019–20 season is "
            "incomplete, so it is left out of the seasonal averages.")

# --------------------------------------------------------------------------
# Tab 2: Descriptive analytics
# --------------------------------------------------------------------------
with tab2:
    st.caption("Seasonal charts use the 34 complete seasons (1985–86 to 2018–19). A season starts the week "
               "after the Tony Awards in June. An index of 100 means an average week for that season.")

    # 1. Growth by season
    st.subheader("1. Broadway revenue has grown about fourfold since 1985")
    s = (by_season / 1e6).reset_index()
    fig = go.Figure(go.Bar(x=s["season"], y=s["real_gross"], marker_color=RED,
                           marker_line_width=0,
                           hovertemplate="%{x}: $%{y:.1f}M per week<extra></extra>"))
    first, last = s.iloc[0], s.iloc[-1]
    for row in (first, last):
        fig.add_annotation(x=row["season"], y=row["real_gross"], text=f"${row['real_gross']:.1f}M",
                           showarrow=False, yshift=12, font=dict(size=12, color=INK))
    style(fig, y_title="Avg weekly gross ($M, March 2020 dollars)", legend=False)
    fig.update_xaxes(type="category", tickangle=-45, dtick=3)
    st.plotly_chart(fig, width="stretch")
    caption(
        f"After adjusting for inflation, an average Broadway week grossed ${first['real_gross']:.1f}M in "
        f"{first['season']} and ${last['real_gross']:.1f}M in {last['season']}, about "
        f"{last['real_gross'] / first['real_gross']:.0f}× more. Because the long-run level keeps rising, the "
        "seasonal charts below compare each week with the average week of its own season rather than "
        "with raw dollars."
    )

    # 2. Month vs average
    st.subheader("2. December and April are the strongest months; September is the weakest")
    mg = monthly["gross_idx"] - 100
    fig = go.Figure(go.Bar(
        x=MONTHS, y=mg.values, marker_color=[RED if v >= 0 else BLUE for v in mg.values],
        text=[f"{v:+.1f}%" for v in mg.values], textposition="outside", cliponaxis=False,
        textfont=dict(color=INK), hovertemplate="%{x}: %{y:+.1f}% vs. an average week<extra></extra>"))
    fig.add_hline(y=0, line_color=INK, line_width=1)
    style(fig, y_title="Gross vs. an average week (%)", legend=False)
    st.plotly_chart(fig, width="stretch")
    caption(
        f"December weeks gross {mg.loc[12]:+.1f}% and April weeks {mg.loc[4]:+.1f}% compared with an average "
        f"week of the same season, while September falls to {mg.loc[9]:+.1f}%. Holiday crowds lift December, "
        "and April gains mostly from more performances as new shows open ahead of the Tony Awards."
    )

    # 3. Week of season
    st.subheader("3. Week by week, the Christmas-to-New-Year's week stands far above the rest")
    w = week_idx.copy()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=w.index, y=w["gross_idx"], name="Gross index (weekly)",
                             line=dict(color=MUTED, width=1.5),
                             hovertemplate="Week %{x}: %{y:.0f}<extra>Gross</extra>"))
    fig.add_trace(go.Scatter(x=w.index, y=w["gross_idx"].rolling(4, center=True).mean(),
                             name="Gross, 4-week average", line=dict(color=RED, width=2.5),
                             hovertemplate="Week %{x}: %{y:.0f}<extra>Gross, 4-wk avg</extra>"))
    fig.add_trace(go.Scatter(x=w.index, y=w["seats_idx"].rolling(4, center=True).mean(),
                             name="Attendance, 4-week average", line=dict(color=BLUE, width=2.5, dash="dash"),
                             hovertemplate="Week %{x}: %{y:.0f}<extra>Attendance, 4-wk avg</extra>"))
    fig.add_hline(y=100, line_color=INK, line_width=1)
    fig.add_annotation(x=31, y=w.loc[31, "gross_idx"], text=f"Week 31: +{w.loc[31, 'gross_idx'] - 100:.0f}%",
                       showarrow=True, arrowhead=0, ax=40, ay=-10, font=dict(color=INK))
    style(fig, y_title="Seasonal index (100 = average week)",
          x_title="Week of season (week 1 = first week after the Tony Awards)")
    st.plotly_chart(fig, width="stretch")
    low_fall = w.loc[10:20, "gross_idx"].idxmin()
    caption(
        f"Week 31, the week between Christmas and New Year's, grosses {w.loc[31, 'gross_idx'] - 100:+.0f}% "
        f"over an average week, the single biggest week of the season. The two slumps are mid-September "
        f"(week {low_fall}, about {w.loc[low_fall, 'gross_idx'] - 100:+.0f}%) and late January through "
        "February, after the holiday visitors leave. Gross and attendance move together most of the year, "
        "but at year-end gross pulls ahead, a sign that ticket prices rise."
    )

    # 4. Attendance vs price by month
    st.subheader("4. Attendance swings far more than ticket prices")
    att, price = monthly["seats_idx"] - 100, monthly["price_idx"] - 100
    fig = go.Figure()
    fig.add_trace(go.Bar(x=MONTHS, y=att.values, name="Attendance", marker_color=BLUE,
                         hovertemplate="%{x}: %{y:+.1f}%<extra>Attendance</extra>"))
    fig.add_trace(go.Bar(x=MONTHS, y=price.values, name="Average ticket price", marker_color=GOLD,
                         hovertemplate="%{x}: %{y:+.1f}%<extra>Avg ticket price</extra>"))
    fig.add_hline(y=0, line_color=INK, line_width=1)
    style(fig, y_title="vs. season average (%)")
    fig.update_layout(barmode="group", bargroupgap=0.08)
    st.plotly_chart(fig, width="stretch")
    cap_gap = overall_capacity - monthly.loc[9, "avg_capacity"] * 100
    caption(
        f"Attendance ranges from {att.min():+.0f}% to {att.max():+.0f}% across the months, while the average "
        f"ticket price stays within a few percent of normal. December prices run about {price.loc[12]:.0f}% "
        "higher, which adds to the holiday peak. September's attendance drop "
        f"({att.loc[9]:+.0f}%) comes almost entirely from fewer shows running ({monthly.loc[9, 'shows_idx'] - 100:+.0f}%): "
        f"attendance per show is about normal ({monthly.loc[9, 'per_show_idx'] - 100:+.1f}%), and theaters are only "
        f"about {cap_gap:.1f} points emptier than the {overall_capacity:.0f}% average."
    )

    # 5. Holidays: revenue vs attendance index
    st.subheader("5. At the holidays, revenue rises more than attendance")
    hol = week_idx.loc[20:40].copy()
    typical_month = seasonal[seasonal["week_number"].between(20, 40)].groupby("week_number")["week_ending"] \
        .agg(lambda d: d.dt.strftime("%b %d").mode().iloc[0])
    labels = [f"Wk {i}<br>~{typical_month.loc[i]}" for i in hol.index]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hol.index, y=hol["gross_idx"], name="Revenue index", mode="lines+markers",
                             line=dict(color=RED, width=2.5), marker=dict(size=8),
                             customdata=labels, hovertemplate="%{customdata}: %{y:.0f}<extra>Revenue</extra>"))
    fig.add_trace(go.Scatter(x=hol.index, y=hol["seats_idx"], name="Attendance index", mode="lines+markers",
                             line=dict(color=BLUE, width=2.5, dash="dash"), marker=dict(size=8),
                             customdata=labels, hovertemplate="%{customdata}: %{y:.0f}<extra>Attendance</extra>"))
    fig.add_hline(y=100, line_color=INK, line_width=1)
    style(fig, y_title="Seasonal index (100 = average week)", x_title="Week of season (typical week-ending date)")
    fig.update_xaxes(tickmode="array", tickvals=list(hol.index)[::2], ticktext=labels[::2])
    st.plotly_chart(fig, width="stretch")
    caption(
        f"From Thanksgiving through New Year's, the revenue index climbs to {hol['gross_idx'].max():.0f} while "
        f"attendance peaks at {hol['seats_idx'].max():.0f}, so each seat sold is worth more at year-end. "
        "Higher holiday prices, not just bigger crowds, create the December peak, and both lines drop below "
        "average once January arrives."
    )

    # 6. Boxplot by month
    st.subheader("6. Individual weeks vary a lot, especially in December and January")
    fig = go.Figure()
    for i, name in enumerate(MONTHS, start=1):
        fig.add_trace(go.Box(y=seasonal.loc[seasonal["month"] == i, "gross_idx"], name=name,
                             marker=dict(color=RED, size=5, opacity=0.7), line=dict(color=RED, width=1.5),
                             fillcolor="rgba(168, 38, 47, 0.12)", boxpoints="outliers"))
    fig.add_hline(y=100, line_color=INK, line_width=1)
    style(fig, height=420, y_title="Weekly seasonal index (100 = average week)", legend=False)
    st.plotly_chart(fig, width="stretch")
    caption(
        "For most months the middle 50% of weeks (the boxes) sit near 100, an average week. December and "
        "January have strong high outliers, the Christmas and New Year's weeks, which reach far above the rest "
        "of their month. That spread is why monthly averages can't predict individual weeks, and why our "
        "forecasting models work week by week."
    )

# --------------------------------------------------------------------------
# Tab 3: Model performance
# --------------------------------------------------------------------------
with tab3:
    st.markdown(
        "Every forecast is **one week ahead** and uses only information known before that week. "
        "Models were trained on data before 2013, settings were chosen with expanding-window validation on "
        "2013, 2014 and 2015, and each model was scored once on the **final holdout: 2016-04-03 to 2020-03-01 "
        "(204 weeks)**."
    )

    st.subheader("Comparison on the 204-week holdout")
    table = metrics.copy()
    table["MAE"] = table["MAE"].map(money)
    table["RMSE"] = table["RMSE"].map(money)
    table["R²"] = metrics["R2"].map(lambda v: f"{v:.2f}")
    table["MAE vs. 'same as last week'"] = [
        "reference" if r.model == "Same as last week" else f"{r.MAE_vs_last_week_pct:+.1f}%"
        for r in metrics.itertuples()]
    table = table.rename(columns={"model": "Model", "MAE": "MAE (avg miss)", "RMSE": "RMSE"})
    st.dataframe(table[["Model", "MAE (avg miss)", "RMSE", "R²", "MAE vs. 'same as last week'"]],
                 hide_index=True, width="stretch")
    st.caption("MAE = mean absolute error, the average size of a miss. RMSE = root mean squared error, "
               "which penalizes big misses more. R² = share of week-to-week variation explained (1 is perfect).")

    order = metrics.sort_values("MAE", ascending=False)
    fig = go.Figure(go.Bar(
        y=order["model"], x=order["MAE"] / 1e6, orientation="h",
        marker_color=[RED if mdl == best else "#cbbfae" for mdl in order["model"]],
        text=[money(v) for v in order["MAE"]], textposition="outside", cliponaxis=False,
        textfont=dict(color=INK), hovertemplate="%{y}: $%{x:.2f}M<extra></extra>"))
    style(fig, height=300, x_title="Mean absolute error, $M (lower is better)", legend=False)
    st.plotly_chart(fig, width="stretch")

    st.subheader("Predicted vs. actual, holdout weeks")
    choices = ["SARIMAX", "Linear regression", "Random forest", "Same as last week", "Same week last year"]
    picked = st.multiselect("Models to show", choices, default=["SARIMAX"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=test["week_ending"], y=test["actual"] / 1e6, name="Actual",
                             line=dict(color=INK, width=2),
                             hovertemplate="$%{y:.2f}M<extra>Actual</extra>"))
    dashes = {"Same as last week": "dot", "Same week last year": "dash"}
    for name in picked:
        fig.add_trace(go.Scatter(x=test["week_ending"], y=test[name] / 1e6, name=name,
                                 line=dict(color=MODEL_COLORS[name], width=2, dash=dashes.get(name, "solid")),
                                 hovertemplate=f"$%{{y:.2f}}M<extra>{name}</extra>"))
    style(fig, height=420, y_title="Weekly Broadway gross ($M)")
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(fig, width="stretch")
    err = test["actual"] - test["SARIMAX"]
    peaks = test.loc[test["week_ending"].dt.month.isin([12, 1])]
    top = test.nlargest(4, "actual")
    st.warning(
        "**Holiday peaks are underpredicted.** In the four biggest holdout weeks (all at year-end), SARIMAX "
        f"came in {money((top['actual'] - top['SARIMAX']).mean())} too low on average. Forecasts are most "
        "reliable outside December and January."
    )

    st.subheader("SARIMAX error by month")
    bm = by_month.set_index("month").reindex(range(1, 13))
    fig = go.Figure()
    fig.add_trace(go.Bar(x=MONTHS, y=bm["mean_abs_error"] / 1e6, name="Average miss (absolute)",
                         marker_color=RED, hovertemplate="%{x}: $%{y:.2f}M<extra>Average miss</extra>"))
    fig.add_trace(go.Bar(x=MONTHS, y=bm["mean_error"] / 1e6, name="Average error (actual − forecast)",
                         marker_color=BLUE, hovertemplate="%{x}: $%{y:+.2f}M<extra>Actual − forecast</extra>"))
    fig.add_hline(y=0, line_color=INK, line_width=1)
    style(fig, y_title="$M")
    fig.update_layout(barmode="group", bargroupgap=0.08)
    st.plotly_chart(fig, width="stretch")
    worst = bm["mean_abs_error"].idxmax()
    caption(
        f"SARIMAX's largest average miss is in {MONTHS[worst - 1]}, about {money(bm.loc[worst, 'mean_abs_error'], 1)} "
        f"per week, mostly from overshooting as revenue drops sharply after New Year's. December forecasts run "
        f"about {money(bm.loc[12, 'mean_error'], 1)} too low on average (a positive blue bar means actual revenue "
        "beat the forecast), so holiday budgets need extra room."
    )

    st.subheader("Best hyperparameters for each model")
    hp_rows = [
        ("SARIMAX (selected)",
         "order (1,1,1), seasonal_order (1,0,0,52), log revenue, calendar + holiday exog "
         "(week/month sin & cos, Christmas, New Year's, Thanksgiving), enforce_stationarity=False, "
         "enforce_invertibility=False"),
        ("Linear regression", "StandardScaler + ordinary least squares (no tuning)"),
        ("Random forest", "n_estimators=200, max_depth=12, min_samples_leaf=2, random_state=42. "
                          "Chosen from (max_depth, min_samples_leaf) = (6,5), (12,2) and (None,2)"),
        ("Baselines", "'Same as last week' and 'same week last year' (fixed rules, nothing to tune)"),
    ]
    st.markdown("| Model | Best settings |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in hp_rows))
    with st.expander("Features used by linear regression and random forest"):
        st.markdown(
            "- **Lagged revenue:** `gross_lag_1`, `gross_lag_2`, `gross_lag_4`, `gross_lag_52`\n"
            "- **Rolling means:** `gross_mean_4`, `gross_mean_13`, `gross_change_1`\n"
            "- **Last week's activity:** `shows_lag_1`, `performances_lag_1`, `seats_sold_lag_1`\n"
            "- **Calendar:** `week_sin`, `week_cos`, `month_sin`, `month_cos`, `time_years`"
        )
    with st.expander("Validation results (mean of 2013, 2014 and 2015)"):
        v = val.groupby("model")[["MAE", "RMSE", "R2"]].mean().sort_values("MAE").reset_index()
        v["MAE"], v["RMSE"], v["R2"] = v["MAE"].map(money), v["RMSE"].map(money), v["R2"].map(lambda x: f"{x:.2f}")
        st.dataframe(v.rename(columns={"model": "Model", "R2": "R²"}), hide_index=True, width="stretch")

# --------------------------------------------------------------------------
# Tab 4: Interactive prediction
# --------------------------------------------------------------------------
with tab4:
    st.info("**Historical demo.** The data ends on March 1, 2020, so these are not forecasts for today. "
            "The models were trained once and saved; this page only loads them.")
    model_name = st.radio("Model", ["SARIMAX", "Linear regression", "Random forest"], horizontal=True)

    if model_name == "SARIMAX":
        st.markdown("SARIMAX forecasts from recent history rather than a few inputs. The saved model has seen "
                    "every week through **March 1, 2020**; pick how far ahead to look.")
        horizon = st.slider("Weeks ahead", 1, 12, 1)
        future = pd.date_range(pd.Timestamp(meta["data_end"]) + pd.Timedelta(days=7), periods=horizon, freq="7D")
        exog = calendar_row(future).join(holiday_flags(future))[meta["sarimax_exog"]]
        fc = np.exp(models["SARIMAX"].get_forecast(horizon, exog=exog).predicted_mean.to_numpy())
        out = pd.DataFrame({"week_ending": future, "forecast": fc,
                            "low": fc - BAND_HALF, "high": fc + BAND_HALF})

        c1, c2 = st.columns([1, 2])
        with c1:
            st.metric(f"Week ending {future[0]:%b %d, %Y}", money(fc[0]))
            st.markdown(f"Planning band: **{money(fc[0] - BAND_HALF)} to {money(fc[0] + BAND_HALF)}** "
                        f"(±{money(BAND_HALF)})")
            if horizon > 1:
                st.metric(f"Week ending {future[-1]:%b %d, %Y}", money(fc[-1]))
            st.caption(f"The ±{money(BAND_HALF)} band is the 90th percentile of SARIMAX's one-week-ahead "
                       f"misses in validation (2013–2015). It covered {meta['band_coverage_pct']:.1f}% of "
                       "holdout weeks. Forecasts further out are less certain than the band suggests, since "
                       "the band was measured on one-week-ahead misses.")
        with c2:
            hist = weekly.dropna(subset=["gross_grid"]).tail(26)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=hist["week_ending"], y=hist["gross_grid"] / 1e6, name="Actual",
                                     line=dict(color=INK, width=2),
                                     hovertemplate="$%{y:.2f}M<extra>Actual</extra>"))
            fig.add_trace(go.Scatter(x=[hist["week_ending"].iloc[-1], out["week_ending"].iloc[0]],
                                     y=[hist["gross_grid"].iloc[-1] / 1e6, out["forecast"].iloc[0] / 1e6],
                                     mode="lines", line=dict(color=RED, width=1.5, dash="dot"),
                                     showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(
                x=out["week_ending"], y=out["forecast"] / 1e6, name="SARIMAX forecast ± planning band",
                mode="lines+markers", line=dict(color=RED, width=2.5), marker=dict(size=9),
                error_y=dict(type="constant", value=BAND_HALF / 1e6, color=RED, thickness=1.5, width=6),
                customdata=np.c_[out["low"] / 1e6, out["high"] / 1e6],
                hovertemplate="$%{y:.2f}M (band $%{customdata[0]:.2f}M to $%{customdata[1]:.2f}M)"
                              "<extra>Forecast</extra>"))
            style(fig, height=380, y_title="Weekly Broadway gross ($M)")
            fig.update_layout(hovermode="x unified")
            st.plotly_chart(fig, width="stretch")
        tbl = out.assign(**{"Week ending": out["week_ending"].dt.strftime("%Y-%m-%d"),
                            "Forecast": out["forecast"].map(money),
                            "Low": out["low"].map(money), "High": out["high"].map(money)})
        st.dataframe(tbl[["Week ending", "Forecast", "Low", "High"]], hide_index=True, width="stretch")

    else:
        st.markdown("Set a few key inputs. Everything else is held at its average over the holdout period "
                    "(April 2016 to March 2020).")
        lag1_default = float(means["gross_lag_1"]) / 1e6
        c1, c2, c3 = st.columns(3)
        week = c1.slider("Week of the year", 1, 52, 10,
                         help="Sets the week and month calendar features")
        last_rev = c2.slider("Last week's revenue ($M)", 15.0, 60.0, round(lag1_default, 1), 0.5,
                             help="Also sets the 2- and 4-week lags and the 4- and 13-week means to this value "
                                  "(steady recent revenue, so the 1-week change is 0)")
        shows = c3.slider("Shows running last week", 20, 42, int(round(means["shows_lag_1"])))

        def build_row(week_of_year: int) -> pd.DataFrame:
            row = dict(means)
            date = sunday_of_iso_week(week_of_year)
            cal = calendar_row(pd.DatetimeIndex([date])).iloc[0]
            for k in ("week_sin", "week_cos", "month_sin", "month_cos"):
                row[k] = float(cal[k])
            rev = last_rev * 1e6
            for k in ("gross_lag_1", "gross_lag_2", "gross_lag_4", "gross_mean_4", "gross_mean_13"):
                row[k] = rev
            row["gross_change_1"] = 0.0
            row["shows_lag_1"] = shows
            return pd.DataFrame([row])[FEATURES]

        model = models[model_name]
        pred = float(model.predict(build_row(week))[0])
        curve = model.predict(pd.concat([build_row(w) for w in range(1, 53)], ignore_index=True))

        r1, r2 = st.columns([1, 2])
        with r1:
            st.metric(f"Predicted revenue next week ({model_name})", money(pred),
                      delta=f"{(pred / (last_rev * 1e6) - 1) * 100:+.1f}% vs. last week")
            st.caption(f"Week {week} falls in {sunday_of_iso_week(week):%B}. Held at holdout averages: "
                       f"revenue 52 weeks ago ({money(means['gross_lag_52'])}), performances "
                       f"({means['performances_lag_1']:.0f}), seats sold ({means['seats_sold_lag_1']:,.0f}) "
                       f"and the long-run trend.")
            st.caption(f"Holdout accuracy for {model_name}: average miss {money(m.loc[model_name, 'MAE'])}.")
        with r2:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=list(range(1, 53)), y=curve / 1e6, name="Prediction for each week",
                                     line=dict(color=MODEL_COLORS[model_name], width=2.5),
                                     hovertemplate="Week %{x}: $%{y:.2f}M<extra></extra>"))
            fig.add_trace(go.Scatter(x=[week], y=[pred / 1e6], mode="markers", name="Selected week",
                                     marker=dict(color=INK, size=12, line=dict(color="#FFF9F0", width=2)),
                                     hovertemplate="Week %{x}: $%{y:.2f}M<extra>Selected</extra>"))
            fig.add_hline(y=last_rev, line_color=MUTED, line_dash="dot",
                          annotation_text="Last week's revenue", annotation_position="bottom right")
            style(fig, height=360, y_title="Predicted next-week gross ($M)", x_title="Week of the year")
            lo = min(curve.min() / 1e6, last_rev)
            hi = max(curve.max() / 1e6, last_rev)
            fig.update_yaxes(range=[lo * 0.8, hi * 1.2])
            st.plotly_chart(fig, width="stretch")
        st.caption("The line shows what this model predicts for every week of the year with the same inputs, "
                   "so you can see how much the calendar alone moves the forecast.")

st.divider()
st.caption("Built with Streamlit. Models are trained once by train_and_save.py and loaded here; "
           "the app never retrains. Data: Playbill via Alex Cookson.")
