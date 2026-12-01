"""Broadway Box Office Seasonality: Team 7, BANA 212.

A planning guide for producers, built on 35 years of weekly Broadway grosses.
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

import ui
from ui import BLUSH, INK, MUTED, PAPER, RED, RULE, SAND, TAUPE

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MODEL_NAMES = ["SARIMAX", "Linear regression", "Random forest", "Same as last week", "Same week last year"]

st.set_page_config(page_title="Broadway Box Office Seasonality", page_icon="🎟️", layout="wide")
ui.inject_css()


# --------------------------------------------------------------------------
# Load saved files (nothing is trained here)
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

BAND_HALF = meta["band_halfwidth"]
WEEKS_PER_YEAR = meta["weeks_per_year"]
TIME_ORIGIN = pd.Timestamp(meta["time_origin"])
FEATURES = meta["features"]


# --------------------------------------------------------------------------
# Derived tables (all computed from the saved CSVs)
# --------------------------------------------------------------------------
@st.cache_data
def seasonal_tables(weekly: pd.DataFrame):
    s = weekly[weekly["complete"] == True].copy()  # noqa: E712 (column holds True/False/NaN)
    s["month"] = s["month"].astype(int)
    s["week_number"] = s["week_number"].astype(int)
    s["capacity"] = s["avg_capacity"] * 100
    s["iso_week"] = s["week_ending"].dt.isocalendar().week.astype(int)
    agg = dict(gross=("gross_idx", "mean"), att=("seats_idx", "mean"), price=("price_idx", "mean"),
               shows=("shows_idx", "mean"), per_show=("per_show_idx", "mean"), capacity=("capacity", "mean"),
               n_shows=("shows", "mean"))
    month = s.groupby("month").agg(**agg)
    week = s[s["week_number"] <= 52].groupby("week_number").agg(
        **agg, date=("week_ending", lambda d: d.dt.strftime("%b %d").mode().iloc[0]))
    for t in (month, week):
        for c in ("gross", "att", "price", "shows", "per_show"):
            t[c] = t[c] - 100
    season = s.groupby(["season", "season_start"])["real_gross"].mean().reset_index()
    iso_to_season_week = s.groupby("iso_week")["week_number"].agg(lambda x: int(x.mode().iloc[0]))
    return s, month, week, season, iso_to_season_week


seasonal, monthly, wk, by_season, ISO_TO_SEASON_WEEK = seasonal_tables(weekly)
OVERALL_CAP = seasonal["capacity"].mean()
m = metrics.set_index("model")
BEST = m["MAE"].idxmin()


def money(x: float, digits: int = 2) -> str:
    return f"${x / 1e6:,.{digits}f}M"


def pct(x: float, digits: int = 0) -> str:
    return f"{x:+.{digits}f}%"


def zone(g: float) -> str:
    if g >= 15:
        return "Peak"
    if g >= 5:
        return "Strong"
    if g > -5:
        return "Typical"
    if g > -15:
        return "Soft"
    return "Slump"


def moves_for_week(r: pd.Series) -> list[str]:
    """Plain-language planning notes for one week of the season, from the averages."""
    out = []
    if r["gross"] >= 15:
        out.append(f"Peak demand: Broadway grosses {pct(r['gross'])} vs. an average week and tickets already "
                   f"sell {pct(r['price'])} higher. Price at the top of your range and hold back discounts.")
    if r["capacity"] >= 83 and r["price"] < 3 and r["gross"] < 15:
        out.append(f"Houses run {r['capacity']:.0f}% full, among the fullest of the year, but prices are nearly "
                   f"flat ({pct(r['price'], 1)}). There is room to test higher prices.")
    if r["capacity"] < 77:
        out.append(f"Theaters run only {r['capacity']:.0f}% full (average {OVERALL_CAP:.0f}%). This is where "
                   "discounts and marketing have the most empty seats to fill.")
    if r["shows"] <= -10 and r["per_show"] >= -1:
        out.append(f"The market is down mainly because {abs(r['shows']):.0f}% fewer shows are running. Shows that "
                   f"stay open draw about their usual crowd ({pct(r['per_show'], 1)} per show).")
    if r["shows"] >= 15:
        out.append(f"Crowded field: {pct(r['shows'])} more shows than average compete for the audience, so each "
                   f"show draws {pct(r['per_show'], 1)} vs. usual.")
    if r["gross"] <= -15 and not any("Theaters run only" in o for o in out):
        out.append("A slow week for the whole market. Plan cash flow for lower grosses.")
    if not out:
        out.append("A fairly typical week: standard pricing, no special action needed.")
    return out[:3]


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
    """Same holiday flags as train_and_save.py (week = Monday to the Sunday week-ending date)."""
    rows = []
    for end in dates:
        days = pd.date_range(end - pd.Timedelta(days=6), end)
        rows.append({
            "christmas": int(any((d.month, d.day) == (12, 25) for d in days)),
            "new_year": int(any((d.month, d.day) == (1, 1) for d in days)),
            "thanksgiving": int(any(d.month == 11 and d.dayofweek == 3 and 22 <= d.day <= 28 for d in days)),
        })
    return pd.DataFrame(rows, index=dates)


def season_week_of(date: pd.Timestamp) -> int:
    iso = int(date.isocalendar()[1])
    if iso in ISO_TO_SEASON_WEEK.index:
        return int(ISO_TO_SEASON_WEEK.loc[iso])
    nearest = ISO_TO_SEASON_WEEK.index[np.argmin(np.abs(ISO_TO_SEASON_WEEK.index - iso))]
    return int(ISO_TO_SEASON_WEEK.loc[nearest])


# --------------------------------------------------------------------------
# Header: the ticket
# --------------------------------------------------------------------------
ui.html(f"""
<div class="ticket">
  <div class="main">
    <div class="kicker">BANA 212 · Data and Programming for Analytics</div>
    <h1>Broadway Box Office<br>Seasonality</h1>
    <div class="sub">A planning guide for producers: seasonal patterns and next-week revenue forecasts, 1985–2020</div>
    <div class="names">Brandt Tabula · Celine Sun · Huong Le · Mikhail Orlov</div>
  </div>
  <div class="stub">
    <div class="stat"><div class="k">Team</div><div class="v">7</div></div>
    <div class="stat"><div class="k">Seasons</div><div class="v">{len(by_season)}</div></div>
    <div class="stat"><div class="k">Shows</div><div class="v">1,122</div></div>
  </div>
</div>
""")

tab1, tab2, tab3, tab4 = st.tabs(["01 · Executive summary", "02 · Descriptive analytics",
                                  "03 · Model performance", "04 · Interactive prediction"])

peak = wk.loc[31]
feb = wk.loc[34:37]
summer = monthly.loc[[7, 8]]
spring = monthly.loc[[4, 5]]
bm = by_month.set_index("month").reindex(range(1, 13))

# ==========================================================================
# 01 Executive summary
# ==========================================================================
with tab1:
    ui.section_head("Executive summary", "The calendar is the one thing you can plan around",
                    "Producers set prices, budgets and closing dates before they know what will sell. "
                    "Thirty-five years of box office data show when the audience comes, what they pay, "
                    "and how far ahead revenue can be predicted.", first=True)

    ui.cards([
        {"tag": "The data and what we predict",
         "body": "We used Playbill's weekly box office reports for every Broadway show from 1985 to March 2020: "
                 "47,524 weekly records across 1,122 shows. We combined them into one weekly total for the whole "
                 "Broadway market and forecast <b>next week's total revenue</b>."},
        {"tag": "Why it matters",
         "body": "Producers set ticket prices, budgets and closing dates before they know how many tickets will "
                 "sell. Broadway follows a strong yearly rhythm, so a reliable forecast helps them plan for strong "
                 "and weak weeks instead of reacting after the fact."},
        {"tag": "How we did it and what we found",
         "body": "We studied how revenue, attendance and prices move through the year, then compared forecasting "
                 "methods on four years of data the models never saw. Revenue peaks the week between Christmas "
                 f"and New Year's, at <span class='hl'>{peak['gross']:.0f}%</span> above an average week, and is "
                 "lowest in September. SARIMAX, a time-series model built for trends and yearly cycles, forecast "
                 f"best, missing an average week by about <span class='hl'>{money(m.loc['SARIMAX', 'MAE'], 1)}</span>. "
                 f"That's {m.loc['SARIMAX', 'MAE_vs_last_week_pct']:.0f}% better than assuming next week matches "
                 "this week. It's least accurate around the holidays, so budgets need extra room in December and "
                 "January."},
    ], cols="g3")

    ui.section_head("By the numbers", "Four numbers to plan a season around", small=True)
    ui.stats([
        (f"+{peak['gross']:.0f}%", "gross in the Christmas-to-New Year's week vs. an average week"),
        (f"{feb['capacity'].min():.0f}%", "full: theaters in early February, the emptiest houses of the year"),
        (money(m.loc["SARIMAX", "MAE"], 1), "average weekly miss of our best forecast (SARIMAX)"),
        (f"±{money(BAND_HALF, 1)}", f"weekly planning band; it covered {meta['band_coverage_pct']:.0f}% of test weeks"),
    ])

    ui.section_head("Takeaways", "What this means for producers",
                    "Each move below comes straight from the Broadway-wide weekly averages in this app. "
                    "Individual shows vary, so treat these as the market backdrop for your own numbers.")
    ui.cards([
        {"tag": "Thanksgiving to New Year's", "title": "Price the holidays",
         "body": f"Christmas to New Year's grosses <span class='hl'>{pct(peak['gross'])}</span> vs. an average week, "
                 f"with houses <span class='hl'>{peak['capacity']:.0f}%</span> full and tickets "
                 f"<span class='hl'>{pct(peak['price'])}</span> higher. Thanksgiving and early December also run "
                 f"{wk.loc[26:28, 'gross'].min():.0f}–{wk.loc[26:28, 'gross'].max():.0f}% above average. "
                 "Hold back discounts in these weeks."},
        {"tag": "Late January to February", "title": "Aim discounts at the real slump",
         "body": f"After the holidays each show sells up to <span class='hl'>{abs(feb['per_show'].min()):.0f}%</span> "
                 f"fewer seats than usual and theaters drop to about "
                 f"<span class='hl'>{feb['capacity'].min():.0f}%</span> full. That's where discounts and marketing "
                 "have the most empty seats to fill."},
        {"tag": "September", "title": "Don't panic-discount in September",
         "body": f"Broadway grosses <span class='hl'>{pct(monthly.loc[9, 'gross'])}</span> in September, but mostly "
                 f"because {abs(monthly.loc[9, 'shows']):.0f}% fewer shows are running after summer closings. "
                 f"Shows that stay open draw about their usual crowd ({pct(monthly.loc[9, 'per_show'], 1)} per show), "
                 "partly because weaker shows have already closed."},
        {"tag": "July and August", "title": "Test higher summer prices",
         "body": f"Summer houses are the fullest outside the holidays (<span class='hl'>"
                 f"{summer['capacity'].min():.0f}–{summer['capacity'].max():.0f}%</span>), with fewer shows competing, "
                 f"yet prices sit only {summer['price'].min():.0f}–{summer['price'].max():.0f}% above average. "
                 "Demand appears to support testing higher summer prices."},
        {"tag": "April and May", "title": "Expect a crowded spring",
         "body": f"April and May draw the most people (<span class='hl'>{pct(spring.loc[4, 'att'])}</span> and "
                 f"<span class='hl'>{pct(spring.loc[5, 'att'])}</span> attendance), but "
                 f"{spring['shows'].min():.0f}–{spring['shows'].max():.0f}% more shows run before the Tonys, so each "
                 f"show averages slightly fewer seats ({pct(spring['per_show'].mean(), 1)}). "
                 "Budget marketing to stand out."},
        {"tag": "Every week", "title": "Budget with a buffer",
         "body": f"The forecast misses by about <span class='hl'>{money(m.loc['SARIMAX', 'MAE'], 1)}</span> a week. "
                 f"Plan for <span class='hl'>±{money(BAND_HALF, 1)}</span>, and more in January (average miss "
                 f"{money(bm.loc[1, 'mean_abs_error'], 1)}) and December, when forecasts run "
                 f"{money(bm.loc[12, 'mean_error'], 1)} low on average."},
    ], cols="g3", style="plain")

    ui.html('<div class="section"></div>')
    ui.html('<div class="banner"><b>About the data</b><br>Playbill weekly grosses compiled by Alex Cookson. '
            'The data ends on March 1, 2020, just before COVID-19 closed Broadway; the partial 2019–20 season is '
            'left out of the seasonal averages. Seasonal figures are Broadway-wide averages over 34 complete '
            'seasons, adjusted for inflation to March 2020 dollars.</div>')

# ==========================================================================
# 02 Descriptive analytics
# ==========================================================================
with tab2:
    ui.section_head("Descriptive analytics", "The Broadway year, week by week",
                    "Season weeks start after the Tony Awards in early June. 0% is an average week of the same "
                    "season, so the patterns hold even as prices and attendance grow over time.", first=True)

    # ---- Season planner ----
    ui.section_head("Season planner", "Look up any week of the season", small=True)
    labels = [f"Wk {i} · {wk.loc[i, 'date']}" for i in wk.index]
    pick = st.select_slider("Week of the season (typical week-ending date)", options=labels, value=labels[30])
    w_sel = labels.index(pick) + 1
    r = wk.loc[w_sel]
    z = zone(r["gross"])

    def kv(label: str, value: str) -> str:
        return (f'<div><div class="kv">{label}</div>'
                f'<div style="font-size:1.25rem;font-weight:700;color:{INK}">{value}</div></div>')

    c1, c2 = st.columns([1.05, 1])
    with c1:
        ui.html(f"""
        <div class="card" style="height:100%">
          <div class="tag">Week {w_sel} · around {r['date']} · {z}</div>
          <div class="big {'red' if z in ('Peak', 'Strong') else ''}">{pct(r['gross'])}</div>
          <p style="margin-bottom:14px">Broadway gross vs. an average week of the season</p>
          <div class="kvgrid">
            {kv('Attendance', pct(r['att'], 1))}{kv('Avg ticket price', pct(r['price'], 1))}
            {kv('Shows running', pct(r['shows'], 1))}{kv('Seats per show', pct(r['per_show'], 1))}
            {kv('Houses full', f"{r['capacity']:.0f}%")}{kv('Typical shows open', f"{r['n_shows']:.0f}")}
          </div>
        </div>""")
    with c2:
        moves = "".join(f"<li style='margin-bottom:8px'>{t}</li>" for t in moves_for_week(r))
        ui.html(f"""<div class="move" style="height:100%;margin:0"><div class="tag">Producer moves for this week</div>
                   <ul style="margin:8px 0 0 0;padding-left:1.1rem;line-height:1.5;color:{INK}">{moves}</ul></div>""")

    zones = wk["gross"].map(zone)
    colors = [RED if g >= 15 else INK if g <= -15 else TAUPE for g in wk["gross"]]
    fig = go.Figure(go.Bar(
        x=wk.index, y=wk["gross"],
        marker=dict(color=colors, cornerradius=3,
                    line=dict(color=[RED if i == w_sel else "rgba(0,0,0,0)" for i in wk.index], width=2.5)),
        customdata=np.c_[wk["date"], zones],
        hovertemplate="Week %{x} (~%{customdata[0]}): %{y:+.1f}%<br>%{customdata[1]}<extra></extra>"))
    fig.add_hline(y=0, line_color=INK, line_width=1)
    fig.add_annotation(x=w_sel, y=max(r["gross"], 0), text=f"Week {w_sel}", showarrow=True, arrowhead=0,
                       ay=-26, ax=0, font=dict(family=ui.MONO, color=RED, size=12), arrowcolor=RED)
    ticks = [1, 14, 27, 40, 52]
    fig.update_xaxes(tickmode="array", tickvals=ticks, ticktext=[wk.loc[t, "date"] for t in ticks])
    ui.style(fig, height=300, legend=False, ypct=True)
    ui.plot(fig)
    ui.caption("Each bar is one week of the season: red bars are peak weeks (15% or more above average) and black "
               "bars are slumps (15% or more below). Pick a week with the slider to see whether a dip comes from "
               "fewer people, lower prices or fewer shows running, because each calls for a different response.")

    # ---- 1. Growth ----
    ui.section_head("Trend", "Weekly gross grew 4× after inflation",
                    "Average weekly gross, all shows combined, in March 2020 dollars", small=True)
    first, last = by_season.iloc[0], by_season.iloc[-1]
    fig = go.Figure(go.Scatter(
        x=by_season["season_start"], y=by_season["real_gross"] / 1e6, mode="lines", fill="tozeroy",
        fillcolor=BLUSH, line=dict(color=RED, width=3.5), customdata=by_season["season"],
        hovertemplate="%{customdata}: $%{y:.1f}M per week<extra></extra>"))
    fig.add_trace(go.Scatter(x=[first["season_start"], last["season_start"]],
                             y=[first["real_gross"] / 1e6, last["real_gross"] / 1e6], mode="markers+text",
                             marker=dict(color=RED, size=12),
                             text=[f"${first['real_gross'] / 1e6:.1f}M · {first['season']}",
                                   f"${last['real_gross'] / 1e6:.1f}M · {last['season']}"],
                             textposition=["bottom right", "top left"],
                             textfont=dict(family=ui.MONO, color=RED, size=13), hoverinfo="skip"))
    ui.style(fig, height=340, legend=False)
    fig.update_yaxes(tickprefix="$", ticksuffix="M", rangemode="tozero")
    ui.plot(fig)
    ui.caption(f"After adjusting for inflation, an average Broadway week grossed ${first['real_gross'] / 1e6:.1f}M in "
               f"{first['season']} and ${last['real_gross'] / 1e6:.1f}M in {last['season']}, about "
               f"{last['real_gross'] / first['real_gross']:.0f}× more. Because the overall level keeps rising, every "
               "seasonal chart below compares a week with the average week of its own season rather than with raw dollars.")
    ui.producer_move("Benchmark a show against its own season, not against old seasons. A week that looks big next "
                     "to the 1990s may still be below average today.")

    # ---- 2. Months ----
    ui.section_head("Seasonality · months", "December and April lead. September lags.",
                    f"Gross vs. an average week of the season, by month ({len(by_season)} seasons)", small=True)
    mg = monthly["gross"]
    hi = mg.nlargest(2).index.tolist()
    lo = mg.idxmin()
    colors = [RED if i in hi else INK if i == lo else TAUPE for i in mg.index]
    fig = go.Figure(go.Bar(
        x=MONTHS, y=mg.values, marker=dict(color=colors, cornerradius=4),
        text=[f"{v:+.1f}%" for v in mg.values], textposition="outside", cliponaxis=False,
        textfont=dict(family=ui.MONO, color=[RED if i in hi else INK for i in mg.index], size=13),
        hovertemplate="%{x}: %{y:+.1f}% vs. an average week<extra></extra>"))
    fig.add_hline(y=0, line_color=INK, line_width=1.2)
    ui.style(fig, height=360, legend=False, ypct=True)
    fig.update_yaxes(showgrid=False, showticklabels=False)
    ui.plot(fig)
    ui.caption(f"December weeks gross {mg.loc[12]:+.1f}% and April weeks {mg.loc[4]:+.1f}% compared with an average "
               f"week of the same season, while September falls to {mg.loc[9]:+.1f}%. Holiday visitors lift "
               "December, while April and May gain mostly from more shows and performances as productions open "
               "ahead of the Tony Awards.")
    ui.producer_move("Line up your biggest spend for the months that already sell. December demand comes from "
                     "visitors; spring demand is split across more shows, so it takes more marketing to stand out.")

    # ---- 3. Weeks ----
    ui.section_head("Seasonality · weeks", "Christmas to New Year's is the peak week",
                    "Gross vs. an average week, by week of the season (week 1 starts after the Tony Awards)",
                    small=True)
    fig = go.Figure()
    fig.add_vrect(x0=14, x1=18, fillcolor=SAND, line_width=0, layer="below")
    fig.add_vrect(x0=34, x1=37, fillcolor=SAND, line_width=0, layer="below")
    fig.add_trace(go.Scatter(x=wk.index, y=wk["gross"], mode="lines", line=dict(color=INK, width=2.6),
                             customdata=wk["date"], name="Gross vs. average",
                             hovertemplate="Week %{x} (~%{customdata}): %{y:+.1f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=[31], y=[peak["gross"]], mode="markers+text", marker=dict(color=RED, size=14),
                             text=[f"  +{peak['gross']:.0f}% above average"], textposition="middle right",
                             textfont=dict(family=ui.MONO, color=RED, size=13), hoverinfo="skip"))
    fig.add_hline(y=0, line_color=INK, line_width=1.2, line_dash="dash")
    for x, t in [(16, "Sept. slump"), (35.5, "Post-holiday slump")]:
        fig.add_annotation(x=x, y=wk["gross"].min() - 7, text=f"<b>{t}</b>", showarrow=False,
                           font=dict(family=ui.MONO, color=INK, size=12))
    fig.update_xaxes(tickmode="array", tickvals=[1, 14, 27, 40, 49], ticktext=["Jun", "Sep", "Dec", "Mar", "May"])
    ui.style(fig, height=380, legend=False, ypct=True)
    ui.plot(fig)
    ui.caption(f"Week 31, the week between Christmas and New Year's, grosses {pct(peak['gross'])} over an average "
               f"week, the single biggest week of the season. The two shaded slumps are mid-September (down to "
               f"{wk.loc[14:18, 'gross'].min():.0f}%) and late January into February (down to "
               f"{wk.loc[34:37, 'gross'].min():.0f}%), after summer tourists and then holiday visitors leave.")
    ui.producer_move("Plan the year around one peak week and two troughs. The post-holiday drop is the steeper "
                     "risk for a running show because it follows straight after the best week.")

    # ---- 4. Drivers ----
    ui.section_head("What drives it", "Crowds drive the swings. Prices barely move.",
                    "Attendance and average ticket price by month, vs. the season average", small=True)
    c1, c2 = st.columns([1.7, 1])
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Bar(x=MONTHS, y=monthly["att"], name="Attendance", marker=dict(color=TAUPE, cornerradius=3),
                             hovertemplate="%{x}: %{y:+.1f}%<extra>Attendance</extra>"))
        fig.add_trace(go.Bar(x=MONTHS, y=monthly["price"], name="Average ticket price",
                             marker=dict(color=RED, cornerradius=3),
                             hovertemplate="%{x}: %{y:+.1f}%<extra>Avg ticket price</extra>"))
        fig.add_hline(y=0, line_color=INK, line_width=1.2)
        ui.style(fig, height=380, ypct=True)
        fig.update_layout(barmode="group", bargroupgap=0.1)
        ui.plot(fig)
    with c2:
        ui.html(f"""
        <div class="card" style="margin-top:8px">
          <div class="tag">The gap</div>
          <div class="headline sm" style="color:{RED};margin:6px 0 2px 0">September</div>
          <p style="color:{INK};font-size:1.05rem">{abs(monthly.loc[9, 'att']):.0f}% fewer people, same price.
             Nearly all of it is fewer shows running ({pct(monthly.loc[9, 'shows'])}).</p>
          <div style="border-top:1.6px dashed {RED};margin:14px 0"></div>
          <div class="headline sm" style="color:{RED};margin:6px 0 2px 0">December</div>
          <p style="color:{INK};font-size:1.05rem">{monthly.loc[12, 'att']:.0f}% more people,
             {monthly.loc[12, 'price']:.0f}% higher price.</p>
        </div>""")
    cap_gap = OVERALL_CAP - monthly.loc[9, "capacity"]
    ui.caption(f"Attendance ranges from {monthly['att'].min():+.0f}% to {monthly['att'].max():+.0f}% across the months, "
               f"while the average ticket price stays within a few percent of normal; only December runs clearly higher "
               f"({pct(monthly.loc[12, 'price'])}). September's attendance drop ({pct(monthly.loc[9, 'att'])}) comes almost "
               f"entirely from fewer shows running ({pct(monthly.loc[9, 'shows'])}): attendance per show is about normal "
               f"({pct(monthly.loc[9, 'per_show'], 1)}), and theaters are only about {cap_gap:.1f} points emptier than the "
               f"{OVERALL_CAP:.0f}% average.")
    ui.producer_move("Prices go up for the holidays but barely move anywhere else. Price is the lever producers "
                     "control, so the flat months, especially full summer houses, are the place to experiment.")

    # ---- 5. Holidays ----
    ui.section_head("The holiday peak", "At year-end, price adds to the peak",
                    "Revenue and attendance index, November through early March (100 = average week)", small=True)
    hol = wk.loc[24:40]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hol.index, y=hol["gross"] + 100, name="Revenue index", mode="lines+markers",
                             line=dict(color=RED, width=3), marker=dict(size=8), customdata=hol["date"],
                             hovertemplate="Week %{x} (~%{customdata}): %{y:.0f}<extra>Revenue</extra>"))
    fig.add_trace(go.Scatter(x=hol.index, y=hol["att"] + 100, name="Attendance index", mode="lines+markers",
                             line=dict(color=TAUPE, width=3, dash="dash"), marker=dict(size=8, symbol="square"),
                             customdata=hol["date"],
                             hovertemplate="Week %{x} (~%{customdata}): %{y:.0f}<extra>Attendance</extra>"))
    fig.add_hline(y=100, line_color=INK, line_width=1.2, line_dash="dash")
    fig.add_annotation(x=31, y=peak["gross"] + 100, text="Revenue", showarrow=False, xshift=42,
                       font=dict(family=ui.MONO, color=RED, size=12))
    fig.add_annotation(x=31, y=peak["att"] + 100, text="Attendance", showarrow=False, xshift=50,
                       font=dict(family=ui.MONO, color=TAUPE, size=12))
    tv = list(range(24, 41, 3))
    fig.update_xaxes(tickmode="array", tickvals=tv, ticktext=[hol.loc[t, "date"] for t in tv])
    ui.style(fig, height=380)
    ui.plot(fig)
    ui.caption(f"From Thanksgiving through New Year's, the revenue index climbs to {hol['gross'].max() + 100:.0f} while "
               f"attendance peaks at {hol['att'].max() + 100:.0f}, so each seat sold is worth more at year-end. Higher "
               "holiday prices, not just bigger crowds, create the December peak, and both lines fall below average "
               "by mid-January.")
    ui.producer_move(f"Demand at the peak outruns supply: houses reach {peak['capacity']:.0f}% full in the "
                     "Christmas-to-New Year's week. Premium pricing there costs few seats; the same price in "
                     "mid-January would cost many.")

    # ---- 6. Capacity ----
    ui.section_head("Empty seats", "Where seats actually go unsold",
                    "Average share of seats sold per show, by week of the season", small=True)
    cap = wk["capacity"]
    low = cap.nsmallest(5).index
    hi_cap = cap.nlargest(5).index
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=wk.index, y=cap, mode="lines", line=dict(color=INK, width=2.4), customdata=wk["date"],
                             name="Houses full", showlegend=False,
                             hovertemplate="Week %{x} (~%{customdata}): %{y:.1f}% full<extra></extra>"))
    fig.add_trace(go.Scatter(x=low, y=cap[low], mode="markers", name="Emptiest weeks",
                             marker=dict(color=PAPER, size=11, line=dict(color=INK, width=2.5)),
                             customdata=wk.loc[low, "date"],
                             hovertemplate="Week %{x} (~%{customdata}): %{y:.1f}% full<extra>Emptiest</extra>"))
    fig.add_trace(go.Scatter(x=hi_cap, y=cap[hi_cap], mode="markers", marker=dict(color=RED, size=11),
                             customdata=wk.loc[hi_cap, "date"], name="Fullest weeks",
                             hovertemplate="Week %{x} (~%{customdata}): %{y:.1f}% full<extra>Fullest</extra>"))
    fig.add_hline(y=OVERALL_CAP, line_color=MUTED, line_width=1, line_dash="dash",
                  annotation_text=f"Average {OVERALL_CAP:.0f}%", annotation_position="top left",
                  annotation_font=dict(family=ui.MONO, color=MUTED, size=12))
    fig.update_xaxes(tickmode="array", tickvals=[1, 14, 27, 40, 49], ticktext=["Jun", "Sep", "Dec", "Mar", "May"])
    ui.style(fig, height=340)
    fig.update_yaxes(ticksuffix="%")
    ui.plot(fig)
    ui.caption(f"The emptiest houses come in early February (as low as {cap.min():.0f}% full around "
               f"{wk.loc[cap.idxmin(), 'date']}), mid-September and the weeks before Thanksgiving and Christmas. The "
               f"fullest are the Christmas-to-New Year's week ({cap.max():.0f}%) and July–August, when fewer shows "
               "split a steady summer audience.")
    ui.producer_move("Put discount codes, rush tickets and group-sales pushes in the open-circle weeks. That's "
                     "where the empty seats are, while summer and holiday houses already sell well.")

    # ---- 7. Spread ----
    ui.section_head("Week-to-week spread", "Monthly averages hide the big weeks",
                    "Every week's seasonal index, grouped by month (100 = average week)", small=True)
    fig = go.Figure()
    for i, name in enumerate(MONTHS, start=1):
        hot = i in (12, 1)
        fig.add_trace(go.Box(y=seasonal.loc[seasonal["month"] == i, "gross_idx"], name=name,
                             marker=dict(color=RED if hot else TAUPE, size=5, opacity=0.8),
                             line=dict(color=RED if hot else TAUPE, width=1.6),
                             fillcolor="rgba(168,38,47,0.14)" if hot else "rgba(143,126,106,0.18)",
                             boxpoints="outliers"))
    fig.add_hline(y=100, line_color=INK, line_width=1.2, line_dash="dash")
    ui.style(fig, height=400, legend=False)
    ui.plot(fig)
    ui.caption("For most months the middle 50% of weeks (the boxes) sit near 100, an average week. December and "
               "January have strong high outliers, the Christmas and New Year's weeks, which reach far above the rest "
               "of their month. That spread is why monthly averages can't predict individual weeks, and why our "
               "forecasting models work week by week.")
    ui.producer_move("Budget December and January week by week, not as a monthly average: one holiday week can "
                     "outsell the rest of the month.")
    ui.source()

# ==========================================================================
# 03 Model performance
# ==========================================================================
with tab3:
    ui.section_head("Model performance", "How much to trust the forecast",
                    "Every forecast is one week ahead and uses only what was known before that week.", first=True)
    ui.html(f"""
    <div class="flow">
      <div class="card paper"><div class="tag">Known this week</div><ul>
        <li>Recent weekly revenue</li><li>Same week last year</li><li>Shows and seats last week</li><li>Calendar and holidays</li></ul></div>
      <div class="arrow">→</div>
      <div class="card paper"><div class="tag">Five methods</div><ul>
        <li>SARIMAX (time-series)</li><li>Linear regression</li><li>Random forest</li><li>Two simple baselines</li></ul></div>
      <div class="arrow">→</div>
      <div class="card paper"><div class="tag">Prediction</div><h4 style="margin-top:6px">Total Broadway revenue next week, in dollars</h4>
        <p>One week ahead, using only what was known before that week</p></div>
    </div>
    <div class="timeline">
      <div style="flex:28;background:{INK};color:{PAPER}">Train · 1985–2012</div>
      <div style="flex:3;background:{TAUPE};color:{INK}">Validate</div>
      <div style="flex:4;background:{RED};color:{PAPER};text-align:center">Test</div>
    </div>
    <div class="caption" style="margin-top:8px">We picked settings on 2013–15, then scored each model once on 204 weeks
      from April 2016 to March 2020.</div>""")

    ui.section_head("Forecast results",
                    f"SARIMAX misses by {m.loc['SARIMAX', 'MAE_vs_last_week_pct']:.0f}% less than “same as last week”",
                    "Average weekly miss on 204 test weeks (mean absolute error). Lower is better.", small=True)
    order = metrics.sort_values("MAE", ascending=False)
    base = {"Same as last week", "Same week last year"}
    disp = {"SARIMAX": "SARIMAX (best)", "Same as last week": "Baseline: same as last week",
            "Same week last year": "Baseline: same week last year"}
    fig = go.Figure(go.Bar(
        y=[disp.get(x, x) for x in order["model"]], x=order["MAE"] / 1e6, orientation="h",
        marker=dict(color=[RED if x == BEST else INK if x in base else TAUPE for x in order["model"]], cornerradius=5),
        text=[money(v) for v in order["MAE"]], textposition="outside", cliponaxis=False,
        textfont=dict(family=ui.MONO, size=14, color=[RED if x == BEST else INK for x in order["model"]]),
        hovertemplate="%{y}: $%{x:.2f}M<extra></extra>"))
    ui.style(fig, height=320, legend=False)
    fig.update_xaxes(showticklabels=False, showgrid=False)
    fig.update_yaxes(showgrid=False, tickfont=dict(family=ui.SANS, size=14, color=INK))
    fig.update_layout(bargap=0.35)
    ui.plot(fig)

    rows, best_i = [], None
    for i, rr in enumerate(metrics.itertuples()):
        if rr.model == BEST:
            best_i = i
        rows.append([rr.model, money(rr.MAE), money(rr.RMSE), f"{rr.R2:.2f}",
                     "Reference" if rr.model == "Same as last week" else f"{rr.MAE_vs_last_week_pct:+.1f}%"])
    ui.table(["Model", "MAE", "RMSE", "R²", "MAE improvement vs. “same as last week”"], rows, best_row=best_i)
    ui.caption(f"MAE is the average size of a miss; RMSE weighs big misses more heavily; R² is the share of "
               f"week-to-week variation explained (1 is perfect). SARIMAX has the lowest MAE and RMSE and explains "
               f"{m.loc['SARIMAX', 'R2'] * 100:.0f}% of the variation, so it is the model we use for planning.")

    ui.section_head("Forecast diagnostics", "Close in typical weeks, low on holiday peaks",
                    "Actual vs. predicted revenue on the 204 test weeks", small=True)
    pick_models = st.pills("Compare models", MODEL_NAMES, default=["SARIMAX"], selection_mode="multi")
    pick_models = list(pick_models) or ["SARIMAX"]
    line_style = {"SARIMAX": (RED, "dash"), "Linear regression": (TAUPE, "dash"), "Random forest": (TAUPE, "dot"),
                  "Same as last week": (MUTED, "dot"), "Same week last year": (MUTED, "dashdot")}
    c1, c2 = st.columns([2, 1])
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=test["week_ending"], y=test["actual"] / 1e6, name="Actual revenue",
                                 line=dict(color=INK, width=2.2), hovertemplate="$%{y:.2f}M<extra>Actual</extra>"))
        for name in pick_models:
            col, dash = line_style[name]
            fig.add_trace(go.Scatter(x=test["week_ending"], y=test[name] / 1e6, name=f"{name} forecast",
                                     line=dict(color=col, width=2.2, dash=dash),
                                     hovertemplate=f"$%{{y:.2f}}M<extra>{name}</extra>"))
        ui.style(fig, height=380)
        fig.update_yaxes(tickprefix="$", ticksuffix="M")
        fig.update_layout(hovermode="x unified")
        ui.plot(fig)
    with c2:
        main = pick_models[0]
        lim = [test["actual"].min() / 1e6 * 0.95, test["actual"].max() / 1e6 * 1.03]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(color=MUTED, dash="dash", width=1.2),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=test["actual"] / 1e6, y=test[main] / 1e6, mode="markers",
                                 marker=dict(color=line_style[main][0], size=7, opacity=0.75,
                                             line=dict(color=PAPER, width=1)),
                                 customdata=test["week_ending"].dt.strftime("%b %d, %Y"),
                                 hovertemplate="%{customdata}<br>Actual $%{x:.1f}M · Predicted $%{y:.1f}M<extra></extra>",
                                 showlegend=False))
        ui.style(fig, height=380, x_title="Actual ($M)", y_title=f"{main} ($M)", legend=False)
        fig.update_xaxes(range=lim, showgrid=True, gridcolor=RULE)
        fig.update_yaxes(range=lim)
        ui.plot(fig)
    top = test.nlargest(4, "actual")
    ui.caption(f"In the scatter, points on the dashed line are perfect forecasts and points below it are weeks the model "
               f"came in too low. In the four biggest test weeks, all at year-end, SARIMAX came in "
               f"{money((top['actual'] - top['SARIMAX']).mean())} too low on average, so it is reliable in typical "
               "weeks but underpredicts holiday peaks.")

    ui.section_head("Budget buffer", "Where the forecast misses most",
                    "SARIMAX's average miss and average bias by month, test weeks April 2016 to March 2020", small=True)
    c1, c2 = st.columns([2, 1])
    with c1:
        risky = bm["mean_abs_error"].nlargest(2).index
        fig = go.Figure()
        fig.add_trace(go.Bar(x=MONTHS, y=bm["mean_abs_error"] / 1e6, name="Average miss (size)",
                             marker=dict(color=[RED if i in risky else TAUPE for i in bm.index], cornerradius=4),
                             text=[f"${v / 1e6:.1f}M" for v in bm["mean_abs_error"]], textposition="outside",
                             cliponaxis=False, textfont=dict(family=ui.MONO, size=12, color=INK),
                             hovertemplate="%{x}: average miss $%{y:.2f}M<extra></extra>"))
        fig.add_trace(go.Scatter(x=MONTHS, y=bm["mean_error"] / 1e6, name="Average bias (actual − forecast)",
                                 mode="markers", marker=dict(color=INK, size=11, symbol="diamond"),
                                 hovertemplate="%{x}: actual − forecast $%{y:+.2f}M<extra></extra>"))
        fig.add_hline(y=0, line_color=INK, line_width=1)
        ui.style(fig, height=360)
        fig.update_yaxes(tickvals=[-1, 0, 1, 2, 3, 4], ticktext=["−$1M", "$0", "$1M", "$2M", "$3M", "$4M"])
        ui.plot(fig)
    with c2:
        summer_mae = bm.loc[[6, 7, 8], "mean_abs_error"]
        ui.html(f"""
        <div class="card">
          <div class="tag">Biggest misses</div>
          <div style="border-top:1.6px dashed {RED};margin:8px 0"></div>
          <h4 style="color:{RED}">January</h4><p style="color:{INK}">{money(bm.loc[1, 'mean_abs_error'], 1)} average miss</p>
          <div style="border-top:1.6px dashed {RED};margin:10px 0"></div>
          <h4 style="color:{RED}">December</h4><p style="color:{INK}">{money(bm.loc[12, 'mean_error'], 1)} too low on average</p>
          <div style="border-top:1.6px dashed {RED};margin:10px 0"></div>
          <h4 style="color:{RED}">Summer</h4><p style="color:{INK}">{money(summer_mae.min(), 1)}–{money(summer_mae.max(), 1)} average miss</p>
        </div>""")
    ui.caption(f"SARIMAX's largest average miss is in January, about {money(bm.loc[1, 'mean_abs_error'], 1)} per week, "
               f"mostly from overshooting as revenue drops sharply after New Year's. December forecasts run about "
               f"{money(bm.loc[12, 'mean_error'], 1)} too low on average (a diamond above zero means actual revenue beat "
               "the forecast), while summer weeks are the most predictable.")
    ui.producer_move(f"Use the ±{money(BAND_HALF, 1)} band as the default weekly buffer, widen it for December and "
                     "January, and treat a December forecast as a floor rather than a ceiling.")

    ui.section_head("Settings", "Best hyperparameters for each model", small=True)
    rf = hyper["Random forest"]
    ui.table(["Model", "Best settings", "How chosen"], [
        ["SARIMAX (selected)",
         "order (1,1,1), seasonal_order (1,0,0,52), log revenue; exog: week and month sin/cos, Christmas, "
         "New Year's, Thanksgiving; enforce_stationarity=False, enforce_invertibility=False",
         "Lowest validation error"],
        ["Linear regression", "StandardScaler + ordinary least squares", "No tuning"],
        ["Random forest", f"n_estimators={rf['n_estimators']}, max_depth={rf['max_depth']}, "
                          f"min_samples_leaf={rf['min_samples_leaf']}, random_state={rf['random_state']}",
         "Picked from (max_depth, min_samples_leaf) = (6,5), (12,2), (None,2) on 2013–15 validation"],
        ["Baselines", "“Same as last week” and “same week last year”", "Fixed rules, nothing to tune"],
    ], best_row=0)
    with st.expander("Features used by linear regression and random forest"):
        ui.html("""<ul style="line-height:1.7">
          <li><b>Lagged revenue:</b> gross_lag_1, gross_lag_2, gross_lag_4, gross_lag_52</li>
          <li><b>Rolling means:</b> gross_mean_4, gross_mean_13, gross_change_1</li>
          <li><b>Last week's activity:</b> shows_lag_1, performances_lag_1, seats_sold_lag_1</li>
          <li><b>Calendar:</b> week_sin, week_cos, month_sin, month_cos, time_years</li></ul>""")
    with st.expander("Validation results (average of 2013, 2014 and 2015)"):
        v = val.groupby("model")[["MAE", "RMSE", "R2"]].mean().sort_values("MAE")
        ui.table(["Model", "MAE", "RMSE", "R²"],
                 [[k, money(r_.MAE), money(r_.RMSE), f"{r_.R2:.2f}"] for k, r_ in v.iterrows()])
    ui.source("Forecast results from our notebook · test weeks Apr 2016 to Mar 2020")

# ==========================================================================
# 04 Interactive prediction
# ==========================================================================
with tab4:
    ui.section_head("Interactive prediction", "Plan the weeks ahead", first=True)
    ui.html('<div class="banner"><b>Historical demo</b><br>The data ends on March 1, 2020, so these are forecasts '
            'for spring 2020 as they would have looked at the time, not forecasts for today. The models were trained '
            'once and saved; this page only loads them.</div>')

    model_name = st.segmented_control("Model", ["SARIMAX", "Linear regression", "Random forest"], default="SARIMAX")
    model_name = model_name or "SARIMAX"

    if model_name == "SARIMAX":
        horizon = st.slider("Weeks ahead (from March 1, 2020)", 1, 12, 1)
        future = pd.date_range(pd.Timestamp(meta["data_end"]) + pd.Timedelta(days=7), periods=horizon, freq="7D")
        exog = calendar_row(future).join(holiday_flags(future))[meta["sarimax_exog"]]
        fc = np.exp(models["SARIMAX"].get_forecast(horizon, exog=exog).predicted_mean.to_numpy())
        tgt, tgt_date = fc[-1], future[-1]
        lo_, hi_ = tgt - BAND_HALF, tgt + BAND_HALF

        ui.html(f"""
        <div class="grid g2" style="margin-top:10px">
          <div><div class="kv">Forecast revenue · week ending {tgt_date:%b %d, %Y}</div>
               <div class="big">{money(tgt)}</div>
               <div class="caption">Broadway-wide gross, {horizon} week{'s' if horizon > 1 else ''} after the last known week</div></div>
          <div><div class="kv">Planning band</div>
               <div class="big" style="font-size:clamp(2rem,4.5vw,3.2rem)">{money(lo_)} to {money(hi_)}</div>
               <div class="caption">Historical validation error band: ±{money(BAND_HALF)}</div></div>
        </div>
        <div class="range"><div class="dot" style="left:50%"></div></div>
        <div class="range-labels"><span>{money(lo_)}</span><span class="mid">{money(tgt)} forecast</span><span>{money(hi_)}</span></div>
        """)

        hist = weekly.dropna(subset=["gross_grid"]).tail(26)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist["week_ending"], y=hist["gross_grid"] / 1e6, name="Actual revenue",
                                 line=dict(color=INK, width=2.4), hovertemplate="$%{y:.2f}M<extra>Actual</extra>"))
        if horizon > 1:
            fig.add_trace(go.Scatter(
                x=list(future) + list(future[::-1]),
                y=list((fc + BAND_HALF) / 1e6) + list((fc - BAND_HALF)[::-1] / 1e6),
                fill="toself", fillcolor="rgba(233,201,204,0.75)", line=dict(width=0), name="Planning band",
                hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[hist["week_ending"].iloc[-1], future[0]],
                                 y=[hist["gross_grid"].iloc[-1] / 1e6, fc[0] / 1e6], mode="lines",
                                 line=dict(color=RED, width=2, dash="dot"), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=future, y=fc / 1e6, name="SARIMAX forecast", mode="lines+markers",
            line=dict(color=RED, width=3, dash="dash"), marker=dict(size=9),
            error_y=dict(type="constant", value=BAND_HALF / 1e6, color=RED, thickness=1.5, width=6,
                         visible=horizon == 1),
            customdata=np.c_[(fc - BAND_HALF) / 1e6, (fc + BAND_HALF) / 1e6],
            hovertemplate="$%{y:.2f}M (band $%{customdata[0]:.2f}M–$%{customdata[1]:.2f}M)<extra>Forecast</extra>"))
        ui.style(fig, height=380)
        fig.update_yaxes(tickprefix="$", ticksuffix="M")
        fig.update_layout(hovermode="x unified")
        ui.plot(fig)
        ui.caption(f"The band is the 90th percentile of SARIMAX's one-week-ahead misses in validation (2013–2015) and "
                   f"covered {meta['band_coverage_pct']:.1f}% of test weeks. Treat it as a budgeting guide, not a "
                   "guaranteed interval, and expect more uncertainty the further ahead you look.")

        rows = []
        for d, f in zip(future, fc):
            sw = season_week_of(d)
            rows.append([f"{d:%b %d, %Y}", money(f), f"{money(f - BAND_HALF)} – {money(f + BAND_HALF)}",
                         f"Week {sw} · {zone(wk.loc[sw, 'gross'])}"])
        ui.table(["Week ending", "Forecast", "Planning band", "Season week · typical demand"], rows)

        ui.section_head("Your show", "Translate the market forecast to your show", small=True)
        share = st.number_input("Your show's typical share of Broadway's weekly gross (%)", 0.1, 25.0, 3.0, 0.1,
                                help="Your weekly gross divided by Broadway's weekly gross in recent comparable "
                                     f"weeks. With about {means['shows_lag_1']:.0f} shows running, an average show "
                                     f"is around {100 / means['shows_lag_1']:.1f}%.")
        s = share / 100
        ui.stats([
            (money(tgt * s, 2), f"expected gross for your show, week ending {tgt_date:%b %d}"),
            (f"{money(lo_ * s, 2)}–{money(hi_ * s, 2)}", "planning range at the same share"),
        ])
        ui.caption("This is a rough planning translation that assumes your share of the market holds steady. It "
                   "doesn't account for reviews, cast changes or your own marketing.")

    else:
        ui.html('<div class="caption">Set a few key inputs. Everything else is held at its average over the test '
                'period (April 2016 to March 2020).</div>')
        week_opts = [f"Week {w} · {pd.Timestamp.fromisocalendar(2019, w, 7):%b %d}" for w in range(1, 53)]
        c1, c2, c3 = st.columns(3)
        wsel = c1.select_slider("Week of the year", options=week_opts, value=week_opts[9])
        week = week_opts.index(wsel) + 1
        last_rev = c2.slider("Last week's revenue ($M)", 15.0, 60.0, round(means["gross_lag_1"] / 1e6, 1), 0.5,
                             help="Also sets the 2- and 4-week lags and the 4- and 13-week averages to this value "
                                  "(steady recent revenue), so the 1-week change is zero.")
        shows = c3.slider("Shows running last week", 20, 42, int(round(means["shows_lag_1"])))

        def build_row(week_of_year: int) -> pd.DataFrame:
            row = dict(means)
            cal = calendar_row(pd.DatetimeIndex([pd.Timestamp.fromisocalendar(2019, week_of_year, 7)])).iloc[0]
            for k in ("week_sin", "week_cos", "month_sin", "month_cos"):
                row[k] = float(cal[k])
            for k in ("gross_lag_1", "gross_lag_2", "gross_lag_4", "gross_mean_4", "gross_mean_13"):
                row[k] = last_rev * 1e6
            row["gross_change_1"] = 0.0
            row["shows_lag_1"] = shows
            return pd.DataFrame([row])[FEATURES]

        model = models[model_name]
        pred = float(model.predict(build_row(week))[0])
        curve = model.predict(pd.concat([build_row(w) for w in range(1, 53)], ignore_index=True))
        change = pred / (last_rev * 1e6) - 1

        c1, c2 = st.columns([1, 1.6])
        with c1:
            ui.html(f"""
            <div class="kv">{model_name} · predicted revenue next week</div>
            <div class="big red">{money(pred)}</div>
            <div class="caption"><b>{change * 100:+.1f}%</b> vs. last week's {money(last_rev * 1e6, 1)}.
              Week {week} falls in {pd.Timestamp.fromisocalendar(2019, week, 7):%B}.</div>
            <div class="caption">Held at test-period averages: revenue 52 weeks earlier ({money(means['gross_lag_52'])}),
              performances ({means['performances_lag_1']:.0f}), seats sold ({means['seats_sold_lag_1']:,.0f}) and the
              long-run trend. Test-period average miss for {model_name}: {money(m.loc[model_name, 'MAE'])}.</div>""")
        with c2:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=list(range(1, 53)), y=curve / 1e6, name="Prediction for each week",
                                     line=dict(color=TAUPE, width=2.6),
                                     hovertemplate="Week %{x}: $%{y:.2f}M<extra></extra>"))
            fig.add_trace(go.Scatter(x=[week], y=[pred / 1e6], mode="markers", name="Selected week",
                                     marker=dict(color=RED, size=14, line=dict(color=PAPER, width=2)),
                                     hovertemplate="Week %{x}: $%{y:.2f}M<extra>Selected</extra>"))
            fig.add_hline(y=last_rev, line_color=MUTED, line_dash="dot", annotation_text="Last week's revenue",
                          annotation_position="bottom right", annotation_font=dict(family=ui.MONO, color=MUTED))
            ui.style(fig, height=340, x_title="Week of the year")
            lo, hi = min(curve.min() / 1e6, last_rev), max(curve.max() / 1e6, last_rev)
            fig.update_yaxes(range=[lo * 0.8, hi * 1.2], tickprefix="$", ticksuffix="M")
            ui.plot(fig)
        ui.caption("The line shows this model's prediction for every week of the year with the same inputs. It moves "
                   "much less than the real calendar does because last week's revenue carries most of the signal; "
                   "SARIMAX, which models the yearly cycle directly, is the better planning tool.")

ui.html('<div class="footer"><span>BANA 212 · Team 7</span><span>Source: Playbill, via Alex Cookson’s Broadway '
        'grosses dataset · CPI: US Bureau of Labor Statistics</span></div>')
