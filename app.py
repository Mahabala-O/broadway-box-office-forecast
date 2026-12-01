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
from calendar_features import HOLIDAY_GROUPS, HOLIDAY_NOTES, HOLIDAYS, calendar_features, holiday_labels, sarimax_exog
from ui import BLUSH, INK, MUTED, PAPER, RED, RULE, SAND, TAUPE

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
               "October", "November", "December"]
SLIDE_MODEL = "SARIMAX"
NY, PD = "New Year's", "Presidents' Day"
HOL_MODEL = "SARIMAX + all holidays"
SARIMAX_MODELS = [SLIDE_MODEL, HOL_MODEL]
MODEL_NAMES = [SLIDE_MODEL, HOL_MODEL, "Linear regression", "Random forest", "Same as last week", "Same week last year"]

st.set_page_config(page_title="Broadway Box Office Seasonality", page_icon="🎟️", layout="wide")
ui.inject_css()


# --------------------------------------------------------------------------
# Load saved files (nothing is trained here)
# --------------------------------------------------------------------------
@st.cache_data
def load_tables():
    read = lambda name, **kw: pd.read_csv(DATA / name, **kw)  # noqa: E731
    tables = {
        "weekly": read("weekly_market.csv", parse_dates=["week_ending"]),
        "test": read("test_predictions.csv", parse_dates=["week_ending"]),
        "metrics": read("metrics.csv"),
        "val": read("validation_metrics.csv"),
        "by_month": read("sarimax_error_by_month.csv"),
        "by_holiday": read("sarimax_error_by_holiday.csv"),
        "bands": read("planning_bands.csv"),
        "lifts": read("holiday_lifts.csv"),
    }
    for name in ("hyperparameters", "feature_means", "forecast_meta"):
        tables[name] = json.loads((DATA / f"{name}.json").read_text())
    return tables


@st.cache_resource
def load_models(files: tuple[tuple[str, str], ...]):
    models = {name: SARIMAXResults.load(MODELS / f) for name, f in files}
    models["Linear regression"] = joblib.load(MODELS / "linear_regression.joblib")
    models["Random forest"] = joblib.load(MODELS / "random_forest.joblib")
    return models


T = load_tables()
weekly, test, metrics, val = T["weekly"], T["test"], T["metrics"], T["val"]
hyper, means, meta = T["hyperparameters"], T["feature_means"], T["forecast_meta"]
lifts = T["lifts"].set_index("holiday").reindex(HOLIDAYS)
bands_tbl = T["bands"].set_index("model")
by_month_all, by_holiday = T["by_month"], T["by_holiday"]
models = load_models(tuple(meta["sarimax_files"].items()))

BAND_SLIDES = meta["band_halfwidth"]
BANDS = meta["bands"]
TIME_ORIGIN = pd.Timestamp(meta["time_origin"])
FEATURES = meta["features"]


# --------------------------------------------------------------------------
# Derived tables (all computed from the saved CSVs)
# --------------------------------------------------------------------------
AGG = dict(gross=("gross_idx", "mean"), att=("seats_idx", "mean"), price=("price_idx", "mean"),
           shows=("shows_idx", "mean"), per_show=("per_show_idx", "mean"), capacity=("capacity", "mean"),
           n_shows=("shows", "mean"))


def _relative(t: pd.DataFrame) -> pd.DataFrame:
    for c in ("gross", "att", "price", "shows", "per_show"):
        t[c] = t[c] - 100
    return t


@st.cache_data
def seasonal_tables(weekly: pd.DataFrame):
    s = weekly[weekly["complete"] == True].copy()  # noqa: E712 (column holds True/False/NaN)
    s["month"] = s["month"].astype(int)
    s["week_number"] = s["week_number"].astype(int)
    s["capacity"] = s["avg_capacity"] * 100
    s["iso_week"] = s["week_ending"].dt.isocalendar().week.astype(int)
    s["is_holiday"] = s["holiday"].notna()
    month_all = _relative(s.groupby("month").agg(**AGG))
    month_reg = _relative(s[~s["is_holiday"]].groupby("month").agg(**AGG))
    week = _relative(s[s["week_number"] <= 52].groupby("week_number").agg(
        **AGG, date=("week_ending", lambda d: d.dt.strftime("%b %d").mode().iloc[0])))
    n_seasons = s["season"].nunique()
    week_hol = (s[s["is_holiday"] & (s["week_number"] <= 52)].groupby(["week_number", "holiday"]).size()
                .rename("n").reset_index().sort_values("n", ascending=False)
                .drop_duplicates("week_number").set_index("week_number"))
    week_hol["share"] = week_hol["n"] / n_seasons * 100
    season = s.groupby(["season", "season_start"])["real_gross"].mean().reset_index()
    iso_to_season_week = s.groupby("iso_week")["week_number"].agg(lambda x: int(x.mode().iloc[0]))
    return s, month_all, month_reg, week, week_hol, season, iso_to_season_week


seasonal, monthly_all, monthly_reg, wk, WEEK_HOL, by_season, ISO_TO_SEASON_WEEK = seasonal_tables(weekly)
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


def band_for(model: str, holiday) -> float:
    return BANDS[model]["holiday" if isinstance(holiday, str) else "regular"]


def moves_for_week(w: int, r: pd.Series) -> list[str]:
    """Plain-language planning notes for one week of the season, from the averages."""
    out = []
    if w in WEEK_HOL.index and WEEK_HOL.loc[w, "share"] >= 40:
        h = WEEK_HOL.loc[w, "holiday"]
        lift = lifts.loc[h, "gross_lift"]
        out.append(f"Usually {h} week ({WEEK_HOL.loc[w, 'share']:.0f}% of seasons). That holiday week grosses "
                   f"{pct(lift)} vs. a regular week of the same month, so check the actual calendar for your year.")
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


def season_week_of(date: pd.Timestamp) -> int:
    iso = int(date.isocalendar()[1])
    if iso in ISO_TO_SEASON_WEEK.index:
        return int(ISO_TO_SEASON_WEEK.loc[iso])
    nearest = ISO_TO_SEASON_WEEK.index[np.argmin(np.abs(ISO_TO_SEASON_WEEK.index - iso))]
    return int(ISO_TO_SEASON_WEEK.loc[nearest])


def model_label(name: str) -> str:
    if name == BEST:
        return f"{name} (best)"
    if name == SLIDE_MODEL:
        return f"{name} (in slides)"
    return {"Same as last week": "Baseline: same as last week",
            "Same week last year": "Baseline: same week last year"}.get(name, name)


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
summer = monthly_reg.loc[[7, 8]]
spring = monthly_reg.loc[[4, 5]]
L = lifts
best_b = BANDS[BEST]
bh = by_holiday.set_index(["model", "holiday"])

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
         "body": "We studied how revenue, attendance and prices move through the year, treating holiday weeks as "
                 "their own category, then compared forecasting methods on four years of data the models never "
                 "saw. Revenue peaks the week between Christmas and New Year's, at "
                 f"<span class='hl'>{peak['gross']:.0f}%</span> above an average week, and is lowest in September "
                 "and February. SARIMAX, a time-series model built for trends and yearly cycles, forecast best, "
                 f"missing an average week by about <span class='hl'>{money(m.loc[SLIDE_MODEL, 'MAE'], 1)}</span>, "
                 f"{m.loc[SLIDE_MODEL, 'MAE_vs_last_week_pct']:.0f}% better than assuming next week matches this "
                 "week. Telling it about every holiday week, not just Thanksgiving, Christmas and New Year's, cut "
                 f"the miss to <span class='hl'>{money(m.loc[HOL_MODEL, 'MAE'], 1)}</span>. Holidays are still the "
                 "hardest weeks to call, so budgets need a wider buffer for them."},
    ], cols="g3")

    ui.section_head("By the numbers", "Four numbers to plan a season around", small=True)
    ui.stats([
        (pct(L.loc["New Year's", "gross_lift"]), "New Year's week gross vs. a regular January week"),
        (f"{feb['capacity'].min():.0f}%", "full: theaters in early February, the emptiest houses of the year"),
        (money(m.loc[BEST, "MAE"], 1), f"average weekly miss of our best forecast ({BEST})"),
        (f"±{money(best_b['regular'], 1)} / ±{money(best_b['holiday'], 1)}",
         "weekly budget buffer for regular weeks / holiday weeks"),
    ])

    ui.section_head("Takeaways", "What this means for producers",
                    "Each move below comes straight from the Broadway-wide weekly data in this app, with holiday "
                    "weeks measured against regular weeks of the same month. Individual shows vary, so treat these "
                    "as the market backdrop for your own numbers.")
    jan_reg = monthly_reg.loc[1, "gross"]
    feb_reg = monthly_reg.loc[2, "gross"]
    long_wk = L.loc[["Memorial Day", "July 4", "Labor Day"]]
    ui.cards([
        {"tag": "Thanksgiving to New Year's", "title": "Price the holiday peaks",
         "body": f"Thanksgiving week grosses <span class='hl'>{pct(L.loc['Thanksgiving', 'gross_lift'])}</span> vs. a "
                 f"regular November week, Christmas week <span class='hl'>{pct(L.loc['Christmas', 'gross_lift'])}</span> "
                 f"vs. regular December weeks and New Year's week <span class='hl'>{pct(L.loc[NY, 'gross_lift'])}</span> "
                 f"vs. regular January weeks. Tickets already sell "
                 f"{L.loc[HOLIDAY_GROUPS['Holiday peaks'], 'price_lift'].min():.0f}–"
                 f"{L.loc[HOLIDAY_GROUPS['Holiday peaks'], 'price_lift'].max():.0f}% higher. Hold back discounts."},
        {"tag": "Presidents' Day and Easter", "title": "Protect the school breaks",
         "body": f"Presidents' Day weekend and the midwinter break gross <span class='hl'>"
                 f"{pct(L.loc[PD, 'gross_lift'])}</span> vs. other February weeks "
                 f"with houses {L.loc[PD, 'capacity_pts']:.0f} points fuller, and "
                 f"Easter and the week after run <span class='hl'>{pct(L.loc['Easter & spring break', 'gross_lift'])}</span>. "
                 "Keep full prices for these weeks even inside slow months."},
        {"tag": "Late January to February", "title": "Aim discounts at the real slump",
         "body": f"Without the holidays, a regular January week grosses <span class='hl'>{pct(jan_reg)}</span> and a "
                 f"regular February week <span class='hl'>{pct(feb_reg)}</span> vs. an average week, and theaters "
                 f"drop to about {feb['capacity'].min():.0f}% full. Put discounts and marketing around, not on, "
                 "Presidents' Day."},
        {"tag": "Memorial Day, July 4, Labor Day", "title": "Promote the long weekends",
         "body": f"Summer holiday weeks gross <span class='hl'>{long_wk['gross_lift'].max():.0f}% to "
                 f"{long_wk['gross_lift'].min():.0f}%</span> below regular weeks of the same month, with houses "
                 f"{abs(long_wk['capacity_pts'].max()):.0f}–{abs(long_wk['capacity_pts'].min()):.0f} points emptier, "
                 "as New Yorkers leave town. They're the one kind of holiday that needs a push."},
        {"tag": "September", "title": "Don't panic-discount in September",
         "body": f"Broadway grosses <span class='hl'>{pct(monthly_reg.loc[9, 'gross'])}</span> in a regular September "
                 f"week, but mostly because {abs(monthly_reg.loc[9, 'shows']):.0f}% fewer shows are running after summer "
                 f"closings. Shows that stay open draw about their usual crowd ({pct(monthly_reg.loc[9, 'per_show'], 1)} "
                 "per show), partly because weaker shows have already closed."},
        {"tag": "July and August", "title": "Test higher summer prices",
         "body": f"Regular summer weeks have the fullest houses outside the holidays (<span class='hl'>"
                 f"{summer['capacity'].min():.0f}–{summer['capacity'].max():.0f}%</span>), with fewer shows competing, "
                 f"yet prices sit only {summer['price'].min():.0f}–{summer['price'].max():.0f}% above average. "
                 "Demand appears to support testing higher summer prices."},
        {"tag": "April and May", "title": "Expect a crowded spring",
         "body": f"Regular April and May weeks draw the most people (<span class='hl'>{pct(spring.loc[4, 'att'])}</span> "
                 f"and <span class='hl'>{pct(spring.loc[5, 'att'])}</span> attendance), but "
                 f"{spring['shows'].min():.0f}–{spring['shows'].max():.0f}% more shows run before the Tonys, so each "
                 f"show averages slightly fewer seats ({pct(spring['per_show'].mean(), 1)}). Budget marketing to stand out."},
        {"tag": "Every week", "title": "Budget with two buffers",
         "body": f"Our best forecast misses a regular week by about {money(bands_tbl.loc[BEST, 'mae_regular'], 1)} and a "
                 f"holiday week by {money(bands_tbl.loc[BEST, 'mae_holiday'], 1)}. Plan for <span class='hl'>"
                 f"±{money(best_b['regular'], 1)}</span> in regular weeks and <span class='hl'>"
                 f"±{money(best_b['holiday'], 1)}</span> in holiday weeks."},
    ], cols="g4", style="plain")

    ui.html('<div class="section"></div>')
    ui.html('<div class="banner"><b>About the data</b><br>Playbill weekly grosses compiled by Alex Cookson. '
            'The data ends on March 1, 2020, just before COVID-19 closed Broadway; the partial 2019–20 season is '
            'left out of the seasonal averages. Seasonal figures are Broadway-wide averages over 34 complete '
            'seasons, adjusted for inflation to March 2020 dollars. Holiday weeks are the eight holidays listed '
            'on the Descriptive analytics tab.</div>')

# ==========================================================================
# 02 Descriptive analytics
# ==========================================================================
with tab2:
    ui.section_head("Descriptive analytics", "The Broadway year, week by week",
                    "Season weeks start after the Tony Awards in early June. 0% is an average week of the same "
                    "season, so the patterns hold even as prices and attendance grow over time.", first=True)

    hol_mode = st.segmented_control(
        "Holiday weeks in the monthly charts",
        ["Separate (recommended)", "Included (as in the slides)"], default="Separate (recommended)",
        help="Holiday weeks move around the calendar and are far from typical. Separating them gives a cleaner "
             "picture of a regular week in each month; including them matches the numbers in our slides.")
    separate = hol_mode != "Included (as in the slides)"
    mon = monthly_reg if separate else monthly_all
    scope_txt = "regular (non-holiday) weeks" if separate else "all weeks, holidays included"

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

    hol_note = ""
    if w_sel in WEEK_HOL.index and WEEK_HOL.loc[w_sel, "share"] >= 20:
        hol_note = f" · often {WEEK_HOL.loc[w_sel, 'holiday']}"
    c1, c2 = st.columns([1.05, 1])
    with c1:
        ui.html(f"""
        <div class="card" style="height:100%">
          <div class="tag">Week {w_sel} · around {r['date']} · {z}{hol_note}</div>
          <div class="big {'red' if z in ('Peak', 'Strong') else ''}">{pct(r['gross'])}</div>
          <p style="margin-bottom:14px">Broadway gross vs. an average week of the season</p>
          <div class="kvgrid">
            {kv('Attendance', pct(r['att'], 1))}{kv('Avg ticket price', pct(r['price'], 1))}
            {kv('Shows running', pct(r['shows'], 1))}{kv('Seats per show', pct(r['per_show'], 1))}
            {kv('Houses full', f"{r['capacity']:.0f}%")}{kv('Typical shows open', f"{r['n_shows']:.0f}")}
          </div>
        </div>""")
    with c2:
        moves = "".join(f"<li style='margin-bottom:8px'>{t}</li>" for t in moves_for_week(w_sel, r))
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
               "fewer people, lower prices or fewer shows running, and whether a holiday usually falls in it, "
               "because each calls for a different response.")

    # ---- Holidays ----
    ui.section_head("Holidays · their own category", "Each holiday, measured against its own month",
                    "Holiday week gross vs. regular (non-holiday) weeks of the same month in the same season, "
                    "averaged over 34 seasons. Hover a bar for the range across seasons.", small=True)
    order = L.sort_values("gross_lift")
    fig = go.Figure(go.Bar(
        y=order.index, x=order["gross_lift"], orientation="h",
        marker=dict(color=[RED if v > 0 else INK for v in order["gross_lift"]], cornerradius=4),
        text=[f"{v:+.0f}%" for v in order["gross_lift"]], textposition="outside", cliponaxis=False,
        textfont=dict(family=ui.MONO, size=13, color=[RED if v > 0 else INK for v in order["gross_lift"]]),
        customdata=np.c_[order["price_lift"], order["capacity_pts"], order["share_above"], order["weeks"],
                         order["gross_lift_p25"], order["gross_lift_p75"]],
        hovertemplate="%{y}: %{x:+.1f}% gross vs. regular weeks<br>Middle half of seasons: %{customdata[4]:+.0f}% "
                      "to %{customdata[5]:+.0f}%<br>Ticket price %{customdata[0]:+.1f}% · houses "
                      "%{customdata[1]:+.1f} pts<br>Above regular weeks in %{customdata[2]:.0f}% of "
                      "%{customdata[3]} holiday weeks<extra></extra>"))
    fig.add_vline(x=0, line_color=INK, line_width=1.2)
    ui.style(fig, height=380, legend=False)
    fig.update_xaxes(ticksuffix="%", showgrid=True, gridcolor=RULE,
                     range=[order["gross_lift"].min() - 8, order["gross_lift"].max() + 8])
    fig.update_yaxes(showgrid=False, tickfont=dict(family=ui.SANS, size=14, color=INK))
    ui.plot(fig)
    rows = []
    for group, names in HOLIDAY_GROUPS.items():
        for h in names:
            rr = L.loc[h]
            rows.append([f"<b>{h}</b><br><span style='color:{MUTED};font-size:0.85rem'>{HOLIDAY_NOTES[h]}</span>",
                         group, pct(rr["gross_lift"]), pct(rr["price_lift"], 1), f"{rr['capacity_pts']:+.1f} pts",
                         f"{rr['share_above']:.0f}%"])
    ui.table(["Holiday week", "Type", "Gross vs. regular weeks", "Ticket price", "Houses full",
              "Seasons above regular"], rows)
    ui.caption(f"New Year's week is the biggest holiday of all, grossing {pct(L.loc[NY, 'gross_lift'])} "
               f"over a regular January week in every one of the 34 seasons, while Christmas and Thanksgiving weeks "
               f"each add about {L.loc[['Christmas', 'Thanksgiving'], 'gross_lift'].mean():.0f}%. School breaks lift "
               f"the slow months (Presidents' Day {pct(L.loc[PD, 'gross_lift'])}, Easter "
               f"{pct(L.loc['Easter & spring break', 'gross_lift'])}), but the summer long weekends run "
               f"{abs(long_wk['gross_lift'].max()):.0f}–{abs(long_wk['gross_lift'].min()):.0f}% below regular weeks as "
               "New Yorkers leave town.")
    ui.producer_move("Treat holidays as their own calendar: premium prices for the three year-end peaks, full prices "
                     "for the school breaks even in slow months, and promotions aimed at the summer long weekends.")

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
    mg = mon["gross"]
    hi = mg.nlargest(2).index.tolist()
    lo = mg.idxmin()
    ui.section_head("Seasonality · months",
                    f"{MONTH_NAMES[hi[0] - 1]} and {MONTH_NAMES[hi[1] - 1]} lead. {MONTH_NAMES[lo - 1]} lags.",
                    f"Gross vs. an average week of the season, by month ({scope_txt}, {len(by_season)} seasons)",
                    small=True)
    colors = [RED if i in hi else INK if i == lo else TAUPE for i in mg.index]
    fig = go.Figure(go.Bar(
        x=MONTHS, y=mg.values, marker=dict(color=colors, cornerradius=4), name=scope_txt.capitalize(),
        text=[f"{v:+.1f}%" for v in mg.values], textposition="outside", cliponaxis=False, constraintext="none",
        textfont=dict(family=ui.MONO, color=[RED if i in hi else INK for i in mg.index], size=13),
        hovertemplate="%{x}: %{y:+.1f}% vs. an average week<extra></extra>"))
    if separate:
        fig.add_trace(go.Bar(x=MONTHS, y=monthly_all["gross"].values, name="With holiday weeks (as in the slides)",
                             marker=dict(color="rgba(143,126,106,0.22)", line=dict(color=MUTED, width=1.2),
                                         cornerradius=4),
                             hovertemplate="%{x} with holiday weeks: %{y:+.1f}%<extra></extra>"))
        fig.update_layout(barmode="group", bargroupgap=0.06)
    fig.add_hline(y=0, line_color=INK, line_width=1.2)
    ui.style(fig, height=380, legend=separate, ypct=True)
    fig.update_yaxes(showgrid=False, showticklabels=False)
    ui.plot(fig)
    if separate:
        diff = (monthly_all["gross"] - monthly_reg["gross"])
        moved = diff.abs().nlargest(3).index
        ui.caption(f"Counting only regular weeks, {MONTH_NAMES[hi[0] - 1]} ({pct(mg.loc[hi[0]], 1)}) and "
                   f"{MONTH_NAMES[hi[1] - 1]} ({pct(mg.loc[hi[1]], 1)}) are the strongest months and "
                   f"{MONTH_NAMES[lo - 1]} ({pct(mg.loc[lo], 1)}) the weakest; the pale bars show each month with its "
                   "holiday weeks put back in. Holidays move "
                   + ", ".join(f"{MONTH_NAMES[i - 1]} by {diff.loc[i]:+.1f} points" for i in moved)
                   + ", so the slides' month averages partly measure holidays rather than the month itself.")
        ui.producer_move("Plan a regular week from the bars and add the holiday weeks on top. A regular January week "
                         f"is {pct(monthly_reg.loc[1, 'gross'])}, not the {pct(monthly_all.loc[1, 'gross'], 1)} its "
                         "monthly average suggests, because New Year's week hides how slow the rest of January is.")
    else:
        ui.caption(f"December weeks gross {mg.loc[12]:+.1f}% and April weeks {mg.loc[4]:+.1f}% compared with an "
                   f"average week of the same season, while September falls to {mg.loc[9]:+.1f}%. These averages "
                   "include holiday weeks, which is why December and January look stronger here than a regular week "
                   "in those months really is.")
        ui.producer_move("Line up your biggest spend for the months that already sell, but check the separated view: "
                         "part of December's and January's strength is just the holiday weeks.")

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
               f"{wk.loc[34:37, 'gross'].min():.0f}%); the small bump inside the February slump is Presidents' Day.")
    ui.producer_move("Plan the year around one peak week and two troughs. The post-holiday drop is the steeper "
                     "risk for a running show because it follows straight after the best week.")

    # ---- 4. Drivers ----
    ui.section_head("What drives it", "Crowds drive the swings. Prices barely move.",
                    f"Attendance and average ticket price by month, vs. the season average ({scope_txt})", small=True)
    c1, c2 = st.columns([1.7, 1])
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Bar(x=MONTHS, y=mon["att"], name="Attendance", marker=dict(color=TAUPE, cornerradius=3),
                             hovertemplate="%{x}: %{y:+.1f}%<extra>Attendance</extra>"))
        fig.add_trace(go.Bar(x=MONTHS, y=mon["price"], name="Average ticket price",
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
          <p style="color:{INK};font-size:1.05rem">{abs(mon.loc[9, 'att']):.0f}% fewer people, same price.
             Nearly all of it is fewer shows running ({pct(mon.loc[9, 'shows'])}).</p>
          <div style="border-top:1.6px dashed {RED};margin:14px 0"></div>
          <div class="headline sm" style="color:{RED};margin:6px 0 2px 0">Holiday weeks</div>
          <p style="color:{INK};font-size:1.05rem">The year-end holidays charge
             {L.loc[HOLIDAY_GROUPS['Holiday peaks'], 'price_lift'].min():.0f}–{L.loc[HOLIDAY_GROUPS['Holiday peaks'], 'price_lift'].max():.0f}%
             more than regular weeks of their month. A regular December week: {pct(monthly_reg.loc[12, 'price'], 1)}.</p>
        </div>""")
    cap_gap = OVERALL_CAP - mon.loc[9, "capacity"]
    ui.caption(f"Attendance ranges from {mon['att'].min():+.0f}% to {mon['att'].max():+.0f}% across the months, "
               f"while the average ticket price stays within a few percent of normal ({mon['price'].min():+.1f}% to "
               f"{mon['price'].max():+.1f}%). Price increases are concentrated in the holiday weeks themselves. "
               f"September's attendance drop ({pct(mon.loc[9, 'att'])}) comes almost entirely from fewer shows running "
               f"({pct(mon.loc[9, 'shows'])}): attendance per show is about normal ({pct(mon.loc[9, 'per_show'], 1)}), "
               f"and theaters are only about {cap_gap:.1f} points emptier than the {OVERALL_CAP:.0f}% average.")
    ui.producer_move("Prices go up for the holiday weeks but barely move anywhere else. Price is the lever producers "
                     "control, so the flat months, especially full summer houses, are the place to experiment.")

    # ---- 5. Holiday peak ----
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
                    f"Every week's seasonal index, grouped by month (100 = average week; {scope_txt}"
                    f"{', holiday weeks shown as red dots' if separate else ''})", small=True)
    fig = go.Figure()
    box_src = seasonal[~seasonal["is_holiday"]] if separate else seasonal
    for i, name in enumerate(MONTHS, start=1):
        hot = (i in (12, 1)) and not separate
        fig.add_trace(go.Box(y=box_src.loc[box_src["month"] == i, "gross_idx"], x=[name] * int((box_src["month"] == i).sum()),
                             name=name, marker=dict(color=RED if hot else TAUPE, size=5, opacity=0.8),
                             line=dict(color=RED if hot else TAUPE, width=1.6),
                             fillcolor="rgba(168,38,47,0.14)" if hot else "rgba(143,126,106,0.18)",
                             boxpoints="outliers", showlegend=False))
    if separate:
        hw = seasonal[seasonal["is_holiday"]]
        fig.add_trace(go.Scatter(
            x=[MONTHS[mm - 1] for mm in hw["month"]], y=hw["gross_idx"], mode="markers", name="Holiday weeks",
            marker=dict(color=RED, size=6, opacity=0.75, line=dict(color=PAPER, width=0.5)),
            customdata=np.c_[hw["holiday"], hw["week_ending"].dt.strftime("%b %d, %Y")],
            hovertemplate="%{customdata[0]} · %{customdata[1]}: %{y:.0f}<extra></extra>"))
    fig.add_hline(y=100, line_color=INK, line_width=1.2, line_dash="dash")
    ui.style(fig, height=420, legend=separate)
    fig.update_xaxes(categoryorder="array", categoryarray=MONTHS)
    ui.plot(fig)
    if separate:
        ui.caption("With holiday weeks taken out, the boxes (the middle 50% of regular weeks) sit close together and "
                   "most of the extreme highs disappear. The red dots are the holiday weeks: the top of December and "
                   "January is New Year's and Christmas, and the high February and April dots are Presidents' Day and "
                   "Easter, which is why monthly averages can't predict individual weeks.")
    else:
        ui.caption("For most months the middle 50% of weeks (the boxes) sit near 100, an average week. December and "
                   "January have strong high outliers, the Christmas and New Year's weeks, which reach far above the "
                   "rest of their month. That spread is why monthly averages can't predict individual weeks, and why "
                   "our forecasting models work week by week.")
    ui.producer_move("Budget holiday weeks one by one, not as part of a monthly average: one holiday week can "
                     "outsell the rest of its month.")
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
      <div class="card paper"><div class="tag">Six methods</div><ul>
        <li>SARIMAX (time-series), as in the slides</li><li>SARIMAX + all holidays</li><li>Linear regression</li>
        <li>Random forest</li><li>Two simple baselines</li></ul></div>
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
                    f"Adding every holiday cuts SARIMAX's miss to {money(m.loc[HOL_MODEL, 'MAE'])}",
                    "Average weekly miss on 204 test weeks (mean absolute error). Lower is better.", small=True)
    order = metrics.sort_values("MAE", ascending=False)
    base = {"Same as last week", "Same week last year"}
    fig = go.Figure(go.Bar(
        y=[model_label(x) for x in order["model"]], x=order["MAE"] / 1e6, orientation="h",
        marker=dict(color=[RED if x == BEST else "#C98A8F" if x == SLIDE_MODEL else INK if x in base else TAUPE
                           for x in order["model"]], cornerradius=5),
        text=[money(v) for v in order["MAE"]], textposition="outside", cliponaxis=False,
        textfont=dict(family=ui.MONO, size=14, color=[RED if x == BEST else INK for x in order["model"]]),
        hovertemplate="%{y}: $%{x:.2f}M<extra></extra>"))
    ui.style(fig, height=350, legend=False)
    fig.update_xaxes(showticklabels=False, showgrid=False)
    fig.update_yaxes(showgrid=False, tickfont=dict(family=ui.SANS, size=14, color=INK))
    fig.update_layout(bargap=0.35)
    ui.plot(fig)

    rows, best_i = [], None
    for i, rr in enumerate(metrics.itertuples()):
        if rr.model == BEST:
            best_i = i
        rows.append([model_label(rr.model), money(rr.MAE), money(rr.RMSE), f"{rr.R2:.2f}",
                     "Reference" if rr.model == "Same as last week" else f"{rr.MAE_vs_last_week_pct:+.1f}%"])
    ui.table(["Model", "MAE", "RMSE", "R²", "MAE improvement vs. “same as last week”"], rows, best_row=best_i)
    ui.caption(f"MAE is the average size of a miss; RMSE weighs big misses more heavily; R² is the share of "
               f"week-to-week variation explained (1 is perfect). The SARIMAX in our slides explains "
               f"{m.loc[SLIDE_MODEL, 'R2'] * 100:.0f}% of the variation; giving it five more holiday flags (Presidents' "
               f"Day, Easter, Memorial Day, July 4 and Labor Day) raises that to {m.loc[HOL_MODEL, 'R2'] * 100:.0f}% and "
               f"also wins on 2013–15 validation, so the improvement isn't luck in the test years.")

    ui.section_head("Forecast diagnostics", "Close in typical weeks, low on holiday peaks",
                    "Actual vs. predicted revenue on the 204 test weeks", small=True)
    pick_models = st.pills("Compare models", MODEL_NAMES, default=[SLIDE_MODEL, HOL_MODEL], selection_mode="multi")
    pick_models = list(pick_models) or [BEST]
    line_style = {SLIDE_MODEL: ("#C98A8F", "dot"), HOL_MODEL: (RED, "dash"), "Linear regression": (TAUPE, "dash"),
                  "Random forest": (TAUPE, "dot"), "Same as last week": (MUTED, "dot"),
                  "Same week last year": (MUTED, "dashdot")}
    c1, c2 = st.columns([2, 1])
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=test["week_ending"], y=test["actual"] / 1e6, name="Actual revenue",
                                 line=dict(color=INK, width=2.2), hovertemplate="$%{y:.2f}M<extra>Actual</extra>"))
        for name in pick_models:
            col, dash = line_style[name]
            fig.add_trace(go.Scatter(x=test["week_ending"], y=test[name] / 1e6, name=name,
                                     line=dict(color=col, width=2.2, dash=dash),
                                     hovertemplate=f"$%{{y:.2f}}M<extra>{name}</extra>"))
        ui.style(fig, height=380)
        fig.update_yaxes(tickprefix="$", ticksuffix="M")
        fig.update_layout(hovermode="x unified")
        ui.plot(fig)
    with c2:
        main = pick_models[-1] if HOL_MODEL not in pick_models else HOL_MODEL
        lim = [test["actual"].min() / 1e6 * 0.95, test["actual"].max() / 1e6 * 1.03]
        is_h = test["holiday"].notna()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(color=MUTED, dash="dash", width=1.2),
                                 hoverinfo="skip", showlegend=False))
        for mask, nm, col, sym in [(~is_h, "Regular weeks", TAUPE, "circle"), (is_h, "Holiday weeks", RED, "diamond")]:
            fig.add_trace(go.Scatter(x=test.loc[mask, "actual"] / 1e6, y=test.loc[mask, main] / 1e6, mode="markers",
                                     name=nm, marker=dict(color=col, size=7, opacity=0.8, symbol=sym,
                                                          line=dict(color=PAPER, width=1)),
                                     customdata=np.c_[test.loc[mask, "week_ending"].dt.strftime("%b %d, %Y"),
                                                      test.loc[mask, "holiday"].fillna("Regular week")],
                                     hovertemplate="%{customdata[0]} · %{customdata[1]}<br>Actual $%{x:.1f}M · "
                                                   "Predicted $%{y:.1f}M<extra></extra>"))
        ui.style(fig, height=380, x_title="Actual ($M)", y_title=f"{main} ($M)")
        fig.update_xaxes(range=lim, showgrid=True, gridcolor=RULE)
        fig.update_yaxes(range=lim)
        ui.plot(fig)
    top = test.nlargest(4, "actual")
    ui.caption(f"In the scatter, points on the dashed line are perfect forecasts and points below it are weeks the model "
               f"came in too low; red diamonds are holiday weeks, and most of the big misses are among them. In the four "
               f"biggest test weeks, all at year-end, {main} came in {money((top['actual'] - top[main]).mean())} too low "
               "on average, so even the best model underpredicts the holiday peaks.")

    ui.section_head("Holidays vs. regular weeks", "Where the forecast misses most",
                    "Average miss by type of week, test weeks April 2016 to March 2020", small=True)
    diag_model = st.segmented_control("SARIMAX version", SARIMAX_MODELS, default=BEST, key="diag_model") or BEST
    hb = by_holiday[by_holiday["model"] == diag_model].set_index("holiday").reindex(["Regular week"] + HOLIDAYS)
    c1, c2 = st.columns([2, 1])
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Bar(x=hb.index, y=hb["mean_abs_error"] / 1e6, name="Average miss (size)",
                             marker=dict(color=[TAUPE if i == "Regular week" else RED for i in hb.index], cornerradius=4),
                             text=[f"${v / 1e6:.1f}M" for v in hb["mean_abs_error"]], textposition="outside",
                             cliponaxis=False, textfont=dict(family=ui.MONO, size=12, color=INK),
                             customdata=hb["weeks"],
                             hovertemplate="%{x}: average miss $%{y:.2f}M over %{customdata} weeks<extra></extra>"))
        fig.add_trace(go.Scatter(x=hb.index, y=hb["mean_error"] / 1e6, name="Average bias (actual − forecast)",
                                 mode="markers", marker=dict(color=INK, size=11, symbol="diamond"),
                                 hovertemplate="%{x}: actual − forecast $%{y:+.2f}M<extra></extra>"))
        fig.add_hline(y=0, line_color=INK, line_width=1)
        ui.style(fig, height=380)
        lo_t = int(np.floor(min(0, hb["mean_error"].min() / 1e6)))
        hi_t = int(np.ceil(hb["mean_abs_error"].max() / 1e6)) + 1
        tv = list(range(lo_t, hi_t + 1, 2 if hi_t - lo_t > 6 else 1))
        fig.update_yaxes(tickvals=tv, ticktext=[f"{'−' if v < 0 else ''}${abs(v)}M" for v in tv])
        fig.update_xaxes(tickfont=dict(family=ui.SANS, size=12, color=INK))
        ui.plot(fig)
    with c2:
        b = bands_tbl.loc[diag_model]
        ui.html(f"""
        <div class="card">
          <div class="tag">Planning bands · {diag_model}</div>
          <div style="border-top:1.6px dashed {RED};margin:8px 0"></div>
          <h4 style="color:{RED}">Regular weeks: ±{money(b['band_regular'])}</h4>
          <p style="color:{INK}">covered {b['coverage_regular']:.0f}% of regular test weeks</p>
          <div style="border-top:1.6px dashed {RED};margin:10px 0"></div>
          <h4 style="color:{RED}">Holiday weeks: ±{money(b['band_holiday'])}</h4>
          <p style="color:{INK}">covered {b['coverage_holiday']:.0f}% of holiday test weeks</p>
          <div style="border-top:1.6px dashed {RED};margin:10px 0"></div>
          <h4 style="color:{INK}">One band for all: ±{money(b['band_all'])}</h4>
          <p style="color:{INK}">covered {b['coverage_single_regular']:.0f}% of regular weeks but only
             {b['coverage_single_holiday']:.0f}% of holiday weeks</p>
        </div>""")
    worst_h = hb.drop("Regular week")["mean_abs_error"].idxmax()
    ui.caption(f"{diag_model} misses a regular week by {money(hb.loc['Regular week', 'mean_abs_error'])} on average but "
               f"{worst_h} week by {money(hb.loc[worst_h, 'mean_abs_error'])}, and it comes in too low at Christmas "
               f"(by {money(hb.loc['Christmas', 'mean_error'])}) and Thanksgiving (by {money(hb.loc['Thanksgiving', 'mean_error'])}). "
               "The bands are the 90th percentile of one-week-ahead misses in 2013–15 validation, measured separately "
               "for each type of week, so a holiday gets a wider buffer instead of one band that's too wide for most "
               "weeks and too narrow for the holidays.")
    ui.producer_move(f"Use ±{money(b['band_regular'], 1)} as the weekly buffer for regular weeks and "
                     f"±{money(b['band_holiday'], 1)} for holiday weeks, and treat Christmas and Thanksgiving forecasts "
                     "as floors rather than ceilings.")

    ui.section_head("Budget buffer", "Regular-week accuracy by month",
                    f"{diag_model}'s average miss and bias by month, holiday weeks excluded", small=True)
    bm = by_month_all[(by_month_all["model"] == diag_model) & (by_month_all["scope"] == "regular")].set_index("month").reindex(range(1, 13))
    bm_all = by_month_all[(by_month_all["model"] == diag_model) & (by_month_all["scope"] == "all")].set_index("month").reindex(range(1, 13))
    risky = bm["mean_abs_error"].nlargest(2).index
    fig = go.Figure()
    fig.add_trace(go.Bar(x=MONTHS, y=bm["mean_abs_error"] / 1e6, name="Average miss, regular weeks",
                         marker=dict(color=[RED if i in risky else TAUPE for i in bm.index], cornerradius=4),
                         text=[f"${v / 1e6:.1f}M" for v in bm["mean_abs_error"]], textposition="outside",
                         cliponaxis=False, textfont=dict(family=ui.MONO, size=12, color=INK),
                         hovertemplate="%{x}: average miss $%{y:.2f}M<extra>Regular weeks</extra>"))
    fig.add_trace(go.Scatter(x=MONTHS, y=bm_all["mean_abs_error"] / 1e6, mode="markers", name="With holiday weeks",
                             marker=dict(symbol="line-ew-open", size=26, color=MUTED, line=dict(width=2.5)),
                             hovertemplate="%{x} with holiday weeks: $%{y:.2f}M<extra></extra>"))
    fig.add_trace(go.Scatter(x=MONTHS, y=bm["mean_error"] / 1e6, name="Average bias (actual − forecast)",
                             mode="markers", marker=dict(color=INK, size=10, symbol="diamond"),
                             hovertemplate="%{x}: actual − forecast $%{y:+.2f}M<extra></extra>"))
    fig.add_hline(y=0, line_color=INK, line_width=1)
    ui.style(fig, height=360)
    fig.update_yaxes(tickvals=[-1, 0, 1, 2, 3, 4], ticktext=["−$1M", "$0", "$1M", "$2M", "$3M", "$4M"])
    ui.plot(fig)
    ui.caption(f"Once holiday weeks are set aside, {MONTHS[risky[0] - 1]} and {MONTHS[risky[1] - 1]} are the hardest "
               f"regular months to forecast (about {money(bm.loc[risky[0], 'mean_abs_error'], 1)} and "
               f"{money(bm.loc[risky[1], 'mean_abs_error'], 1)} per week). January's miss falls from "
               f"{money(bm_all.loc[1, 'mean_abs_error'], 1)} to {money(bm.loc[1, 'mean_abs_error'], 1)} without New "
               "Year's week, so most of the January problem in our slides is the holiday itself.")

    ui.section_head("Settings", "Best hyperparameters for each model", small=True)
    rf = hyper["Random forest"]
    ui.table(["Model", "Best settings", "How chosen"], [
        ["SARIMAX + all holidays (best)",
         "Same as SARIMAX, plus holiday-week flags for Presidents' Day, Easter & spring break, Memorial Day, July 4 "
         "and Labor Day", "Lowest validation error"],
        ["SARIMAX (in slides)",
         "order (1,1,1), seasonal_order (1,0,0,52), log revenue; exog: week and month sin/cos, Christmas, "
         "New Year's, Thanksgiving; enforce_stationarity=False, enforce_invertibility=False",
         "Lowest validation error among the original methods"],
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

    model_name = st.segmented_control("Model", [SLIDE_MODEL, HOL_MODEL, "Linear regression", "Random forest"],
                                      default=SLIDE_MODEL) or SLIDE_MODEL

    if model_name in SARIMAX_MODELS:
        horizon = st.slider("Weeks ahead (from March 1, 2020)", 1, 12, 1)
        future = pd.date_range(pd.Timestamp(meta["data_end"]) + pd.Timedelta(days=7), periods=horizon, freq="7D")
        exog = sarimax_exog(future, TIME_ORIGIN, meta["sarimax_variants"][model_name])
        fc = np.exp(models[model_name].get_forecast(horizon, exog=exog).predicted_mean.to_numpy())
        hol_lbl = holiday_labels(future)
        half = np.array([band_for(model_name, h) for h in hol_lbl])
        tgt, tgt_date, tgt_half, tgt_hol = fc[-1], future[-1], half[-1], hol_lbl.iloc[-1]
        lo_, hi_ = tgt - tgt_half, tgt + tgt_half
        kind = f"{tgt_hol} week · holiday band" if isinstance(tgt_hol, str) else "regular week · regular band"

        ui.html(f"""
        <div class="grid g2" style="margin-top:10px">
          <div><div class="kv">Forecast revenue · week ending {tgt_date:%b %d, %Y}</div>
               <div class="big">{money(tgt)}</div>
               <div class="caption">Broadway-wide gross, {horizon} week{'s' if horizon > 1 else ''} after the last known week ({kind})</div></div>
          <div><div class="kv">Planning band</div>
               <div class="big" style="font-size:clamp(2rem,4.5vw,3.2rem)">{money(lo_)} to {money(hi_)}</div>
               <div class="caption">±{money(tgt_half)}: 90th percentile of validation misses in
                 {'holiday' if isinstance(tgt_hol, str) else 'regular'} weeks</div></div>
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
                x=list(future) + list(future[::-1]), y=list((fc + half) / 1e6) + list((fc - half)[::-1] / 1e6),
                fill="toself", fillcolor="rgba(233,201,204,0.75)", line=dict(width=0), name="Planning band",
                hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[hist["week_ending"].iloc[-1], future[0]],
                                 y=[hist["gross_grid"].iloc[-1] / 1e6, fc[0] / 1e6], mode="lines",
                                 line=dict(color=RED, width=2, dash="dot"), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=future, y=fc / 1e6, name=f"{model_name} forecast", mode="lines+markers",
            line=dict(color=RED, width=3, dash="dash"),
            marker=dict(size=[13 if isinstance(h, str) else 9 for h in hol_lbl],
                        symbol=["diamond" if isinstance(h, str) else "circle" for h in hol_lbl]),
            error_y=dict(type="data", array=half / 1e6, color=RED, thickness=1.5, width=6, visible=horizon == 1),
            customdata=np.c_[(fc - half) / 1e6, (fc + half) / 1e6, hol_lbl.fillna("Regular week")],
            hovertemplate="$%{y:.2f}M (band $%{customdata[0]:.2f}M–$%{customdata[1]:.2f}M)<br>%{customdata[2]}"
                          "<extra>Forecast</extra>"))
        ui.style(fig, height=380)
        fig.update_yaxes(tickprefix="$", ticksuffix="M")
        fig.update_layout(hovermode="x unified")
        ui.plot(fig)
        b = BANDS[model_name]
        ui.caption(f"The band widens to ±{money(b['holiday'])} in holiday weeks (diamonds) and is ±{money(b['regular'])} "
                   f"in regular weeks, the 90th percentile of {model_name}'s one-week-ahead misses in 2013–15 validation "
                   f"for each type of week. Our slides used a single ±{money(BAND_SLIDES)} band for every week; expect "
                   "more uncertainty the further ahead you look, since the bands were measured one week ahead.")

        rows = []
        for d, f, h, hw in zip(future, fc, hol_lbl, half):
            sw = season_week_of(d)
            rows.append([f"{d:%b %d, %Y}", h if isinstance(h, str) else "Regular week", money(f),
                         f"{money(f - hw)} – {money(f + hw)}", f"Week {sw} · {zone(wk.loc[sw, 'gross'])}"])
        ui.table(["Week ending", "Type of week", "Forecast", "Planning band", "Season week · typical demand"], rows)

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
            cal = calendar_features(pd.DatetimeIndex([pd.Timestamp.fromisocalendar(2019, week_of_year, 7)]),
                                    TIME_ORIGIN).iloc[0]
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
                   "much less than the real calendar does because last week's revenue carries most of the signal, and "
                   "these models have no holiday inputs; the SARIMAX models, which model the yearly cycle and the "
                   "holidays directly, are the better planning tools.")

ui.html('<div class="footer"><span>BANA 212 · Team 7</span><span>Source: Playbill, via Alex Cookson’s Broadway '
        'grosses dataset · CPI: US Bureau of Labor Statistics</span></div>')
