"""Broadway Box Office Seasonality: Team 7, BANA 212.

A planning tool for producers, built on 35 years of weekly Broadway grosses.
This app only reads files written by train_and_save.py (models/ and data/).
It never fits or retrains a model.
"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlencode

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from statsmodels.tsa.statespace.sarimax import SARIMAXResults

import ui
from ticket import tear_ticket
from calendar_features import HOLIDAY_GROUPS, HOLIDAY_NOTES, HOLIDAYS, calendar_features, holiday_labels, sarimax_exog

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
               "October", "November", "December"]
SLIDE_MODEL = "SARIMAX"
HOL_MODEL = "SARIMAX + all holidays"
NY, PD = "New Year's", "Presidents' Day"
SARIMAX_MODELS = [SLIDE_MODEL, HOL_MODEL]
MODEL_NAMES = [HOL_MODEL, SLIDE_MODEL, "Linear regression", "Random forest", "Same as last week", "Same week last year"]
# Plain names for the planning tool; technical names stay on the Model performance tab
PLAIN = {HOL_MODEL: "Seasonal forecast · recommended", SLIDE_MODEL: "Seasonal forecast · slide version",
         "Linear regression": "What-if · trend model", "Random forest": "What-if · pattern model"}
MODEL_CODES = {"best": HOL_MODEL, "slides": SLIDE_MODEL, "lr": "Linear regression", "rf": "Random forest"}
CODE_OF = {v: k for k, v in MODEL_CODES.items()}

st.set_page_config(page_title="Broadway Box Office Seasonality", page_icon="🎟️", layout="wide")
ui.apply_theme(st.context.theme.type == "dark")
ui.inject_css()
BLUSH, INK, MUTED, PAPER, RED, RULE, SAND, TAUPE = ui.BLUSH, ui.INK, ui.MUTED, ui.PAPER, ui.RED, ui.RULE, ui.SAND, ui.TAUPE
_ua = str(st.context.headers.get("User-Agent", "")).lower()
IS_MOBILE = any(k in _ua for k in ("mobi", "iphone", "android"))  # phones get horizontal month charts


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
L = lifts
bands_tbl = T["bands"].set_index("model")
by_month_all, by_holiday = T["by_month"], T["by_holiday"]
models = load_models(tuple(meta["sarimax_files"].items()))

BAND_SLIDES = meta["band_halfwidth"]
BANDS = meta["bands"]
TIME_ORIGIN = pd.Timestamp(meta["time_origin"])
FEATURES = meta["features"]
DATA_END = pd.Timestamp(meta["data_end"])
TODAY = pd.Timestamp.today().normalize()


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
peak = wk.loc[31]
feb = wk.loc[34:37]
summer = monthly_reg.loc[[7, 8]]
spring = monthly_reg.loc[[4, 5]]
best_b = BANDS[BEST]
RECENT_BROADWAY = weekly.dropna(subset=["gross_grid"]).tail(13)["gross_grid"].mean()


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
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


def coverage_for(model: str, holiday) -> float:
    return bands_tbl.loc[model, "coverage_holiday" if isinstance(holiday, str) else "coverage_regular"]


def season_week_of(date: pd.Timestamp) -> int:
    iso = int(pd.Timestamp(date).isocalendar()[1])
    if iso in ISO_TO_SEASON_WEEK.index:
        return min(int(ISO_TO_SEASON_WEEK.loc[iso]), 52)
    nearest = ISO_TO_SEASON_WEEK.index[np.argmin(np.abs(ISO_TO_SEASON_WEEK.index - iso))]
    return min(int(ISO_TO_SEASON_WEEK.loc[nearest]), 52)


def week_ending(d) -> pd.Timestamp:
    """Sunday that ends the Monday-Sunday reporting week containing d."""
    d = pd.Timestamp(d).normalize()
    return d + pd.Timedelta(days=6 - d.dayofweek)


def week_label(sunday, year: bool = True) -> str:
    """'Mar 2–8, 2020' for the Monday–Sunday week ending on `sunday`."""
    sun = pd.Timestamp(sunday)
    mon = sun - pd.Timedelta(days=6)
    text = f"{mon:%b} {mon.day}–{sun.day}" if mon.month == sun.month else f"{mon:%b} {mon.day}–{sun:%b} {sun.day}"
    return f"{text}, {sun.year}" if year else text


SHORT = {"Easter & spring break": "Easter"}


def holiday_of(sunday: pd.Timestamp):
    lbl = holiday_labels(pd.DatetimeIndex([sunday])).iloc[0]
    return lbl if isinstance(lbl, str) else None


def next_holiday_date(name: str, start: pd.Timestamp = TODAY) -> pd.Timestamp:
    sundays = pd.date_range(week_ending(start), periods=60, freq="7D")
    return sundays[holiday_labels(sundays) == name][0]


def next_date_for_season_week(w: int, start: pd.Timestamp = TODAY) -> pd.Timestamp:
    for d in pd.date_range(week_ending(start), periods=60, freq="7D"):
        if season_week_of(d) == w:
            return d
    return week_ending(start)


def next_month_day(month: int, day: int) -> pd.Timestamp:
    d = pd.Timestamp(TODAY.year, month, day)
    return week_ending(d if d >= TODAY else pd.Timestamp(TODAY.year + 1, month, day))


PRESETS = {
    "Thanksgiving": lambda: next_holiday_date("Thanksgiving"),
    "Christmas": lambda: next_holiday_date("Christmas"),
    "New Year's": lambda: next_holiday_date(NY),
    "Early February": lambda: next_month_day(2, 3),
    "Presidents' Day": lambda: next_holiday_date(PD) + pd.Timedelta(weeks=1),
    "Easter": lambda: next_holiday_date("Easter & spring break"),
    "Memorial Day": lambda: next_holiday_date("Memorial Day"),
    "July 4": lambda: next_holiday_date("July 4"),
    "Labor Day": lambda: next_holiday_date("Labor Day"),
    "Mid-September": lambda: next_month_day(9, 12),
}


def moves_for_week(w: int, r: pd.Series, holiday: str | None = None, year: int | None = None) -> list[str]:
    """Plain-language planning notes for one week, from the seasonal averages."""
    out = []
    if holiday:
        lift = L.loc[holiday, "gross_lift"]
        verb = "Price at the top of your range." if lift > 0 else "Plan a promotion to fill seats."
        out.append(f"<b>{holiday} week{f' in {year}' if year else ''}.</b> Broadway usually takes in {pct(lift)} "
                   f"vs. a regular week that month. {verb}")
    elif w in WEEK_HOL.index and WEEK_HOL.loc[w, "share"] >= 40:
        out.append(f"This week is often {WEEK_HOL.loc[w, 'holiday']}, but not in {year}, so expect a regular week.")
    if r["gross"] >= 15 and not (holiday and L.loc[holiday, "gross_lift"] < 0):
        out.append(f"Peak demand ({pct(r['gross'])} vs. an average week), and tickets already sell "
                   f"{pct(r['price'])} higher. Hold back discounts.")
    if r["capacity"] >= 83 and r["price"] < 3 and r["gross"] < 15:
        out.append(f"Houses are {r['capacity']:.0f}% full but prices barely move ({pct(r['price'], 1)}). "
                   "Try a higher price.")
    if r["capacity"] < 77:
        out.append(f"Theaters are only {r['capacity']:.0f}% full (usual: {OVERALL_CAP:.0f}%). Discounts and "
                   "marketing have the most empty seats to fill.")
    if r["shows"] <= -10 and r["per_show"] >= -1:
        out.append(f"Broadway is down because {abs(r['shows']):.0f}% fewer shows are running; open shows keep their "
                   "usual crowd. No need to cut prices.")
    if r["shows"] >= 15:
        out.append(f"{pct(r['shows'])} more shows than usual compete for the audience. Budget marketing to stand out.")
    if r["gross"] <= -15 and not any("Theaters are only" in o for o in out):
        out.append("A slow week for all of Broadway. Plan cash flow for lower grosses.")
    if 5 <= r["gross"] < 15 and len(out) < 2:
        out.append(f"Above-average demand ({pct(r['gross'])}). Keep full prices and limit discounts.")
    if -15 < r["gross"] <= -5 and len(out) < 2:
        out.append(f"Below-average demand ({pct(r['gross'])}). Targeted promotions or group sales can help.")
    if not out:
        out.append(f"A typical week ({pct(r['gross'])}). Standard pricing.")
    return out[:3]


def selected_point(key: str, curve: int | None = None):
    """The point a user clicked on a Plotly chart (stored by Streamlit under `key`), or None."""
    ev = st.session_state.get(key)
    try:
        pts = ev["selection"]["points"]
    except (TypeError, KeyError):
        return None
    pts = [p for p in pts if curve is None or p.get("curve_number") == curve]
    return pts[0] if pts else None


def clickable(fig: go.Figure) -> go.Figure:
    """Keep every mark at full strength after a click; our own highlight shows the selection."""
    fig.update_traces(selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
                      selector=lambda t: t.type in ("bar", "scatter"))
    fig.update_layout(clickmode="event+select", dragmode=False)
    return fig


def month_bar(vals, name: str, hover: str, **kw) -> go.Bar:
    """A bar per month: vertical on desktop, horizontal on phones (12 readable rows).

    `hover` uses {m} for the month and {v:fmt} for the value."""
    m, axis = ("%{y}", "y") if IS_MOBILE else ("%{x}", "x")
    val_axis = "x" if IS_MOBILE else "y"
    ht = hover.replace("{m}", m).replace("{v", "%{" + val_axis)
    if IS_MOBILE:
        return go.Bar(y=MONTHS, x=list(vals), orientation="h", name=name, hovertemplate=ht, **kw)
    return go.Bar(x=MONTHS, y=list(vals), name=name, hovertemplate=ht, **kw)


def finish_month_chart(fig: go.Figure, height: int, legend: bool, value_axis: bool = True) -> None:
    if IS_MOBILE:
        fig.add_vline(x=0, line_color=INK, line_width=1.2)
        ui.style(fig, height=max(height, 600), legend=legend)
        fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(family=ui.MONO, color=INK, size=12))
        fig.update_xaxes(ticksuffix="%", showgrid=value_axis, gridcolor=RULE, showticklabels=value_axis)
        fig.update_layout(bargap=0.22)
    else:
        fig.add_hline(y=0, line_color=INK, line_width=1.2)
        ui.style(fig, height=height, legend=legend, ypct=True)
        if not value_axis:
            fig.update_yaxes(showgrid=False, showticklabels=False)


def kv(label: str, value: str) -> str:
    return (f'<div><div class="kv">{label}</div>'
            f'<div style="font-size:1.2rem;font-weight:700;color:{INK}">{value}</div></div>')


def model_label(name: str) -> str:
    if name == BEST:
        return f"{name} (best)"
    if name == SLIDE_MODEL:
        return f"{name} (in slides)"
    return {"Same as last week": "Baseline: same as last week",
            "Same week last year": "Baseline: same week last year"}.get(name, name)


# --------------------------------------------------------------------------
# Shareable links: read the view from the URL once per session
# --------------------------------------------------------------------------
if "qp_loaded" not in st.session_state:
    st.session_state["qp_loaded"] = True
    qp = st.query_params
    if qp.get("model") in MODEL_CODES:
        st.session_state["plan_model"] = MODEL_CODES[qp["model"]]
    try:
        st.session_state["fc_from_url"] = week_ending(qp["fcweek"])
    except (KeyError, ValueError, TypeError):
        pass
    for key, param in (("plan_date", "date"), ("wi_date", "whatif")):
        try:
            st.session_state[key] = pd.Timestamp(qp[param]).date()
        except (KeyError, ValueError, TypeError):
            pass
if "plan_model" not in st.session_state:
    st.session_state["plan_model"] = HOL_MODEL
share_params: dict[str, str] = {}


# --------------------------------------------------------------------------
# Top bar and tabs
# --------------------------------------------------------------------------
curtain = ("" if st.session_state.get("curtain_done") else
           '<div class="curtain" aria-hidden="true"><div class="l"></div><div class="r"></div></div>')
st.session_state["curtain_done"] = True
ui.html(f'{curtain}<div class="topbar"><span class="brand"><span class="bulbs" aria-hidden="true">'
        f'{"<i></i>" * 5}</span>Broadway Box Office Seasonality</span>'
        '<span class="meta">BANA 212 · Team 7 · Brandt Tabula · Celine Sun · Huong Le · Mikhail Orlov</span></div>')
tab_plan, tab_sum, tab_desc, tab_model = st.tabs(["01 · Plan ahead", "02 · Executive summary",
                                                 "03 · Descriptive analytics", "04 · Model performance"])

# ==========================================================================
# 01 Plan ahead (interactive prediction)
# ==========================================================================
with tab_plan:
    ui.section_head("", "What will Broadway take in?",
                    "Pick a day or jump to a holiday to see a week's likely revenue and the range to budget for. "
                    "Further down, see what any week of the year usually brings.", first=True)
    ui.html('<div class="banner slim"><b>Historical demo</b> · Our data ends on March 1, 2020, so this forecasts the '
            'year after that (March 2020 to February 2021) as it looked at the time. COVID-19 closed Broadway on '
            'March 12, so those weeks never happened.</div>')

    model_name = st.segmented_control(
        "Forecast", list(PLAIN), format_func=PLAIN.get, key="plan_model",
        help="Seasonal forecast: our time-series model (SARIMAX), which knows the yearly cycle and every holiday. "
             "The slide version knows only Thanksgiving, Christmas and New Year's. The what-if models let you change "
             "the inputs yourself.") or HOL_MODEL
    ui.html(f'<div class="note">Technical name: {model_name}. Accuracy for every model is on the Model performance '
            'tab.</div>')
    share_params["model"] = CODE_OF[model_name]

    if model_name in SARIMAX_MODELS:
        H = 52
        future = pd.date_range(DATA_END + pd.Timedelta(days=7), periods=H, freq="7D")
        exog = sarimax_exog(future, TIME_ORIGIN, meta["sarimax_variants"][model_name])
        fc = np.exp(models[model_name].get_forecast(H, exog=exog).predicted_mean.to_numpy())
        hol_lbl = holiday_labels(future)
        mult = np.array((meta.get("horizon_multipliers", {}).get(model_name) or [1.0] * H)[:H])
        half = np.array([band_for(model_name, h) for h in hol_lbl]) * mult
        labels = [week_label(x) for x in future]
        FC_CURVE = 3
        first_wk, last_wk = future[0], future[-1]
        quick = {"Next week": first_wk}
        for dd, hh in zip(future, hol_lbl):
            if isinstance(hh, str) and SHORT.get(hh, hh) not in quick:
                quick[SHORT.get(hh, hh)] = dd

        if "fc_from_url" in st.session_state:
            st.session_state["fc_sel"] = st.session_state.pop("fc_from_url")
        sel = st.session_state.get("fc_sel")
        if sel is None or not (first_wk <= pd.Timestamp(sel) <= last_wk):
            sel = first_wk
        st.session_state["fc_sel"] = week_ending(sel)
        if "fc_day" not in st.session_state or week_ending(st.session_state["fc_day"]) != st.session_state["fc_sel"]:
            st.session_state["fc_day"] = st.session_state["fc_sel"].date()

        def _set_sel(sunday):
            st.session_state["fc_sel"] = week_ending(sunday)
            st.session_state["fc_day"] = week_ending(sunday).date()

        def _fc_day():
            if st.session_state.get("fc_day"):
                st.session_state["fc_sel"] = week_ending(st.session_state["fc_day"])

        def _fc_quick():
            name = st.session_state.get("fc_quick")
            if name:
                _set_sel(quick[name])
                st.session_state["fc_quick"] = None

        def _fc_click():
            p = selected_point("fc_chart", curve=FC_CURVE)
            if p is not None:
                _set_sel(future[int(p["point_index"])])

        c1, _ = st.columns([1, 3])
        c1.date_input("Pick any day", key="fc_day", min_value=(first_wk - pd.Timedelta(days=6)).date(),
                      max_value=last_wk.date(), on_change=_fc_day, format="MM/DD/YYYY",
                      help="Any day from March 2, 2020 to February 28, 2021. We forecast the Monday–Sunday week "
                           "it falls in.")
        st.pills("Or jump to", list(quick), key="fc_quick", selection_mode="single", on_change=_fc_quick,
                 help="Holidays inside the forecast year. Each jumps to that holiday's week.")
        i = int(np.flatnonzero(future == st.session_state["fc_sel"])[0])
        d, f, hw, h = future[i], fc[i], half[i], hol_lbl.iloc[i]
        share_params["fcweek"] = str(d.date())
        sw = season_week_of(d)
        kind = f"{SHORT.get(h, h)} week" if isinstance(h, str) else "Regular week"
        ahead = i + 1
        tid = f"{CODE_OF[model_name]}|{d.date()}"
        shortlist = st.session_state.setdefault("shortlist", [])
        saved = any(x["id"] == tid for x in shortlist)

        c1, c2 = st.columns([1, 1.6])
        with c1:
            widen = (f" It's {ahead} weeks out, so the range is {mult[i]:.1f}× wider than for next week."
                     if mult[i] > 1.05 else "")
            main_html = f"""
              <div class="k">Likely Broadway revenue</div>
              <div class="fval">{money(f)}</div>
              <div class="trio">
                <div><div class="k">Plan for at least</div><div class="v">{money(f - hw, 1)}</div></div>
                <div><div class="k">Could reach</div><div class="v">{money(f + hw, 1)}</div></div>
              </div>
              <div class="fnote">In our four test years, {coverage_for(model_name, h):.0f}% of
                {'holiday' if isinstance(h, str) else 'regular'} weeks landed inside this kind of range.{widen}</div>"""
            hint = '<div class="hint">Saved ✓</div>' if saved else '<div class="hint">Tear to save ➜</div>'
            stub_html = (f'<div class="k">Week of</div><div class="d">{week_label(d, year=False)}</div>'
                         f'<div class="k">{d:%Y}</div><div class="kind">{kind}</div>{hint}')
            res = tear_ticket(main_html, stub_html, tid, saved, key="fc_ticket")
            torn = getattr(res, "torn", None)
            if torn == tid and not saved:
                shortlist.append({"id": tid, "label": labels[i], "kind": kind, "likely": float(f),
                                  "lo": float(f - hw), "hi": float(f + hw), "model": PLAIN[model_name]})
                st.rerun()
            ui.html(f'<div class="caption" style="margin-top:12px">This time of year is usually <b>{zone(wk.loc[sw, "gross"])}</b> '
                    f'({pct(wk.loc[sw, "gross"])} vs. an average week). The season planner below says what to do.</div>')
            yours = st.number_input(
                "Your show's typical weekly gross ($ thousands)", 50, 5000, 950, 25, key="yours",
                help="Your average weekly gross over the last few months. We scale the Broadway forecast by your "
                     f"share of the market in the 13 weeks before March 1, 2020 (Broadway averaged "
                     f"{money(RECENT_BROADWAY, 1)} a week).")
            sh = yours * 1e3 / RECENT_BROADWAY
            rel = f / RECENT_BROADWAY - 1
            ui.html(f'<div class="caption">Your show: likely <b>{money(f * sh)}</b>, at least {money((f - hw) * sh)}, '
                    f'up to {money((f + hw) * sh)}. That week Broadway is forecast {abs(rel):.0%} '
                    f'{"above" if rel >= 0 else "below"} its recent average, and we assume you keep your {sh:.1%} share.</div>')
        with c2:
            hist = weekly.dropna(subset=["gross_grid"]).tail(20)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=hist["week_ending"], y=hist["gross_grid"] / 1e6, name="What Broadway took in",
                                     line=dict(color=INK, width=2.4),
                                     customdata=[week_label(x) for x in hist["week_ending"]],
                                     hovertemplate="Week of %{customdata}<br>Broadway took in $%{y:.1f}M<extra></extra>"))
            fig.add_trace(go.Scatter(x=list(future) + list(future[::-1]),
                                     y=list((fc + half) / 1e6) + list((fc - half)[::-1] / 1e6),
                                     fill="toself", fillcolor=ui.BAND_FILL, line=dict(width=0),
                                     name="Range to budget for", hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=[hist["week_ending"].iloc[-1], future[0]],
                                     y=[hist["gross_grid"].iloc[-1] / 1e6, fc[0] / 1e6], mode="lines",
                                     line=dict(color=RED, width=2, dash="dot"), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(
                x=future, y=fc / 1e6, name="Forecast", mode="lines+markers", line=dict(color=RED, width=2.4, dash="dash"),
                marker=dict(size=[13 if isinstance(x, str) else 7 for x in hol_lbl],
                            symbol=["diamond" if isinstance(x, str) else "circle" for x in hol_lbl], color=RED),
                customdata=np.c_[(fc - half) / 1e6, (fc + half) / 1e6,
                                 [f"{SHORT.get(x, x)} week" if isinstance(x, str) else "Regular week" for x in hol_lbl],
                                 labels],
                hovertemplate="Week of %{customdata[3]}<br>Likely $%{y:.1f}M (range $%{customdata[0]:.1f}M–"
                              "$%{customdata[1]:.1f}M)<br>%{customdata[2]} · click to select<extra></extra>"))
            fig.add_trace(go.Scatter(x=[d], y=[f / 1e6], mode="markers", showlegend=False, hoverinfo="skip",
                                     marker=dict(size=22, color="rgba(0,0,0,0)", line=dict(color=INK, width=2.5))))
            fig.add_vline(x=pd.Timestamp("2020-03-12"), line_color=MUTED, line_width=1, line_dash="dot")
            fig.add_annotation(x=pd.Timestamp("2020-03-12"), y=1, yref="paper", text="COVID closure", showarrow=False,
                               xanchor="left", xshift=4, font=dict(family=ui.MONO, size=11, color=MUTED))
            ui.style(fig, height=430)
            fig.update_yaxes(tickprefix="$", ticksuffix="M")
            st.plotly_chart(clickable(fig), key="fc_chart", on_select=_fc_click, selection_mode="points",
                            width="stretch", config=ui.PLOT_CONFIG)

        # ---- shortlist built from torn-off stubs ----
        if shortlist:
            stubs = "".join(f'<div class="ministub"><div class="k">{x["kind"]}</div><div class="d">{x["label"]}</div>'
                            f'<div class="v">{money(x["likely"], 1)}</div><div class="r">{money(x["lo"], 1)}–'
                            f'{money(x["hi"], 1)}</div></div>' for x in shortlist)
            tot, floor = sum(x["likely"] for x in shortlist), sum(x["lo"] for x in shortlist)
            ui.html(f'<div class="shortlist-head"><span class="kv">Your shortlist · {len(shortlist)} '
                    f'week{"s" if len(shortlist) > 1 else ""}</span><span class="caption" style="margin:0">Together: '
                    f'likely <b>{money(tot, 1)}</b>; plan for at least {money(floor, 1)}</span></div>'
                    f'<div class="shortlist">{stubs}</div>')
            if st.button("Clear shortlist", key="sl_clear", type="tertiary"):
                st.session_state["shortlist"] = []
                st.rerun()
        else:
            ui.html('<div class="note">Tip: tear off a ticket stub (drag it right or tap it) to collect weeks in a '
                    'shortlist and see their combined revenue.</div>')

        b = BANDS[model_name]
        ui.caption(f"The solid line is what Broadway actually took in; red dashes are the forecast and the shaded area is the range "
                   f"to budget for. The range is wider on holiday weeks (◆), ±{money(b['holiday'], 1)} instead of "
                   f"±{money(b['regular'], 1)} next week, and it keeps widening the further ahead you look. These weeks "
                   "never happened: COVID-19 closed Broadway on March 12, 2020.")
        with st.expander("How the forecast and range are calculated"):
            ui.html(f"""<div class="caption">The forecast comes from {model_name}, a time-series model (SARIMAX, order
              (1,1,1) with a 52-week seasonal term) of log weekly revenue, with week-of-year, month and holiday-week
              inputs. Its parameters were estimated on data before April 2016 and it was then run through every week to
              March 1, 2020. For next week the range is the 90th percentile of its one-week-ahead misses in the 2013–15
              validation years, measured separately for regular weeks (±{money(b['regular'])}) and holiday weeks
              (±{money(b['holiday'])}); in the 2016–20 test it covered {bands_tbl.loc[model_name, 'coverage_regular']:.0f}%
              of regular and {bands_tbl.loc[model_name, 'coverage_holiday']:.0f}% of holiday weeks. For weeks further out
              the range is scaled up by how much the misses grew when the same model forecast 1 to 52 weeks ahead from
              25 starting points in 2013–14 (×{mult[12]:.1f} at 13 weeks, ×{mult[25]:.1f} at 26, ×{mult[51]:.1f} at 52).
              Our slides used one ±{money(BAND_SLIDES)} band for every week.</div>""")
        with st.expander("All 52 weeks as a table"):
            rows = []
            for lab, ff, hh, hw_, dd in zip(labels, fc, hol_lbl, half, future):
                rows.append([lab, SHORT.get(hh, hh) if isinstance(hh, str) else "Regular week", money(ff),
                             money(ff - hw_), money(ff + hw_), zone(wk.loc[season_week_of(dd), "gross"])])
            ui.table(["Week of", "Type of week", "Likely", "Plan for at least", "Could reach", "Usual demand"], rows)

    else:
        ui.html('<div class="caption">Change the inputs to see how this model responds. These models lean almost '
                'entirely on last week\'s revenue, so use the seasonal forecast for real planning.</div>')
        if "wi_date" not in st.session_state:
            st.session_state["wi_date"] = st.session_state.get("wi_saved", (DATA_END + pd.Timedelta(days=7)).date())

        def _wi_click():
            p = selected_point("wi_chart", curve=0)
            if p is not None:
                yr = pd.Timestamp(st.session_state["wi_date"]).year
                st.session_state["wi_date"] = pd.Timestamp.fromisocalendar(yr, int(p["x"]), 7).date()

        c1, c2, c3 = st.columns(3)
        c1.date_input("Week to predict", key="wi_date", format="MM/DD/YYYY",
                      help="Any date. The model uses its week of the year; you can also click the chart.")
        last_rev = c2.number_input("Broadway's revenue last week ($M)", 10.0, 70.0,
                                   round(means["gross_lag_1"] / 1e6, 1), 0.5,
                                   help="Total for all of Broadway. We assume the weeks before were similar.")
        shows = c3.number_input("Shows running last week", 15, 45, int(round(means["shows_lag_1"])), 1,
                                help="How many Broadway shows reported grosses last week.")
        share_params["whatif"] = str(st.session_state["wi_date"])
        st.session_state["wi_saved"] = st.session_state["wi_date"]
        sunday = week_ending(st.session_state["wi_date"])
        week = min(int(sunday.isocalendar()[1]), 52)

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
            <div class="fticket">
              <div class="fmain">
                <div class="k">{PLAIN[model_name]}</div>
                <div class="fval">{money(pred)}</div>
                <div class="fnote"><b>{change * 100:+.1f}%</b> vs. last week's {money(last_rev * 1e6, 1)}. In the test
                  years this model missed by {money(m.loc[model_name, 'MAE'], 1)} a week on average.</div>
              </div>
              <div class="fstub"><div class="k">Week of</div><div class="d">{week_label(sunday, year=False)}</div>
                <div class="k">{sunday:%Y}</div></div>
            </div>""")
            with st.expander("What else the model assumes"):
                ui.html(f"""<div class="caption">{model_name}. Inputs you don't set are held at their averages over
                  April 2016 to March 2020: revenue a year earlier ({money(means['gross_lag_52'])}), performances
                  ({means['performances_lag_1']:.0f}), seats sold ({means['seats_sold_lag_1']:,.0f}) and the long-run
                  trend. Last week's revenue is also used for the 2- and 4-week lags and the 4- and 13-week
                  averages.</div>""")
        with c2:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=list(range(1, 53)), y=curve / 1e6, name="Prediction for each week",
                                     mode="lines+markers", line=dict(color=TAUPE, width=2.6), marker=dict(size=7),
                                     customdata=[f"{pd.Timestamp.fromisocalendar(2019, w, 7):%b %d}" for w in range(1, 53)],
                                     hovertemplate="Week of %{customdata}: $%{y:.1f}M · click to select<extra></extra>"))
            fig.add_trace(go.Scatter(x=[week], y=[pred / 1e6], mode="markers", name="Selected week", hoverinfo="skip",
                                     marker=dict(color=RED, size=15, line=dict(color=PAPER, width=2))))
            fig.add_hline(y=last_rev, line_color=MUTED, line_dash="dot", annotation_text="Last week",
                          annotation_position="bottom right", annotation_font=dict(family=ui.MONO, color=MUTED))
            ui.style(fig, height=340)
            lo, hi = min(curve.min() / 1e6, last_rev), max(curve.max() / 1e6, last_rev)
            fig.update_yaxes(range=[lo * 0.8, hi * 1.2], tickprefix="$", ticksuffix="M")
            fig.update_xaxes(tickmode="array", tickvals=[1, 9, 18, 27, 36, 44], ticktext=["Jan", "Mar", "May", "Jul",
                                                                                          "Sep", "Nov"])
            st.plotly_chart(clickable(fig), key="wi_chart", on_select=_wi_click, selection_mode="points",
                            width="stretch", config=ui.PLOT_CONFIG)
        ui.caption("The line is this model's prediction for every week of the year with your inputs; click it to pick a "
                   "week. It barely moves with the calendar, which is why the seasonal forecast is the better guide.")

    # ---------------- Season planner ----------------
    ui.section_head("Season planner", "What does a week usually bring?",
                    "Pick a date, jump to a key moment, or click a bar. Based on Broadway-wide averages over 34 seasons, "
                    "so it works for any year.", small=True)
    if "plan_date" not in st.session_state:
        st.session_state["plan_date"] = TODAY.date()

    def _preset():
        name = st.session_state.get("plan_preset")
        if name:
            st.session_state["plan_date"] = PRESETS[name]().date()
            st.session_state["plan_preset"] = None

    def _season_click():
        p = selected_point("season_chart", curve=0)
        if p is not None:
            st.session_state["plan_date"] = next_date_for_season_week(int(p["x"])).date()

    c1, _ = st.columns([1, 3])
    c1.date_input("Date", key="plan_date", format="MM/DD/YYYY",
                  help="Any date, past or future. We look at the Monday–Sunday week it falls in.")
    st.pills("Or jump to", list(PRESETS), key="plan_preset", selection_mode="single", on_change=_preset)
    sunday = week_ending(st.session_state["plan_date"])
    share_params["date"] = str(st.session_state["plan_date"])
    w_sel = season_week_of(sunday)
    r = wk.loc[w_sel]
    hol = holiday_of(sunday)
    z = zone(r["gross"])
    hol_chip = f' <span class="chip up">{hol}</span>' if hol else ""
    moves = "".join(f"<li style='margin-bottom:8px'>{t}</li>" for t in moves_for_week(w_sel, r, hol, sunday.year))
    ui.html(f"""
    <div class="card planner">
      <div>
        <div class="tag">Week of {week_label(sunday)}</div>{hol_chip}
        <div class="big {'red' if z in ('Peak', 'Strong') else ''}">{pct(r['gross'])}</div>
        <p>Broadway's usual take this week vs. an average week · <b>{z}</b></p>
      </div>
      <div class="kvgrid">
        {kv('People', pct(r['att']))}{kv('Ticket price', pct(r['price']))}
        {kv('Shows running', pct(r['shows']))}{kv('Seats per show', pct(r['per_show']))}
        {kv('Houses full', f"{r['capacity']:.0f}%")}{kv('Shows open', f"{r['n_shows']:.0f}")}
      </div>
      <div class="move" style="margin:0"><div class="tag">What to do this week</div>
        <ul style="margin:8px 0 0 0;padding-left:1.1rem;line-height:1.5;color:{INK}">{moves}</ul></div>
    </div>""")
    zones = wk["gross"].map(zone)
    colors = [RED if g >= 15 else INK if g <= -15 else TAUPE for g in wk["gross"]]
    fig = go.Figure(go.Bar(
        x=wk.index, y=wk["gross"],
        marker=dict(color=colors, cornerradius=3,
                    line=dict(color=[RED if i == w_sel else "rgba(0,0,0,0)" for i in wk.index], width=3)),
        customdata=np.c_[wk["date"], zones],
        hovertemplate="Week of ~%{customdata[0]}: %{y:+.0f}% vs. an average week · %{customdata[1]}"
                      "<br>Click to plan this week<extra></extra>"))
    fig.add_hline(y=0, line_color=INK, line_width=1)
    fig.add_annotation(x=w_sel, y=max(r["gross"], 0), text=f"{sunday - pd.Timedelta(days=6):%b} {(sunday - pd.Timedelta(days=6)).day}", showarrow=True, arrowhead=0,
                       ay=-26, ax=0, font=dict(family=ui.MONO, color=RED, size=12), arrowcolor=RED)
    ticks = [1, 14, 27, 40, 52]
    fig.update_xaxes(tickmode="array", tickvals=ticks, ticktext=[wk.loc[t, "date"] for t in ticks])
    ui.style(fig, height=300, legend=False, ypct=True)
    st.plotly_chart(clickable(fig), key="season_chart", on_select=_season_click, selection_mode="points",
                    width="stretch", config=ui.PLOT_CONFIG)
    ui.html('<div class="legend-row"><span><span class="chip up">Busy</span>15%+ above an average week</span>'
            '<span><span class="chip promo">Slow</span>15%+ below</span>'
            '<span><span class="chip test">In between</span></span></div>')

    # ---------------- Share ----------------
    st.query_params.from_dict(share_params)
    try:
        base = str(st.context.url).split("?")[0]
    except Exception:  # noqa: BLE001
        base = ""
    with st.expander("Share this view"):
        ui.html('<div class="caption">This link opens the app with the same forecast, week and date selected.</div>')
        st.code(f"{base}?{urlencode(share_params)}", language=None)

# ==========================================================================
# 02 Executive summary
# ==========================================================================
with tab_sum:
    ui.section_head("", "The calendar is the one thing you can plan around", first=True)
    ui.stats([
        (pct(peak["gross"]), "Christmas-to-New Year's week vs. an average week"),
        (f"{feb['capacity'].min():.0f}%", "full: theaters in early February, the emptiest of the year"),
        (money(m.loc[BEST, "MAE"], 1), "average weekly miss of our best forecast"),
        (f"±{money(best_b['regular'], 1)}", f"weekly budget buffer (±{money(best_b['holiday'], 1)} in holiday weeks)"),
    ])
    ui.cards([
        {"tag": "The data and what we predict",
         "body": "Playbill's weekly box office reports for every Broadway show from June 1985 to March 2020: 47,524 "
                 "reports across 1,122 shows, combined into one weekly total for the whole market. We forecast "
                 "<b>next week's total revenue</b>."},
        {"tag": "Why it matters",
         "body": "Producers set ticket prices, budgets and closing dates before they know what will sell. Broadway "
                 "follows a strong yearly rhythm, so a reliable forecast lets them plan for strong and weak weeks "
                 "instead of reacting after the fact."},
        {"tag": "How we did it and what we found",
         "body": f"Revenue peaks between Christmas and New Year's (<span class='hl'>{pct(peak['gross'])}</span>) and "
                 "bottoms out in September and February; holidays act like a season of their own. We tested six "
                 "forecasting methods on four years the models never saw. The best, SARIMAX with every holiday as an "
                 f"input, misses a typical week by <span class='hl'>{money(m.loc[HOL_MODEL, 'MAE'], 1)}</span>, "
                 f"{m.loc[HOL_MODEL, 'MAE_vs_last_week_pct']:.0f}% better than assuming next week matches this week."},
    ], cols="g3")

    ui.section_head("Takeaways", "What to do, month by month", small=True)
    mr = monthly_reg
    cal = [
        ("Jan", "promo", "Promote", "Post-holiday slump",
         f"Regular weeks {pct(mr.loc[1, 'gross'])}; New Year's week {pct(L.loc[NY, 'gross_lift'])} vs. them"),
        ("Feb", "promo", "Promote", "Discount around Presidents' Day",
         f"Regular weeks {pct(mr.loc[2, 'gross'])}; Presidents' Day {pct(L.loc[PD, 'gross_lift'])} vs. them"),
        ("Mar", "hold", "Standard", "Quiet build-up",
         f"Regular weeks {pct(mr.loc[3, 'gross'])}; Easter week {pct(L.loc['Easter & spring break', 'gross_lift'])} when early"),
        ("Apr", "stand", "Stand out", "Busy but crowded",
         f"Regular weeks {pct(mr.loc[4, 'gross'])}, with {pct(mr.loc[4, 'shows'])} more shows competing"),
        ("May", "stand", "Stand out", "Most people before the Tonys",
         f"Attendance {pct(mr.loc[5, 'att'])}; Memorial Day week {pct(L.loc['Memorial Day', 'gross_lift'])}"),
        ("Jun", "hold", "Standard", "Steady season opener", f"Regular weeks {pct(mr.loc[6, 'gross'])}"),
        ("Jul", "test", "Test prices", "Full houses, flat prices",
         f"{mr.loc[7, 'capacity']:.0f}% full, price {pct(mr.loc[7, 'price'])}; July 4 week {pct(L.loc['July 4', 'gross_lift'])}"),
        ("Aug", "test", "Test prices", "Fullest regular weeks",
         f"{mr.loc[8, 'capacity']:.0f}% full, price {pct(mr.loc[8, 'price'])}"),
        ("Sep", "hold", "Hold price", "Fewer shows, not emptier houses",
         f"Market {pct(mr.loc[9, 'gross'])}, but per show {pct(mr.loc[9, 'per_show'], 1)}"),
        ("Oct", "hold", "Standard", "Recovery", f"Regular weeks {pct(mr.loc[10, 'gross'])}"),
        ("Nov", "up", "Price up", "Thanksgiving week",
         f"Thanksgiving {pct(L.loc['Thanksgiving', 'gross_lift'])} vs. regular November weeks"),
        ("Dec", "up", "Price up", "The year's peak",
         f"Christmas week {pct(L.loc['Christmas', 'gross_lift'])}; prices {pct(L.loc['Christmas', 'price_lift'])}"),
    ]
    cells_html = "".join(f'<div class="m"><div class="mn">{mn}</div><div class="t">{t}</div><div class="d">{dsc}</div>'
                         f'<span class="chip {c}">{chip}</span></div>' for mn, c, chip, t, dsc in cal)
    ui.html(f'<div class="cal">{cells_html}</div>')
    ui.html('<div class="legend-row">'
            '<span><span class="chip up">Price up</span>hold back discounts</span>'
            '<span><span class="chip promo">Promote</span>discounts and marketing pay off most</span>'
            '<span><span class="chip test">Test prices</span>demand supports higher prices</span>'
            '<span><span class="chip stand">Stand out</span>more shows competing</span>'
            '<span><span class="chip hold">Standard</span>no special action</span></div>')
    ui.html('<div class="note">Percentages compare with an average week of the season; holiday weeks are compared '
            'with regular weeks of the same month. Broadway-wide averages over 34 seasons, so individual shows vary.</div>')
    with st.expander("The numbers behind each move"):
        long_wk = L.loc[["Memorial Day", "July 4", "Labor Day"]]
        ui.cards([
            {"title": "Price the holiday peaks",
             "body": f"Thanksgiving week {pct(L.loc['Thanksgiving', 'gross_lift'])} vs. regular November weeks, Christmas "
                     f"{pct(L.loc['Christmas', 'gross_lift'])} vs. regular December weeks, New Year's "
                     f"{pct(L.loc[NY, 'gross_lift'])} vs. regular January weeks; tickets already "
                     f"{L.loc[HOLIDAY_GROUPS['Holiday peaks'], 'price_lift'].min():.0f}–"
                     f"{L.loc[HOLIDAY_GROUPS['Holiday peaks'], 'price_lift'].max():.0f}% higher."},
            {"title": "Protect the school breaks",
             "body": f"Presidents' Day weekend and break {pct(L.loc[PD, 'gross_lift'])} vs. other February weeks, houses "
                     f"{L.loc[PD, 'capacity_pts']:.0f} points fuller; Easter and the week after "
                     f"{pct(L.loc['Easter & spring break', 'gross_lift'])}."},
            {"title": "Aim discounts at the real slump",
             "body": f"Regular January weeks {pct(mr.loc[1, 'gross'])} and February weeks {pct(mr.loc[2, 'gross'])} "
                     f"vs. an average week; theaters drop to about {feb['capacity'].min():.0f}% full."},
            {"title": "Promote the summer long weekends",
             "body": f"Memorial Day, July 4 and Labor Day weeks run {abs(long_wk['gross_lift'].max()):.0f}–"
                     f"{abs(long_wk['gross_lift'].min()):.0f}% below regular weeks of their month, houses "
                     f"{abs(long_wk['capacity_pts'].max()):.0f}–{abs(long_wk['capacity_pts'].min()):.0f} points emptier."},
            {"title": "Don't panic-discount in September",
             "body": f"The market is {pct(mr.loc[9, 'gross'])} because {abs(mr.loc[9, 'shows']):.0f}% fewer shows run; "
                     f"open shows draw about their usual crowd ({pct(mr.loc[9, 'per_show'], 1)} per show), partly because "
                     "weaker shows have closed."},
            {"title": "Test higher summer prices",
             "body": f"Regular July–August weeks are {summer['capacity'].min():.0f}–{summer['capacity'].max():.0f}% full "
                     f"with prices only {summer['price'].min():.0f}–{summer['price'].max():.0f}% above average."},
            {"title": "Expect a crowded spring",
             "body": f"April–May attendance {pct(spring.loc[4, 'att'])} and {pct(spring.loc[5, 'att'])}, but "
                     f"{spring['shows'].min():.0f}–{spring['shows'].max():.0f}% more shows, so each averages "
                     f"{pct(spring['per_show'].mean(), 1)} seats."},
            {"title": "Budget with two buffers",
             "body": f"Best forecast misses a regular week by about {money(bands_tbl.loc[BEST, 'mae_regular'], 1)} and a "
                     f"holiday week by {money(bands_tbl.loc[BEST, 'mae_holiday'], 1)}: plan ±{money(best_b['regular'], 1)} "
                     f"and ±{money(best_b['holiday'], 1)}."},
        ], cols="g4", style="plain")

    ui.html('<div class="section"></div>')
    ui.html(f"""
    <div class="ticket">
      <div class="main">
        <div class="kicker">BANA 212 · Data and Programming for Analytics</div>
        <h1>Broadway Box Office<br>Seasonality</h1>
        <div class="sub">Seasonal patterns and next-week revenue forecasts, 1985–2020. Data: Playbill weekly grosses
          compiled by Alex Cookson; inflation-adjusted with the US Bureau of Labor Statistics CPI.</div>
        <div class="names">Brandt Tabula · Celine Sun · Huong Le · Mikhail Orlov</div>
      </div>
      <div class="stub">
        <div class="stat"><div class="k">Team</div><div class="v">7</div></div>
        <div class="stat"><div class="k">Seasons</div><div class="v">{len(by_season)}</div></div>
        <div class="stat"><div class="k">Shows</div><div class="v">1,122</div></div>
      </div>
    </div>""")

# ==========================================================================
# 03 Descriptive analytics
# ==========================================================================
with tab_desc:
    ui.section_head("", "The Broadway year, week by week",
                    "How Broadway's year moves, and what each pattern means for pricing, marketing and budgets.",
                    first=True)
    jumps = [("trend", "Growth"), ("months", "Months"), ("weeks", "Weeks"), ("holidays", "Holidays"),
             ("drivers", "Crowds vs. prices"), ("peak", "Holiday peak"), ("seats", "Empty seats"), ("spread", "Spread")]
    ui.html('<div class="jumps">' + "".join(f'<a class="jump" href="#sec-{a}">{t}</a>' for a, t in jumps) + '</div>')
    with st.expander("How to read these charts"):
        ui.html("""<div class="caption">A Broadway season runs from the week after the Tony Awards in early June to the
          next May. To compare weeks fairly across 35 years of growth, each week is measured against the average week of
          its own season: +20% means 20% more than that season's average week. Dollar figures are adjusted for inflation
          to March 2020. The 2019–20 season is left out because COVID-19 cut it short. Holiday weeks are the eight in
          the Holidays chart; each is compared with the regular weeks of the same month and season.</div>""")
    hol_mode = st.segmented_control(
        "Holiday weeks in the monthly charts",
        ["Separate (recommended)", "Included (as in the slides)"], default="Separate (recommended)", key="hol_mode",
        help="Holiday weeks move around the calendar and are far from typical. Separating them shows what a regular "
             "week in each month looks like; including them matches the numbers in our slides.")
    separate = hol_mode != "Included (as in the slides)"
    mon = monthly_reg if separate else monthly_all
    scope_txt = "regular weeks" if separate else "all weeks, holidays included"

    # ---- Growth ----
    ui.section_head("Growth", "Weekly gross grew 4× after inflation",
                    "Average weekly gross, all shows combined, in March 2020 dollars", small=True, anchor="trend")
    first, last = by_season.iloc[0], by_season.iloc[-1]
    fig = go.Figure(go.Scatter(
        x=by_season["season_start"], y=by_season["real_gross"] / 1e6, mode="lines", fill="tozeroy",
        fillcolor=BLUSH, line=dict(color=RED, width=3.5), customdata=by_season["season"],
        hovertemplate="%{customdata} season: an average week took in $%{y:.1f}M<extra></extra>"))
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
    ui.caption(f"An average Broadway week now takes in about {last['real_gross'] / first['real_gross']:.0f}× what it did "
               f"in 1985, even after inflation (${first['real_gross'] / 1e6:.1f}M then, ${last['real_gross'] / 1e6:.1f}M "
               "in 2018–19). Because the whole market keeps growing, the charts below compare each week with its own "
               "season's average.")
    ui.producer_move("Judge a show against this season's numbers, not past seasons: a week that looks big next to the "
                     "1990s may be below average today.", tag="What to do")

    # ---- Months ----
    mg = mon["gross"]
    hi = mg.nlargest(2).index.tolist()
    lo = mg.idxmin()
    ui.section_head("Months", f"{MONTH_NAMES[hi[0] - 1]} and {MONTH_NAMES[hi[1] - 1]} lead. {MONTH_NAMES[lo - 1]} lags.",
                    f"Gross vs. an average week, by month ({scope_txt})", small=True, anchor="months")
    colors = [RED if i in hi else INK if i == lo else TAUPE for i in mg.index]
    fig = go.Figure(month_bar(
        mg.values, scope_txt.capitalize(),
        "A regular {m} week: {v:+.1f}% vs. an average week<extra></extra>" if separate else
        "{m}: {v:+.1f}% vs. an average week<extra></extra>",
        marker=dict(color=colors, cornerradius=4),
        text=[f"{v:+.1f}%" for v in mg.values], textposition="outside", cliponaxis=False, constraintext="none",
        textfont=dict(family=ui.MONO, color=[RED if i in hi else INK for i in mg.index], size=12 if IS_MOBILE else 13)))
    if separate:
        fig.add_trace(month_bar(monthly_all["gross"].values, "With holiday weeks (as in the slides)",
                                "{m} with holiday weeks: {v:+.1f}%<extra></extra>",
                                marker=dict(color=ui.PALE_FILL, line=dict(color=MUTED, width=1.2), cornerradius=4)))
        fig.update_layout(barmode="group", bargroupgap=0.06)
    finish_month_chart(fig, 380, legend=separate, value_axis=False)
    if IS_MOBILE:
        span = max(abs(mg.min()), abs(mg.max()), abs(monthly_all["gross"].min()), abs(monthly_all["gross"].max()))
        fig.update_xaxes(range=[-span * 1.45, span * 1.45])
    ui.plot(fig)
    if separate:
        ui.caption(f"In a regular week, {MONTH_NAMES[hi[0] - 1]} ({pct(mg.loc[hi[0]], 1)}) and {MONTH_NAMES[hi[1] - 1]} "
                   f"({pct(mg.loc[hi[1]], 1)}) are the strongest months and {MONTH_NAMES[lo - 1]} "
                   f"({pct(mg.loc[lo], 1)}) the weakest. The pale bars put holiday weeks back in: they make January look "
                   f"{monthly_all.loc[1, 'gross'] - mg.loc[1]:.0f} points better and December "
                   f"{monthly_all.loc[12, 'gross'] - mg.loc[12]:.0f} points better than a regular week there really is.")
        ui.producer_move(f"Plan a regular week from the solid bars and treat holidays separately. A regular January week "
                         f"is {pct(mg.loc[1])}, so budget for a slow month once New Year's is over.", tag="What to do")
    else:
        ui.caption(f"December ({mg.loc[12]:+.1f}%) and April ({mg.loc[4]:+.1f}%) are the strongest months and September "
                   f"({mg.loc[9]:+.1f}%) the weakest. These averages include holiday weeks, which is why December and "
                   "January look stronger here than a regular week there really is.")
        ui.producer_move("Switch to the separated view before budgeting: part of December's and January's strength is "
                         "just their holiday weeks.", tag="What to do")

    # ---- Weeks ----
    ui.section_head("Weeks", "Christmas to New Year's is the peak week",
                    "Gross vs. an average week, by week of the season (June to May)", small=True, anchor="weeks")
    fig = go.Figure()
    fig.add_vrect(x0=14, x1=18, fillcolor=SAND, line_width=0, layer="below")
    fig.add_vrect(x0=34, x1=37, fillcolor=SAND, line_width=0, layer="below")
    fig.add_trace(go.Scatter(x=wk.index, y=wk["gross"], mode="lines", line=dict(color=INK, width=2.6),
                             customdata=wk["date"], name="Gross vs. average",
                             hovertemplate="Week of ~%{customdata}: %{y:+.0f}% vs. an average week<extra></extra>"))
    fig.add_trace(go.Scatter(x=[31], y=[peak["gross"]], mode="markers+text", marker=dict(color=RED, size=14),
                             text=[f"  +{peak['gross']:.0f}% above average"], textposition="middle right",
                             textfont=dict(family=ui.MONO, color=RED, size=13), hoverinfo="skip"))
    fig.add_hline(y=0, line_color=INK, line_width=1.2, line_dash="dash")
    for x, t in ([(16, "Sept."), (35.5, "Post-holiday")] if IS_MOBILE else [(16, "Sept. slump"), (35.5, "Post-holiday slump")]):
        fig.add_annotation(x=x, y=wk["gross"].min() - 7, text=f"<b>{t}</b>", showarrow=False,
                           font=dict(family=ui.MONO, color=INK, size=12))
    fig.update_xaxes(tickmode="array", tickvals=[1, 14, 27, 40, 49], ticktext=["Jun", "Sep", "Dec", "Mar", "May"])
    ui.style(fig, height=380, legend=False, ypct=True)
    ui.plot(fig)
    ui.caption(f"The week between Christmas and New Year's takes in {pct(peak['gross'])} more than an average week, the "
               f"biggest week of the year. The two slow stretches are mid-September (down to "
               f"{wk.loc[14:18, 'gross'].min():.0f}%) and late January into February (down to "
               f"{wk.loc[34:37, 'gross'].min():.0f}%); the small bump inside the February slump is Presidents' Day.")
    ui.producer_move("Plan the year around one peak and two troughs. The post-holiday drop is the bigger risk because "
                     "it comes straight after the best week.", tag="What to do")

    # ---- Holidays ----
    ui.section_head("Holidays", "Each holiday, compared with its own month",
                    "Holiday week gross vs. regular weeks of the same month (hover a bar for the range across seasons)",
                    small=True, anchor="holidays")
    order = L.sort_values("gross_lift")
    fig = go.Figure(go.Bar(
        y=order.index, x=order["gross_lift"], orientation="h",
        marker=dict(color=[RED if v > 0 else INK for v in order["gross_lift"]], cornerradius=4),
        text=[f"{v:+.0f}%" for v in order["gross_lift"]], textposition="outside", cliponaxis=False,
        textfont=dict(family=ui.MONO, size=13, color=[RED if v > 0 else INK for v in order["gross_lift"]]),
        customdata=np.c_[order["price_lift"], order["capacity_pts"], order["share_above"],
                         order["gross_lift_p25"], order["gross_lift_p75"]],
        hovertemplate="%{y}: %{x:+.0f}% vs. a regular week that month<br>In most seasons: %{customdata[3]:+.0f}% to "
                      "%{customdata[4]:+.0f}%<br>Tickets %{customdata[0]:+.1f}% · houses %{customdata[1]:+.1f} points "
                      "fuller<extra></extra>"))
    fig.add_vline(x=0, line_color=INK, line_width=1.2)
    ui.style(fig, height=380, legend=False)
    fig.update_xaxes(ticksuffix="%", showgrid=True, gridcolor=RULE,
                     range=[order["gross_lift"].min() - 16, order["gross_lift"].max() + 10])
    fig.update_yaxes(showgrid=False, tickfont=dict(family=ui.SANS, size=14, color=INK))
    ui.plot(fig)
    long_wk = L.loc[["Memorial Day", "July 4", "Labor Day"]]
    ui.caption(f"New Year's week takes in {pct(L.loc[NY, 'gross_lift'])} more than a regular January week, every single "
               f"season, and Christmas and Thanksgiving each add about "
               f"{L.loc[['Christmas', 'Thanksgiving'], 'gross_lift'].mean():.0f}%. School breaks lift the slow months "
               f"(Presidents' Day {pct(L.loc[PD, 'gross_lift'])}, Easter {pct(L.loc['Easter & spring break', 'gross_lift'])}), "
               f"while the summer long weekends run {abs(long_wk['gross_lift'].max()):.0f}–"
               f"{abs(long_wk['gross_lift'].min()):.0f}% below normal as New Yorkers leave town.")
    ui.producer_move("Premium prices for the three year-end holidays, full prices for the school breaks even in slow "
                     "months, and promotions for Memorial Day, July 4 and Labor Day.", tag="What to do")
    with st.expander("Holiday table: dates, prices and how consistent each effect is"):
        rows = []
        for group, names in HOLIDAY_GROUPS.items():
            for h in names:
                rr = L.loc[h]
                rows.append([f"<b>{h}</b><br><span style='color:{MUTED};font-size:0.85rem'>{HOLIDAY_NOTES[h]}</span>",
                             group, pct(rr["gross_lift"]), pct(rr["price_lift"], 1), f"{rr['capacity_pts']:+.1f} pts",
                             f"{rr['share_above']:.0f}%"])
        ui.table(["Holiday week", "Type", "Gross vs. regular weeks", "Ticket price", "Houses full",
                  "Seasons above regular"], rows)

    # ---- Drivers ----
    ui.section_head("Crowds vs. prices", "Crowds drive the swings. Prices barely move.",
                    f"Attendance and average ticket price by month vs. the season average ({scope_txt})", small=True,
                    anchor="drivers")
    c1, c2 = st.columns([1.7, 1])
    with c1:
        fig = go.Figure()
        fig.add_trace(month_bar(mon["att"], "People", "{m}: {v:+.0f}% people vs. average<extra></extra>",
                                marker=dict(color=TAUPE, cornerradius=3)))
        fig.add_trace(month_bar(mon["price"], "Average ticket price", "{m}: tickets {v:+.1f}% vs. average<extra></extra>",
                                marker=dict(color=RED, cornerradius=3)))
        fig.update_layout(barmode="group", bargroupgap=0.1)
        finish_month_chart(fig, 380, legend=True)
        ui.plot(fig)
    with c2:
        ui.html(f"""
        <div class="card" style="margin-top:8px">
          <div class="tag">The gap</div>
          <div class="headline sm" style="color:{RED};margin:6px 0 2px 0">September</div>
          <p style="color:{INK};font-size:1.05rem">{abs(mon.loc[9, 'att']):.0f}% fewer people, same price, because
             {abs(mon.loc[9, 'shows']):.0f}% fewer shows are running.</p>
          <div style="border-top:1.6px dashed {RED};margin:14px 0"></div>
          <div class="headline sm" style="color:{RED};margin:6px 0 2px 0">Holiday weeks</div>
          <p style="color:{INK};font-size:1.05rem">Tickets cost
             {L.loc[HOLIDAY_GROUPS['Holiday peaks'], 'price_lift'].min():.0f}–{L.loc[HOLIDAY_GROUPS['Holiday peaks'], 'price_lift'].max():.0f}%
             more at Thanksgiving, Christmas and New Year's.</p>
        </div>""")
    ui.caption(f"Attendance swings from {mon['att'].min():+.0f}% to {mon['att'].max():+.0f}% across the year, while ticket "
               f"prices stay within a few percent of normal outside the holidays. September's drop is fewer shows, not "
               f"emptier theaters: each open show keeps about its usual crowd ({pct(mon.loc[9, 'per_show'], 1)}).")
    ui.producer_move("Price is the lever you control, and it barely moves outside the holidays. Full summer houses are "
                     "the place to try higher prices.", tag="What to do")

    # ---- Holiday peak ----
    ui.section_head("Holiday peak", "At year-end, price adds to the peak",
                    "Revenue and attendance, November to early March (100 = average week)", small=True, anchor="peak")
    hol = wk.loc[24:40]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hol.index, y=hol["gross"] + 100, name="Revenue", mode="lines+markers",
                             line=dict(color=RED, width=3), marker=dict(size=8), customdata=hol["date"],
                             hovertemplate="Week of ~%{customdata}: revenue %{y:.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=hol.index, y=hol["att"] + 100, name="Attendance", mode="lines+markers",
                             line=dict(color=TAUPE, width=3, dash="dash"), marker=dict(size=8, symbol="square"),
                             customdata=hol["date"],
                             hovertemplate="Week of ~%{customdata}: attendance %{y:.0f}<extra></extra>"))
    fig.add_hline(y=100, line_color=INK, line_width=1.2, line_dash="dash")
    fig.add_annotation(x=31, y=peak["gross"] + 100, text="Revenue", showarrow=False, xshift=42,
                       font=dict(family=ui.MONO, color=RED, size=12))
    fig.add_annotation(x=31, y=peak["att"] + 100, text="Attendance", showarrow=False, xshift=50,
                       font=dict(family=ui.MONO, color=TAUPE, size=12))
    tv = list(range(24, 41, 3))
    fig.update_xaxes(tickmode="array", tickvals=tv, ticktext=[hol.loc[t, "date"] for t in tv])
    ui.style(fig, height=380)
    ui.plot(fig)
    ui.caption(f"Revenue climbs much higher than attendance at year-end ({hol['gross'].max() + 100:.0f} vs. "
               f"{hol['att'].max() + 100:.0f}), so each seat sold is worth more. Higher holiday prices, not just bigger "
               "crowds, make the December peak, and both lines fall below average by mid-January.")
    ui.producer_move(f"Houses are {peak['capacity']:.0f}% full in the Christmas-to-New Year's week, so premium prices cost "
                     "few seats there. The same prices in mid-January would.", tag="What to do")

    # ---- Empty seats ----
    ui.section_head("Empty seats", "Where seats actually go unsold",
                    "Share of seats sold per show, by week of the season", small=True, anchor="seats")
    cap = wk["capacity"]
    low = cap.nsmallest(5).index
    hi_cap = cap.nlargest(5).index
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=wk.index, y=cap, mode="lines", line=dict(color=INK, width=2.4), customdata=wk["date"],
                             name="Houses full", showlegend=False,
                             hovertemplate="Week of ~%{customdata}: %{y:.0f}% of seats sold<extra></extra>"))
    fig.add_trace(go.Scatter(x=low, y=cap[low], mode="markers", name="Emptiest weeks",
                             marker=dict(color=PAPER, size=11, line=dict(color=INK, width=2.5)),
                             customdata=wk.loc[low, "date"],
                             hovertemplate="Week of ~%{customdata}: only %{y:.0f}% sold<extra></extra>"))
    fig.add_trace(go.Scatter(x=hi_cap, y=cap[hi_cap], mode="markers", marker=dict(color=RED, size=11),
                             customdata=wk.loc[hi_cap, "date"], name="Fullest weeks",
                             hovertemplate="Week of ~%{customdata}: %{y:.0f}% sold<extra></extra>"))
    fig.add_hline(y=OVERALL_CAP, line_color=MUTED, line_width=1, line_dash="dash",
                  annotation_text=f"Usual {OVERALL_CAP:.0f}%", annotation_position="top left",
                  annotation_font=dict(family=ui.MONO, color=MUTED, size=12))
    fig.update_xaxes(tickmode="array", tickvals=[1, 14, 27, 40, 49], ticktext=["Jun", "Sep", "Dec", "Mar", "May"])
    ui.style(fig, height=340)
    fig.update_yaxes(ticksuffix="%")
    ui.plot(fig)
    ui.caption(f"Theaters are emptiest in early February (as low as {cap.min():.0f}% full), mid-September and the weeks "
               f"before Thanksgiving and Christmas. They're fullest in the Christmas-to-New Year's week ({cap.max():.0f}%) "
               "and in July–August, when fewer shows share a steady summer audience.")
    ui.producer_move("Put discount codes, rush tickets and group-sales pushes in the open-circle weeks; summer and "
                     "holiday houses already sell well.", tag="What to do")

    # ---- Spread ----
    ui.section_head("Spread", "Monthly averages hide the big weeks",
                    f"Every week of every season, grouped by month (100 = average week; {scope_txt}"
                    f"{', holiday weeks as red dots' if separate else ''})", small=True, anchor="spread")
    fig = go.Figure()
    box_src = seasonal[~seasonal["is_holiday"]] if separate else seasonal
    for i, name in enumerate(MONTHS, start=1):
        hot = (i in (12, 1)) and not separate
        n_i = int((box_src["month"] == i).sum())
        fig.add_trace(go.Box(y=box_src.loc[box_src["month"] == i, "gross_idx"], x=[name] * n_i, name=name,
                             marker=dict(color=RED if hot else TAUPE, size=5, opacity=0.8),
                             line=dict(color=RED if hot else TAUPE, width=1.6),
                             fillcolor=ui.RED_FILL if hot else ui.TAUPE_FILL,
                             boxpoints="outliers", showlegend=False))
    if separate:
        hw_ = seasonal[seasonal["is_holiday"]]
        fig.add_trace(go.Scatter(
            x=[MONTHS[mm - 1] for mm in hw_["month"]], y=hw_["gross_idx"], mode="markers", name="Holiday weeks",
            marker=dict(color=RED, size=6, opacity=0.75, line=dict(color=PAPER, width=0.5)),
            customdata=np.c_[hw_["holiday"], [week_label(x) for x in hw_["week_ending"]]],
            hovertemplate="%{customdata[0]} · week of %{customdata[1]}: %{y:.0f}<extra></extra>"))
    fig.add_hline(y=100, line_color=INK, line_width=1.2, line_dash="dash")
    ui.style(fig, height=420, legend=separate)
    fig.update_xaxes(categoryorder="array", categoryarray=MONTHS)
    ui.plot(fig)
    if separate:
        ui.caption("Each box holds the middle half of regular weeks in that month; with holidays taken out they sit close "
                   "together. The red dots are holiday weeks: the highest points in December and January are Christmas "
                   "and New Year's, and the high February and April dots are Presidents' Day and Easter.")
    else:
        ui.caption("Each box holds the middle half of weeks in that month, and most sit near an average week. December and "
                   "January have far-out high points, the Christmas and New Year's weeks, so a monthly average can't "
                   "predict a single week.")
    ui.producer_move("Budget holiday weeks one by one rather than inside a monthly average: one holiday week can outsell "
                     "the rest of its month.", tag="What to do")
    ui.source()

# ==========================================================================
# 04 Model performance
# ==========================================================================
with tab_model:
    ui.section_head("", "How much to trust the forecast",
                    "Each model forecast one week at a time for four years it had never seen (April 2016 to March 2020). "
                    "Here's how close each came.", first=True)
    ui.html(f"""
    <div class="flow">
      <div class="card paper"><div class="tag">Known this week</div><ul>
        <li>Recent weekly revenue</li><li>Same week last year</li><li>Shows and seats last week</li><li>Calendar and holidays</li></ul></div>
      <div class="arrow">→</div>
      <div class="card paper"><div class="tag">Six methods</div><ul>
        <li>SARIMAX + all holidays</li><li>SARIMAX, as in the slides</li><li>Linear regression</li>
        <li>Random forest</li><li>Two simple baselines</li></ul></div>
      <div class="arrow">→</div>
      <div class="card paper"><div class="tag">Prediction</div><h4 style="margin-top:6px">Total Broadway revenue next week, in dollars</h4>
        <p>One week ahead, using only what was known before that week</p></div>
    </div>
    <div class="timeline">
      <div style="flex:28;background:{INK};color:{PAPER}">Train · 1985–2012</div>
      <div style="flex:3;background:{TAUPE};color:{ui.ON_RED if ui.IS_DARK else INK}">Validate</div>
      <div style="flex:4;background:{RED};color:{PAPER};text-align:center">Test</div>
    </div>
    <div class="caption" style="margin-top:8px">Settings were picked on 2013–15; each model was then scored once on 204
      weeks from April 2016 to March 2020.</div>""")

    ui.section_head("Results", f"Our best forecast misses a typical week by {money(m.loc[BEST, 'MAE'], 1)}",
                    "Average weekly miss on the 204 test weeks. Shorter bars are better.", small=True)
    order = metrics.sort_values("MAE", ascending=False)
    base = {"Same as last week", "Same week last year"}
    fig = go.Figure(go.Bar(
        y=[model_label(x) for x in order["model"]], x=order["MAE"] / 1e6, orientation="h",
        marker=dict(color=[RED if x == BEST else ui.SLIDE if x == SLIDE_MODEL else INK if x in base else TAUPE
                           for x in order["model"]], cornerradius=5),
        text=[money(v) for v in order["MAE"]], textposition="outside", cliponaxis=False,
        textfont=dict(family=ui.MONO, size=12 if IS_MOBILE else 14, color=[RED if x == BEST else INK for x in order["model"]]),
        hovertemplate="%{y}: off by $%{x:.2f}M a week on average<extra></extra>"))
    ui.style(fig, height=350, legend=False)
    fig.update_xaxes(showticklabels=False, showgrid=False, range=[0, order["MAE"].max() / 1e6 * (1.45 if IS_MOBILE else 1.2)])
    fig.update_yaxes(showgrid=False, tickfont=dict(family=ui.SANS, size=12 if IS_MOBILE else 14, color=INK))
    fig.update_layout(bargap=0.35)
    ui.plot(fig)
    ui.caption(f"{BEST} is off by {money(m.loc[BEST, 'MAE'], 1)} a week on average, "
               f"{m.loc[BEST, 'MAE_vs_last_week_pct']:.0f}% less than simply assuming next week matches this week. The "
               f"version in our slides, which knows only three holidays, is close behind at "
               f"{money(m.loc[SLIDE_MODEL, 'MAE'], 1)}.")
    rows, best_i = [], None
    for i, rr in enumerate(metrics.itertuples()):
        if rr.model == BEST:
            best_i = i
        rows.append([model_label(rr.model), money(rr.MAE), money(rr.RMSE), f"{rr.R2:.2f}",
                     "Reference" if rr.model == "Same as last week" else f"{rr.MAE_vs_last_week_pct:+.1f}%"])
    ui.table(["Model", "MAE", "RMSE", "R²", "Improvement vs. “same as last week”"], rows, best_row=best_i)
    with st.expander("What MAE, RMSE and R² mean"):
        ui.html(f"""<div class="caption"><b>MAE</b> (mean absolute error) is the average size of a miss in dollars.
          <b>RMSE</b> (root mean squared error) weighs big misses more heavily, so it rises when a model has a few bad
          weeks. <b>R²</b> is the share of week-to-week variation the model explains, where 1 is perfect. Adding five
          holiday flags (Presidents' Day, Easter, Memorial Day, July 4, Labor Day) raised SARIMAX's R² from
          {m.loc[SLIDE_MODEL, 'R2']:.2f} to {m.loc[HOL_MODEL, 'R2']:.2f} and also won on 2013–15 validation, so the
          gain isn't luck in the test years.</div>""")

    ui.section_head("Forecast vs. reality", "Close in typical weeks, low on holiday peaks",
                    "What Broadway took in vs. what each model forecast, test weeks", small=True)
    pick_models = st.pills("Compare models", MODEL_NAMES, default=[SLIDE_MODEL, HOL_MODEL], selection_mode="multi",
                           help="Pick one or more models to draw against the actual revenue.")
    pick_models = list(pick_models) or [BEST]
    line_style = {SLIDE_MODEL: (ui.SLIDE, "dot"), HOL_MODEL: (RED, "dash"), "Linear regression": (TAUPE, "dash"),
                  "Random forest": (TAUPE, "dot"), "Same as last week": (MUTED, "dot"),
                  "Same week last year": (MUTED, "dashdot")}
    c1, c2 = st.columns([2, 1])
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=test["week_ending"], y=test["actual"] / 1e6, name="What Broadway took in",
                                 line=dict(color=INK, width=2.2), hovertemplate="Actual $%{y:.1f}M<extra></extra>"))
        for name in pick_models:
            col, dash = line_style[name]
            fig.add_trace(go.Scatter(x=test["week_ending"], y=test[name] / 1e6, name=name,
                                     line=dict(color=col, width=2.2, dash=dash),
                                     hovertemplate=f"{name}: $%{{y:.1f}}M<extra></extra>"))
        ui.style(fig, height=380)
        fig.update_yaxes(tickprefix="$", ticksuffix="M")
        fig.update_layout(hovermode="x unified")
        ui.plot(fig)
    with c2:
        main = HOL_MODEL if HOL_MODEL in pick_models else pick_models[-1]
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
                                     hovertemplate="%{customdata[0]} · %{customdata[1]}<br>Actual $%{x:.1f}M, "
                                                   "forecast $%{y:.1f}M<extra></extra>"))
        ui.style(fig, height=380, x_title="Actual ($M)", y_title="Forecast ($M)")
        fig.update_xaxes(range=lim, showgrid=True, gridcolor=RULE)
        fig.update_yaxes(range=lim)
        ui.plot(fig)
    top = test.nlargest(4, "actual")
    ui.caption(f"The forecasts track regular weeks closely; on the right, points on the dashed line are perfect forecasts "
               f"and points below it are weeks the forecast came in low. Most of the big misses are holiday weeks "
               f"(red): in the four biggest weeks, all at year-end, {main} came in "
               f"{money((top['actual'] - top[main]).mean(), 1)} low on average.")

    ui.section_head("Holidays vs. regular weeks", "Where the forecast misses most",
                    "Average miss by type of week, test weeks", small=True)
    diag_model = st.segmented_control("Model", SARIMAX_MODELS[::-1], default=BEST, key="diag_model",
                                      help="Which SARIMAX version to break down.") or BEST
    hb = by_holiday[by_holiday["model"] == diag_model].set_index("holiday").reindex(["Regular week"] + HOLIDAYS)
    c1, c2 = st.columns([2, 1])
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Bar(x=hb.index, y=hb["mean_abs_error"] / 1e6, name="Average miss",
                             marker=dict(color=[TAUPE if i == "Regular week" else RED for i in hb.index], cornerradius=4),
                             text=[f"${v / 1e6:.1f}M" for v in hb["mean_abs_error"]], textposition="outside",
                             cliponaxis=False, textfont=dict(family=ui.MONO, size=12, color=INK),
                             customdata=hb["weeks"],
                             hovertemplate="%{x}: off by $%{y:.1f}M on average (%{customdata} weeks)<extra></extra>"))
        fig.add_trace(go.Scatter(x=hb.index, y=hb["mean_error"] / 1e6, name="Too low (+) or too high (−) on average",
                                 mode="markers", marker=dict(color=INK, size=11, symbol="diamond"),
                                 hovertemplate="%{x}: forecast too %{customdata} by $%{y:.1f}M on average<extra></extra>",
                                 customdata=["low" if v > 0 else "high" for v in hb["mean_error"]]))
        fig.add_hline(y=0, line_color=INK, line_width=1)
        ui.style(fig, height=380)
        lo_t = int(np.floor(min(0, hb["mean_error"].min() / 1e6)))
        hi_t = int(np.ceil(hb["mean_abs_error"].max() / 1e6)) + 1
        tv = list(range(lo_t, hi_t + 1, 2 if hi_t - lo_t > 6 else 1))
        fig.update_yaxes(tickvals=tv, ticktext=[f"{'−' if v < 0 else ''}${abs(v)}M" for v in tv])
        fig.update_xaxes(tickfont=dict(family=ui.SANS, size=12, color=INK))
        ui.plot(fig)
    with c2:
        bb = bands_tbl.loc[diag_model]
        ui.html(f"""
        <div class="card">
          <div class="tag">Budget buffer · {diag_model}</div>
          <div style="border-top:1.6px dashed {RED};margin:8px 0"></div>
          <h4 style="color:{RED}">Regular week: ±{money(bb['band_regular'], 1)}</h4>
          <p style="color:{INK}">held in {bb['coverage_regular']:.0f}% of regular test weeks</p>
          <div style="border-top:1.6px dashed {RED};margin:10px 0"></div>
          <h4 style="color:{RED}">Holiday week: ±{money(bb['band_holiday'], 1)}</h4>
          <p style="color:{INK}">held in {bb['coverage_holiday']:.0f}% of holiday test weeks</p>
          <div style="border-top:1.6px dashed {RED};margin:10px 0"></div>
          <h4 style="color:{INK}">One buffer for all: ±{money(bb['band_all'], 1)}</h4>
          <p style="color:{INK}">held in {bb['coverage_single_regular']:.0f}% of regular weeks but only
             {bb['coverage_single_holiday']:.0f}% of holiday weeks</p>
        </div>""")
    worst_h = hb.drop("Regular week")["mean_abs_error"].idxmax()
    ui.caption(f"A regular week is off by about {money(hb.loc['Regular week', 'mean_abs_error'], 1)}; {worst_h} week by "
               f"{money(hb.loc[worst_h, 'mean_abs_error'], 1)}. Christmas and Thanksgiving forecasts come in too low "
               f"(by {money(hb.loc['Christmas', 'mean_error'], 1)} and {money(hb.loc['Thanksgiving', 'mean_error'], 1)}), "
               "which is why the app uses a wider buffer for holiday weeks.")
    ui.producer_move(f"Budget ±{money(bb['band_regular'], 1)} on a regular week and ±{money(bb['band_holiday'], 1)} on a "
                     "holiday week, and treat Christmas and Thanksgiving forecasts as a floor, not a ceiling.",
                     tag="What to do")
    with st.expander("How the buffers are calculated"):
        ui.html("""<div class="caption">Each buffer is the 90th percentile of the model's one-week-ahead misses in the
          2013–15 validation years, measured separately for regular and holiday weeks. "Held" is the share of test weeks
          (April 2016 to March 2020) where the actual revenue landed inside forecast ± buffer.</div>""")

    ui.section_head("By month", "Regular-week accuracy by month",
                    f"{diag_model}'s average miss by month, holiday weeks set aside", small=True)
    bm = by_month_all[(by_month_all["model"] == diag_model) & (by_month_all["scope"] == "regular")].set_index("month").reindex(range(1, 13))
    bm_all = by_month_all[(by_month_all["model"] == diag_model) & (by_month_all["scope"] == "all")].set_index("month").reindex(range(1, 13))
    risky = bm["mean_abs_error"].nlargest(2).index
    fig = go.Figure()
    fig.add_trace(go.Bar(x=MONTHS, y=bm["mean_abs_error"] / 1e6, name="Regular weeks",
                         marker=dict(color=[RED if i in risky else TAUPE for i in bm.index], cornerradius=4),
                         text=[f"${v / 1e6:.1f}M" for v in bm["mean_abs_error"]], textposition="outside",
                         cliponaxis=False, textfont=dict(family=ui.MONO, size=12, color=INK),
                         hovertemplate="%{x}, regular weeks: off by $%{y:.1f}M on average<extra></extra>"))
    fig.add_trace(go.Scatter(x=MONTHS, y=bm_all["mean_abs_error"] / 1e6, mode="markers", name="With holiday weeks",
                             marker=dict(symbol="line-ew-open", size=26, color=MUTED, line=dict(width=2.5)),
                             hovertemplate="%{x}, all weeks: off by $%{y:.1f}M on average<extra></extra>"))
    ui.style(fig, height=340)
    fig.update_yaxes(tickvals=[0, 1, 2, 3, 4], ticktext=["$0", "$1M", "$2M", "$3M", "$4M"])
    ui.plot(fig)
    ui.caption(f"Once holidays are set aside, {MONTHS[risky[0] - 1]} and {MONTHS[risky[1] - 1]} are the hardest months "
               f"(about {money(bm.loc[risky[0], 'mean_abs_error'], 1)} and {money(bm.loc[risky[1], 'mean_abs_error'], 1)} "
               f"a week). January's miss drops from {money(bm_all.loc[1, 'mean_abs_error'], 1)} to "
               f"{money(bm.loc[1, 'mean_abs_error'], 1)} without New Year's week, so most of January's problem is the "
               "holiday itself.")

    ui.section_head("Technical details", "Best hyperparameters for each model", small=True)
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
    ui.source("Forecast results from our notebook (Section 3) · test weeks Apr 2016 to Mar 2020")

ui.html('<div class="footer"><span>BANA 212 · Team 7</span><span>Source: Playbill, via Alex Cookson’s Broadway '
        'grosses dataset · CPI: US Bureau of Labor Statistics</span></div>')
