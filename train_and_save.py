"""Train the forecasting models once and save everything the Streamlit app reads.

Run from the repo root:
    python train_and_save.py

This script is the only place models are fitted. `app.py` only loads the files
written here (models/ and data/).

The logic follows Section 3 of Team 7's notebook (Broadway_Seasonality.ipynb):
- weekly market totals on a regular 7-day grid (the one missing week,
  2015-12-27, stays missing, so rows whose lags touch it drop out)
- one-week-ahead features that only use information known before the week
- train before 2013, expanding-window validation on 2013/2014/2015,
  one final score on the holdout 2016-04-03 to 2020-03-01 (204 weeks)
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

from calendar_features import (BASE_HOLIDAY_FLAGS, CALENDAR_EXOG, EXTRA_HOLIDAY_FLAGS, WEEKS_PER_YEAR,
                               calendar_features, holiday_labels, sarimax_exog)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
DATA = ROOT / "data"

GROSSES_URL = "https://raw.githubusercontent.com/tacookson/data/master/broadway-grosses/grosses.csv"
CPI_URL = "https://raw.githubusercontent.com/tacookson/data/master/broadway-grosses/cpi.csv"

TRAIN_END = "2013-01-01"          # training data is everything before this
VALIDATION_YEARS = [2013, 2014, 2015]
HOLDOUT_START = "2016-04-03"
HOLDOUT_END = "2020-03-01"

FEATURES = [
    "gross_lag_1", "gross_lag_2", "gross_lag_4", "gross_lag_52",
    "gross_mean_4", "gross_mean_13", "gross_change_1",
    "shows_lag_1", "performances_lag_1", "seats_sold_lag_1",
    "week_sin", "week_cos", "month_sin", "month_cos", "time_years",
]
SARIMAX_EXOG = CALENDAR_EXOG + BASE_HOLIDAY_FLAGS          # as in the notebook and slides
# Same model with every holiday week from calendar_features.HOLIDAYS as an input
SARIMAX_VARIANTS = {
    "SARIMAX": SARIMAX_EXOG,
    "SARIMAX + all holidays": SARIMAX_EXOG + list(EXTRA_HOLIDAY_FLAGS),
}
SARIMAX_FILES = {"SARIMAX": "sarimax.pkl", "SARIMAX + all holidays": "sarimax_holidays.pkl"}
SARIMAX_ORDER = (1, 1, 1)
SARIMAX_SEASONAL = (1, 0, 0, 52)
RF_GRID = [(6, 5), (12, 2), (None, 2)]   # (max_depth, min_samples_leaf)
RF_BASE = dict(n_estimators=200, random_state=42, n_jobs=-1)

# Test-period results from Section 3 of the notebook (MAE/RMSE in $M). They match the
# slides except linear regression, which the slides list as $2.23M / $2.93M / 0.76
# from an earlier version of the analysis.
EXPECTED = {
    "SARIMAX": (1.88, 2.64, 0.81),
    "Linear regression": (2.32, 3.02, 0.75),
    "Same as last week": (2.78, 4.48, 0.44),
    "Random forest": (3.05, 4.11, 0.53),
    "Same week last year": (3.42, 4.15, 0.52),
}
EXPECTED_VS_LAST_WEEK = {"SARIMAX": 32.2, "Linear regression": 16.3,
                         "Random forest": -10.0, "Same week last year": -23.2}
EXPECTED_DEMO = 28.94
EXPECTED_BAND = 3.06
EXPECTED_COVERAGE = 84.8


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the local copy in data/raw/ if present, otherwise download it."""
    def read(name, url, date_col):
        local = DATA / "raw" / name
        return pd.read_csv(local if local.exists() else url, parse_dates=[date_col])
    return (read("grosses.csv", GROSSES_URL, "week_ending"),
            read("cpi.csv", CPI_URL, "year_month"))


def seasonal_market(grosses: pd.DataFrame, cpi: pd.DataFrame) -> pd.DataFrame:
    """Weekly market table for the descriptive charts (inflation-adjusted,
    seasonal indexes where 100 = the average week of that season)."""
    g = grosses.copy()
    g["year"] = g["week_ending"].dt.year
    g["month"] = g["week_ending"].dt.month
    g["total_perfs"] = g["performances"] + g["previews"]
    g = g[g["total_perfs"] != 0]

    c = cpi.copy()
    c["year"] = c["year_month"].dt.year
    c["month"] = c["year_month"].dt.month
    g = g.merge(c[["year", "month", "cpi"]], on=["year", "month"], how="left")
    base_cpi = c["cpi"].iloc[-1]                     # March 2020
    g["real_gross"] = g["weekly_gross"] * base_cpi / g["cpi"]

    m = (g.groupby("week_ending", as_index=False)
          .agg(week_number=("week_number", "first"),
               year=("year", "first"),
               month=("month", "first"),
               gross=("weekly_gross", "sum"),
               real_gross=("real_gross", "sum"),
               seats_sold=("seats_sold", "sum"),
               performances=("total_perfs", "sum"),
               shows=("show", "nunique"),
               avg_capacity=("pct_capacity", "mean"))
          .sort_values("week_ending"))
    m["real_price"] = m["real_gross"] / m["seats_sold"]
    m["gross_per_perf"] = m["real_gross"] / m["performances"]
    m["seats_per_show"] = m["seats_sold"] / m["shows"]

    m["season_id"] = (m["week_number"] == 1).cumsum()
    m["season_start"] = m.groupby("season_id")["year"].transform("min")
    m["season"] = (m["season_start"].astype(str) + "-"
                   + (m["season_start"] + 1).astype(str).str[-2:])
    weeks = m.groupby("season")["week_ending"].size()
    m["complete"] = m["season"].isin(weeks[weeks >= 51].index)

    for col, name in [("real_gross", "gross_idx"), ("seats_sold", "seats_idx"),
                      ("gross_per_perf", "perf_idx"), ("real_price", "price_idx"),
                      ("shows", "shows_idx"), ("seats_per_show", "per_show_idx")]:
        m[name] = m[col] / m.groupby("season")[col].transform("mean") * 100
    return m.drop(columns="season_id").reset_index(drop=True)


def forecast_market(grosses: pd.DataFrame) -> pd.DataFrame:
    """Nominal weekly totals on a regular weekly grid (missing week = NaN)."""
    g = grosses.copy()
    g["total_perfs"] = g["performances"] + g["previews"]
    return (g.groupby("week_ending")
             .agg(gross=("weekly_gross", "sum"),
                  shows=("show", "nunique"),
                  performances=("total_perfs", "sum"),
                  seats_sold=("seats_sold", "sum"))
             .asfreq("7D"))


# --------------------------------------------------------------------------
# Features (calendar and holiday helpers live in calendar_features.py)
# --------------------------------------------------------------------------
def holiday_lifts(full: pd.DataFrame) -> pd.DataFrame:
    """Each holiday week compared with the regular (non-holiday) weeks of the
    same month in the same season, averaged over all complete seasons."""
    f = full.copy()
    f["capacity"] = f["avg_capacity"] * 100
    regular = (f[f["holiday"].isna()].groupby(["season", "month"])
                .agg(r_gross=("real_gross", "mean"), r_price=("real_price", "mean"),
                     r_seats=("seats_sold", "mean"), r_per_show=("seats_per_show", "mean"),
                     r_capacity=("capacity", "mean")))
    h = f[f["holiday"].notna()].join(regular, on=["season", "month"])
    h["gross_lift"] = (h["real_gross"] / h["r_gross"] - 1) * 100
    h["price_lift"] = (h["real_price"] / h["r_price"] - 1) * 100
    h["attendance_lift"] = (h["seats_sold"] / h["r_seats"] - 1) * 100
    h["per_show_lift"] = (h["seats_per_show"] / h["r_per_show"] - 1) * 100
    h["capacity_pts"] = h["capacity"] - h["r_capacity"]
    return (h.groupby("holiday")
             .agg(weeks=("gross_lift", "size"), gross_lift=("gross_lift", "mean"),
                  gross_lift_p25=("gross_lift", lambda x: x.quantile(0.25)),
                  gross_lift_p75=("gross_lift", lambda x: x.quantile(0.75)),
                  share_above=("gross_lift", lambda x: (x > 0).mean() * 100),
                  attendance_lift=("attendance_lift", "mean"), price_lift=("price_lift", "mean"),
                  per_show_lift=("per_show_lift", "mean"), capacity_pts=("capacity_pts", "mean"),
                  capacity=("capacity", "mean"), gross_idx=("gross_idx", "mean"))
             .reset_index())


def make_forecast_features(m: pd.DataFrame) -> pd.DataFrame:
    """Features for week t use only weeks up to t-1. Target = gross in week t."""
    y = m["gross"]
    f = pd.DataFrame(index=m.index)
    for lag in (1, 2, 4, 52):
        f[f"gross_lag_{lag}"] = y.shift(lag)
    f["gross_mean_4"] = y.shift(1).rolling(4).mean()
    f["gross_mean_13"] = y.shift(1).rolling(13).mean()
    f["gross_change_1"] = y.shift(1) - y.shift(2)
    for col in ("shows", "performances", "seats_sold"):
        f[f"{col}_lag_1"] = m[col].shift(1)
    f = f.join(calendar_features(m.index, m.index[0]))
    f["target"] = y
    return f.dropna()[FEATURES + ["target"]]


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def linear_model():
    return make_pipeline(StandardScaler(), LinearRegression())


def forest_model(depth, leaf):
    return RandomForestRegressor(max_depth=depth, min_samples_leaf=leaf, **RF_BASE)


def fit_sarimax(log_y: pd.Series, exog: pd.DataFrame):
    return SARIMAX(log_y, exog=exog, order=SARIMAX_ORDER, seasonal_order=SARIMAX_SEASONAL,
                   enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)


def sarimax_one_step(res, log_y: pd.Series, exog: pd.DataFrame) -> pd.Series:
    """One-week-ahead predictions over the whole series using fitted params
    (no refitting): each week's prediction only uses earlier weeks."""
    return np.exp(res.apply(log_y, exog=exog).get_prediction().predicted_mean)


def horizon_multipliers(log_y: pd.Series, exog: pd.DataFrame, cols: list[str], horizon: int = 52) -> list[float]:
    """How much wider the planning range should be h weeks ahead than one week ahead.

    Parameters are estimated on data before 2013. From 25 starting points four weeks apart
    (end of 2012 to end of 2014) we forecast up to `horizon` weeks ahead (a dynamic prediction:
    after the starting week the model only uses its own forecasts) and take the 90th percentile
    of the absolute percentage miss at each horizon. The result is smoothed, forced to never
    shrink, and divided by the one-week-ahead value.
    """
    gross = np.exp(log_y)
    res = fit_sarimax(log_y[log_y.index < TRAIN_END], exog.loc[exog.index < TRAIN_END, cols])
    full = SARIMAX(log_y, exog=exog[cols], order=SARIMAX_ORDER, seasonal_order=SARIMAX_SEASONAL,
                   enforce_stationarity=False, enforce_invertibility=False).filter(res.params)
    origins = pd.date_range("2012-12-30", "2014-12-28", freq="28D")
    errs = np.full((len(origins), horizon), np.nan)
    for k, o in enumerate(origins):
        fut = log_y.index[log_y.index > o][:horizon]
        fc = np.exp(full.get_prediction(start=fut[0], end=fut[-1], dynamic=fut[0]).predicted_mean.to_numpy())
        errs[k, :len(fut)] = np.abs(gross[fut].to_numpy() / fc - 1)
    p90 = np.nanquantile(errs, 0.9, axis=0)
    smooth = pd.Series(p90).rolling(5, center=True, min_periods=1).median().to_numpy()
    mult = np.maximum.accumulate(smooth / smooth[0])
    mult[0] = 1.0
    return [round(float(x), 4) for x in mult]


def metrics(actual, pred) -> dict:
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    err = actual - pred
    return {"MAE": np.abs(err).mean(),
            "RMSE": np.sqrt((err ** 2).mean()),
            "R2": 1 - (err ** 2).sum() / ((actual - actual.mean()) ** 2).sum()}


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(allow_mismatch: bool) -> int:
    MODELS.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    failures: list[str] = []

    def check(label, got, expected, decimals=2):
        ok = round(got, decimals) == round(expected, decimals)
        print(f"  {'PASS' if ok else 'FAIL'}  {label:<38} got {got:.{decimals + 2}f}  expected {expected}")
        if not ok:
            failures.append(label)

    print("Loading data ...")
    grosses, cpi = load_raw()
    print(f"  {len(grosses):,} show-week rows, {grosses['show'].nunique():,} shows, "
          f"{grosses['week_ending'].min():%Y-%m-%d} to {grosses['week_ending'].max():%Y-%m-%d}")
    assert len(grosses) == 47_524 and grosses["show"].nunique() == 1_122

    # ---- descriptive table ----
    seasonal = seasonal_market(grosses, cpi)
    seasonal["holiday"] = holiday_labels(pd.DatetimeIndex(seasonal["week_ending"])).to_numpy()
    full = seasonal[seasonal["complete"]]
    by_season = full.groupby("season")["real_gross"].mean() / 1e6
    monthly = full.groupby("month")[["gross_idx", "seats_idx", "price_idx", "shows_idx",
                                     "per_show_idx"]].mean() - 100
    weekly_idx = full[full["week_number"] <= 52].groupby("week_number")["gross_idx"].mean() - 100
    cap = full.groupby("month")["avg_capacity"].mean() * 100
    print("Descriptive checks:")
    check("Avg weekly real gross 1985-86 ($M)", by_season.iloc[0], 8.7, 1)
    check("Avg weekly real gross 2018-19 ($M)", by_season.iloc[-1], 36.1, 1)
    check("December vs average week (%)", monthly.loc[12, "gross_idx"], 15.5, 1)
    check("April vs average week (%)", monthly.loc[4, "gross_idx"], 15.2, 1)
    check("September vs average week (%)", monthly.loc[9, "gross_idx"], -19.9, 1)
    check("Week 31 vs average week (%)", weekly_idx.loc[31], 43, 0)
    print(f"  info  Dec price {monthly.loc[12, 'price_idx']:+.1f}%, Sep attendance "
          f"{monthly.loc[9, 'seats_idx']:+.1f}%, Sep shows {monthly.loc[9, 'shows_idx']:+.1f}%, "
          f"Sep per show {monthly.loc[9, 'per_show_idx']:+.1f}%, Sep capacity {cap.loc[9]:.1f}% "
          f"vs {full['avg_capacity'].mean() * 100:.1f}% overall")

    lifts = holiday_lifts(full)
    regular_monthly = full[full["holiday"].isna()].groupby("month")["gross_idx"].mean() - 100
    print("Holiday weeks vs regular weeks of the same month and season:")
    print(lifts[["holiday", "weeks", "gross_lift", "price_lift", "capacity_pts"]].round(1).to_string(index=False))
    print("  info  regular-week months: " + ", ".join(f"{m}: {v:+.1f}%" for m, v in regular_monthly.round(1).items()))

    # ---- forecasting table ----
    fm = forecast_market(grosses)
    feats = make_forecast_features(fm)
    X, y = feats[FEATURES], feats["target"]
    origin = fm.index[0]
    is_train = feats.index < TRAIN_END
    is_hold = (feats.index >= HOLDOUT_START) & (feats.index <= HOLDOUT_END)
    hold_idx = feats.index[is_hold]
    pre_hold = feats.index < HOLDOUT_START
    print(f"Feature rows: {len(feats):,}  train {is_train.sum():,}  holdout {is_hold.sum()}")
    assert is_hold.sum() == 204

    log_y = np.log(fm["gross"])
    grid_holiday = holiday_labels(fm.index)
    exogs = {name: sarimax_exog(fm.index, origin, cols) for name, cols in SARIMAX_VARIANTS.items()}

    # ---- expanding-window validation: 2013, 2014, 2015 ----
    print("Validation (expanding window) ...")
    val_rows, val_err_rows = [], []
    for year in VALIDATION_YEARS:
        cut = f"{year}-01-01"
        tr = feats.index < cut
        vi = feats.index[feats.index.year == year]
        preds = {"Linear regression": linear_model().fit(X[tr], y[tr]).predict(X.loc[vi]),
                 "Same as last week": X.loc[vi, "gross_lag_1"],
                 "Same week last year": X.loc[vi, "gross_lag_52"]}
        for depth, leaf in RF_GRID:
            preds[f"Random forest (max_depth={depth}, min_samples_leaf={leaf})"] = (
                forest_model(depth, leaf).fit(X[tr], y[tr]).predict(X.loc[vi]))
        s_tr = fm.index < cut
        through = fm.index < f"{year + 1}-01-01"
        s_weeks = fm.index[(fm.index.year == year) & fm["gross"].notna().to_numpy()]
        for name, ex in exogs.items():
            s_res = fit_sarimax(log_y[s_tr], ex[s_tr])
            s_pred = sarimax_one_step(s_res, log_y[through], ex[through])
            err = fm.loc[s_weeks, "gross"] - s_pred[s_weeks]
            val_err_rows.append(pd.DataFrame({"week_ending": s_weeks, "model": name, "error": err.to_numpy(),
                                              "holiday": grid_holiday[s_weeks].to_numpy()}))
            preds[name] = s_pred[vi]
        for name, p in preds.items():
            val_rows.append({"year": year, "model": name, **metrics(y[vi], p)})
    val = pd.DataFrame(val_rows)
    val_errors = pd.concat(val_err_rows, ignore_index=True)
    val_summary = val.groupby("model")[["MAE", "RMSE", "R2"]].mean().sort_values("MAE")
    print((val_summary[["MAE", "RMSE"]] / 1e6).round(3).to_string())
    rf_val = val_summary[val_summary.index.str.startswith("Random forest")]
    print(f"  RF picked by validation MAE: {rf_val['MAE'].idxmin()}  |  by RMSE: {rf_val['RMSE'].idxmin()}")

    # Planning bands = 90th percentile of absolute one-week-ahead validation errors:
    # one band for all weeks (as on the slides), plus separate regular / holiday bands.
    def band_of(e: pd.Series) -> float:
        return float(np.quantile(e.abs(), 0.90))
    bands = {}
    for name in SARIMAX_VARIANTS:
        ve = val_errors[val_errors["model"] == name]
        is_h = ve["holiday"].notna()
        bands[name] = {"all": band_of(ve["error"]), "regular": band_of(ve.loc[~is_h, "error"]),
                       "holiday": band_of(ve.loc[is_h, "error"])}
    band = bands["SARIMAX"]["all"]

    # ---- final holdout ----
    print("Holdout ...")
    lr = linear_model().fit(X[pre_hold], y[pre_hold])
    rf = forest_model(12, 2).fit(X[pre_hold], y[pre_hold])
    s_tr = fm.index < HOLDOUT_START
    s_fits, s_preds = {}, {}
    for name, ex in exogs.items():
        s_fits[name] = fit_sarimax(log_y[s_tr], ex[s_tr])
        s_preds[name] = sarimax_one_step(s_fits[name], log_y, ex)

    test = pd.DataFrame({
        "week_ending": hold_idx,
        "actual": y[hold_idx].to_numpy(),
        "SARIMAX": s_preds["SARIMAX"][hold_idx].to_numpy(),
        "SARIMAX + all holidays": s_preds["SARIMAX + all holidays"][hold_idx].to_numpy(),
        "Linear regression": lr.predict(X.loc[hold_idx]),
        "Random forest": rf.predict(X.loc[hold_idx]),
        "Same as last week": X.loc[hold_idx, "gross_lag_1"].to_numpy(),
        "Same week last year": X.loc[hold_idx, "gross_lag_52"].to_numpy(),
        "holiday": grid_holiday[hold_idx].to_numpy(),
    })
    model_cols = list(EXPECTED) + ["SARIMAX + all holidays"]
    rows = []
    for name in model_cols:
        mm = metrics(test["actual"], test[name])
        rows.append({"model": name, "MAE": mm["MAE"], "RMSE": mm["RMSE"], "R2": mm["R2"]})
    met = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    ref = met.loc[met["model"] == "Same as last week", "MAE"].item()
    met["MAE_vs_last_week_pct"] = (ref - met["MAE"]) / ref * 100
    print("Holdout checks:")
    for _, r in met.iterrows():
        if r["model"] not in EXPECTED:
            print(f"  new   {r['model']}: MAE ${r['MAE'] / 1e6:.2f}M, RMSE ${r['RMSE'] / 1e6:.2f}M, "
                  f"R2 {r['R2']:.2f}, {r['MAE_vs_last_week_pct']:+.1f}% vs last week")
            continue
        e_mae, e_rmse, e_r2 = EXPECTED[r["model"]]
        check(f"{r['model']} MAE ($M)", r["MAE"] / 1e6, e_mae)
        check(f"{r['model']} RMSE ($M)", r["RMSE"] / 1e6, e_rmse)
        check(f"{r['model']} R2", r["R2"], e_r2)
    for name, pct in EXPECTED_VS_LAST_WEEK.items():
        got = met.loc[met["model"] == name, "MAE_vs_last_week_pct"].item()
        check(f"{name} MAE vs last week (%)", got, pct, 1)

    is_h = test["holiday"].notna()
    coverage = float((np.abs(test["actual"] - test["SARIMAX"]) <= band).mean() * 100)
    check("Planning band half-width ($M)", band / 1e6, EXPECTED_BAND)
    check("Band coverage on holdout (%)", coverage, EXPECTED_COVERAGE, 1)
    band_rows = []
    for name in SARIMAX_VARIANTS:
        abs_err = np.abs(test["actual"] - test[name])
        b = bands[name]
        band_rows.append({
            "model": name,
            "band_all": b["all"], "band_regular": b["regular"], "band_holiday": b["holiday"],
            "coverage_single_regular": float((abs_err[~is_h] <= b["all"]).mean() * 100),
            "coverage_single_holiday": float((abs_err[is_h] <= b["all"]).mean() * 100),
            "coverage_regular": float((abs_err[~is_h] <= b["regular"]).mean() * 100),
            "coverage_holiday": float((abs_err[is_h] <= b["holiday"]).mean() * 100),
            "mae_regular": float(abs_err[~is_h].mean()), "mae_holiday": float(abs_err[is_h].mean()),
        })
    band_table = pd.DataFrame(band_rows)
    print("Planning bands by week type ($M; coverage on the 204 test weeks):")
    print(band_table.assign(**{c: band_table[c] / 1e6 for c in band_table if c.startswith(("band", "mae"))})
          .round(2).to_string(index=False))

    test["month"] = test["week_ending"].dt.month
    month_rows, hol_rows = [], []
    for name in SARIMAX_VARIANTS:
        err = test["actual"] - test[name]
        for scope, mask in [("all", pd.Series(True, index=test.index)), ("regular", ~is_h)]:
            g = err[mask].groupby(test.loc[mask, "month"])
            for month, e in g:
                month_rows.append({"model": name, "scope": scope, "month": month, "weeks": len(e),
                                   "mean_abs_error": e.abs().mean(), "mean_error": e.mean()})
        for hol, e in err.groupby(test["holiday"].fillna("Regular week")):
            hol_rows.append({"model": name, "holiday": hol, "weeks": len(e),
                             "mean_abs_error": e.abs().mean(), "mean_error": e.mean()})
    by_month = pd.DataFrame(month_rows)
    by_holiday = pd.DataFrame(hol_rows)
    bm = by_month[(by_month["model"] == "SARIMAX") & (by_month["scope"] == "all")].set_index("month")
    print(f"  info  SARIMAX worst month by MAE: {bm['mean_abs_error'].idxmax()} "
          f"(${bm['mean_abs_error'].max() / 1e6:.2f}M); December mean error "
          f"${bm.loc[12, 'mean_error'] / 1e6:+.2f}M (positive = underpredicted)")

    # ---- final models on all data through 2020-03-01 ----
    print("Fitting final models on all data through 2020-03-01 ...")
    lr_final = linear_model().fit(X, y)
    rf_final = forest_model(12, 2).fit(X, y)
    # SARIMAX: keep the parameters estimated before the holdout and run the
    # Kalman filter through every week up to 2020-03-01, so the saved model's
    # state reflects all known history. low_memory keeps the file small
    # (~3 MB instead of ~300 MB) and still supports forecasting.
    future_idx = pd.date_range(pd.Timestamp(HOLDOUT_END) + pd.Timedelta(days=7), periods=12, freq="7D")
    s_finals, demos = {}, {}
    for name, cols in SARIMAX_VARIANTS.items():
        s_finals[name] = SARIMAX(log_y, exog=exogs[name], order=SARIMAX_ORDER, seasonal_order=SARIMAX_SEASONAL,
                                 enforce_stationarity=False, enforce_invertibility=False
                                 ).filter(s_fits[name].params, low_memory=True)
        demos[name] = float(np.exp(s_finals[name].forecast(
            1, exog=sarimax_exog(future_idx[:1], origin, cols)).iloc[0]))
    demo = demos["SARIMAX"]
    print("Planning-range growth by horizon (multi-step validation) ...")
    horizon_mult = {name: horizon_multipliers(log_y, exogs[name], cols) for name, cols in SARIMAX_VARIANTS.items()}
    for name, mult in horizon_mult.items():
        print(f"  info  {name}: x{mult[3]:.2f} at 4 weeks, x{mult[12]:.2f} at 13, x{mult[25]:.2f} at 26, x{mult[51]:.2f} at 52")
    check("SARIMAX forecast for 2020-03-08 ($M)", demo / 1e6, EXPECTED_DEMO)
    print(f"  new   SARIMAX + all holidays forecast for 2020-03-08: ${demos['SARIMAX + all holidays'] / 1e6:.2f}M")

    # ---- save ----
    joblib.dump(lr_final, MODELS / "linear_regression.joblib", compress=3)
    joblib.dump(rf_final, MODELS / "random_forest.joblib", compress=3)
    for name, res in s_finals.items():
        res.save(MODELS / SARIMAX_FILES[name])

    weekly = seasonal.merge(
        fm.reset_index().rename(columns={"gross": "gross_grid", "shows": "shows_all",
                                         "performances": "performances_all",
                                         "seats_sold": "seats_sold_all"}),
        on="week_ending", how="right")
    weekly["holiday"] = holiday_labels(pd.DatetimeIndex(weekly["week_ending"])).to_numpy()
    weekly.to_csv(DATA / "weekly_market.csv", index=False)
    test.drop(columns="month").to_csv(DATA / "test_predictions.csv", index=False)
    met.to_csv(DATA / "metrics.csv", index=False)
    val.to_csv(DATA / "validation_metrics.csv", index=False)
    val_errors.to_csv(DATA / "sarimax_validation_errors.csv", index=False)
    by_month.to_csv(DATA / "sarimax_error_by_month.csv", index=False)
    by_holiday.to_csv(DATA / "sarimax_error_by_holiday.csv", index=False)
    band_table.to_csv(DATA / "planning_bands.csv", index=False)
    lifts.to_csv(DATA / "holiday_lifts.csv", index=False)

    hyper = {
        "SARIMAX (selected)": {
            "order": list(SARIMAX_ORDER), "seasonal_order": list(SARIMAX_SEASONAL),
            "target": "log weekly gross", "exog": SARIMAX_EXOG,
            "enforce_stationarity": False, "enforce_invertibility": False,
            "fit": "parameters estimated on data before 2016-04-03; state updated through 2020-03-01",
        },
        "SARIMAX + all holidays": {
            "order": list(SARIMAX_ORDER), "seasonal_order": list(SARIMAX_SEASONAL),
            "target": "log weekly gross", "exog": SARIMAX_VARIANTS["SARIMAX + all holidays"],
            "enforce_stationarity": False, "enforce_invertibility": False,
            "fit": "same as SARIMAX, with five more holiday-week flags",
        },
        "Linear regression": {"pipeline": "StandardScaler + ordinary least squares", "tuning": "none"},
        "Random forest": {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 2,
                          "random_state": 42,
                          "selection": "lowest validation RMSE (MAE essentially tied with max_depth=None)",
                          "searched": [{"max_depth": d, "min_samples_leaf": l} for d, l in RF_GRID]},
        "Same as last week": {"rule": "next week = this week", "tuning": "none"},
        "Same week last year": {"rule": "next week = same week 52 weeks earlier", "tuning": "none"},
    }
    (DATA / "hyperparameters.json").write_text(json.dumps(hyper, indent=2))
    (DATA / "feature_means.json").write_text(json.dumps(
        {k: float(v) for k, v in X.loc[hold_idx].mean().items()}, indent=2))
    (DATA / "forecast_meta.json").write_text(json.dumps({
        "data_end": HOLDOUT_END,
        "time_origin": f"{origin:%Y-%m-%d}",
        "weeks_per_year": WEEKS_PER_YEAR,
        "band_halfwidth": band,
        "band_coverage_pct": coverage,
        "band_rule": "90th percentile of absolute SARIMAX errors, validation years 2013-2015",
        "bands": bands,
        "horizon_multipliers": horizon_mult,
        "demo_forecast_2020_03_08": demo,
        "demo_forecasts": demos,
        "features": FEATURES,
        "sarimax_exog": SARIMAX_EXOG,
        "sarimax_variants": SARIMAX_VARIANTS,
        "sarimax_files": SARIMAX_FILES,
    }, indent=2))

    for p in sorted(MODELS.iterdir()) + sorted(DATA.iterdir()):
        print(f"  saved {p.relative_to(ROOT)}  ({p.stat().st_size / 1e6:.2f} MB)")

    if failures:
        print(f"\n{len(failures)} check(s) did not match the notebook: {failures}")
        if not allow_mismatch:
            return 1
        print("Continuing because --allow-mismatch was given.")
    else:
        print("\nAll checks match the notebook.")
    return 0

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-mismatch", action="store_true",
                    help="save outputs even if some numbers differ from the notebook")
    sys.exit(main(ap.parse_args().allow_mismatch))
