"""Export the numbers used on the portfolio case study (portfolio_MO, lib/data/broadway.js).

Run from the repo root after train_and_save.py:
    python scripts/export_portfolio_data.py ../portfolio_MO/lib/data/broadway.js

Everything comes from the files in data/, computed the same way as app.py.
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
HOLIDAYS = ["Thanksgiving", "Christmas", "New Year's", "Presidents' Day", "Easter & spring break",
            "Memorial Day", "July 4", "Labor Day"]
GROUP = {"Thanksgiving": "Holiday peak", "Christmas": "Holiday peak", "New Year's": "Holiday peak",
         "Presidents' Day": "School break", "Easter & spring break": "School break",
         "Memorial Day": "Summer long weekend", "July 4": "Summer long weekend", "Labor Day": "Summer long weekend"}


def r(x, d=2):
    return None if pd.isna(x) else round(float(x), d)


weekly = pd.read_csv(DATA / "weekly_market.csv", parse_dates=["week_ending"])
s = weekly[weekly["complete"] == True].copy()  # noqa: E712
s["month"] = s["month"].astype(int)
s["week_number"] = s["week_number"].astype(int)
s["capacity"] = s["avg_capacity"] * 100
s["is_holiday"] = s["holiday"].notna()

seasons = (s.groupby(["season", "season_start"])["real_gross"].mean().reset_index()
           .sort_values("season_start"))
reg = s[~s["is_holiday"]].groupby("month").agg(gross=("gross_idx", "mean"), att=("seats_idx", "mean"),
                                                price=("price_idx", "mean"), shows=("shows_idx", "mean"),
                                                per_show=("per_show_idx", "mean"), capacity=("capacity", "mean"))
alls = s.groupby("month")["gross_idx"].mean()
wk = s[s["week_number"] <= 52].groupby("week_number").agg(
    gross=("gross_idx", "mean"), att=("seats_idx", "mean"), capacity=("capacity", "mean"),
    date=("week_ending", lambda d: d.dt.strftime("%b %-d").mode().iloc[0]))

lifts = pd.read_csv(DATA / "holiday_lifts.csv").set_index("holiday").reindex(HOLIDAYS)
metrics = pd.read_csv(DATA / "metrics.csv")
test = pd.read_csv(DATA / "test_predictions.csv", parse_dates=["week_ending"])
bands = pd.read_csv(DATA / "planning_bands.csv").set_index("model")
by_hol = pd.read_csv(DATA / "sarimax_error_by_holiday.csv")
meta = json.loads((DATA / "forecast_meta.json").read_text())
best = metrics.sort_values("MAE").iloc[0]["model"]

out = {
    "summary": {
        "reports": 47524, "shows": 1122, "seasons": int(seasons.shape[0]),
        "firstSeason": seasons.iloc[0]["season"], "lastSeason": seasons.iloc[-1]["season"],
        "testWeeks": int(len(test)), "bestModel": best,
        "demoForecast": r(meta["demo_forecasts"][best] / 1e6, 3),
        "slidesDemoForecast": r(meta["demo_forecasts"]["SARIMAX"] / 1e6, 3),
    },
    "seasons": [{"season": x.season, "start": int(x.season_start), "gross": r(x.real_gross / 1e6, 2)}
                for x in seasons.itertuples()],
    "months": [{"label": MONTHS[m - 1], "regular": r(reg.loc[m, "gross"] - 100, 2), "all": r(alls.loc[m] - 100, 2),
                "attendance": r(reg.loc[m, "att"] - 100, 2), "price": r(reg.loc[m, "price"] - 100, 2),
                "shows": r(reg.loc[m, "shows"] - 100, 2), "perShow": r(reg.loc[m, "per_show"] - 100, 2),
                "capacity": r(reg.loc[m, "capacity"], 2)} for m in range(1, 13)],
    "weeks": [{"week": int(w), "date": x.date, "gross": r(x.gross - 100, 2), "attendance": r(x.att - 100, 2),
               "capacity": r(x.capacity, 2)} for w, x in wk.iterrows()],
    "holidays": [{"label": h, "group": GROUP[h], "lift": r(lifts.loc[h, "gross_lift"], 2),
                  "price": r(lifts.loc[h, "price_lift"], 2), "capacity": r(lifts.loc[h, "capacity_pts"], 2),
                  "shareAbove": r(lifts.loc[h, "share_above"], 0)} for h in HOLIDAYS],
    "models": [{"label": x.model, "mae": r(x.MAE / 1e6, 3), "rmse": r(x.RMSE / 1e6, 3), "r2": r(x.R2, 3),
                "vsNaive": r(x.MAE_vs_last_week_pct, 1)} for x in metrics.itertuples()],
    "test": [{"week": x.week_ending.strftime("%Y-%m-%d"), "actual": r(x.actual / 1e6, 2),
              "forecast": r(test.loc[i, best] / 1e6, 2),
              "holiday": None if pd.isna(x.holiday) else x.holiday} for i, x in enumerate(test.itertuples())],
    "missByType": [{"label": row.holiday, "mae": r(row.mean_abs_error / 1e6, 2), "bias": r(row.mean_error / 1e6, 2),
                    "weeks": int(row.weeks)}
                   for row in by_hol[by_hol["model"] == best].itertuples()],
    "bands": {"regular": r(bands.loc[best, "band_regular"] / 1e6, 2), "holiday": r(bands.loc[best, "band_holiday"] / 1e6, 2),
              "single": r(bands.loc["SARIMAX", "band_all"] / 1e6, 2),
              "coverageRegular": r(bands.loc[best, "coverage_regular"], 0),
              "coverageHoliday": r(bands.loc[best, "coverage_holiday"], 0),
              "singleCoverageRegular": r(bands.loc["SARIMAX", "coverage_single_regular"], 0),
              "singleCoverageHoliday": r(bands.loc["SARIMAX", "coverage_single_holiday"], 0)},
}

js = ("// Generated by scripts/export_portfolio_data.py in the project repo\n"
      "// (github.com/Mahabala-O/broadway-box-office-forecast) from its saved outputs.\n"
      "// Grosses in $ millions; seasonal figures are % vs. an average week of the season\n"
      "// (holiday weeks excluded from the monthly 'regular' values); money in March 2020 dollars.\n\n")
for k, v in out.items():
    body = json.dumps(v, indent=2, ensure_ascii=False)
    body = re.sub(r'^(\s*)"([A-Za-z_][A-Za-z0-9_]*)":', r"\1\2:", body, flags=re.M)  # unquote keys
    js += f"export const {k} = {body}\n\n"
Path(sys.argv[1]).write_text(js)
print("wrote", sys.argv[1], "best model:", best)
