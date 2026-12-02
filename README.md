# Broadway Box Office Seasonality

Seasonal patterns and next-week revenue forecasts for the whole Broadway market, 1985–2020.
Team 7, BANA 212 (Data and Programming for Analytics): Brandt Tabula, Celine Sun, Huong Le, Mikhail Orlov.

**Live app:** https://broadway-box-office-forecast-rfdeuj6zxkws6vdrvmt3p4.streamlit.app

![Tearing off a forecast ticket in the app](assets/ticket-tear.gif)

## What's in the app

A planning tool for producers, styled after the team's slide deck. The tool comes first:

1. **Plan ahead (interactive prediction):** pick any day, or jump to a holiday (Easter, Memorial Day, July 4, Labor Day, Thanksgiving, Christmas, New Year's, Presidents' Day), to see what Broadway would likely have taken in that week in the year after March 1, 2020, and the range to budget for. The range is wider for holiday weeks and grows the further ahead you look. The result is a ticket: tear off its stub (drag or tap) to collect weeks in a shortlist with their combined revenue. An estimate for your own show uses its typical weekly gross. The what-if models (linear regression, random forest) take a date, last week's revenue and the number of shows. The season planner takes any date in any year and says what that week usually brings and what to do. The address bar always links to the current view.
2. **Executive summary:** the headline numbers, then the data, why it matters and what we found, a month-by-month action calendar, and the team credits.
3. **Descriptive analytics:** growth by season, monthly and weekly patterns (holiday weeks can be separated out), each holiday measured against its own month, attendance vs. price, the holiday peak, where seats go unsold, and week-to-week spread.
4. **Model performance:** SARIMAX (as in the slides), SARIMAX + all holidays, linear regression, random forest and two baselines on a 204-week holdout (2016-04-03 to 2020-03-01), with predicted vs. actual, accuracy on holiday vs. regular weeks, error by month and the best hyperparameters.

Headline result: SARIMAX misses an average week by about $1.9M, 32% better than assuming next week matches this week. Adding the other holiday weeks as inputs cuts that to $1.7M (38% better).

## Repo layout

```
app.py                 Streamlit app (loads saved files only, never trains)
ui.py                  Styling and HTML building blocks that match the slide deck
ticket.py              The tear-off forecast ticket (a small Streamlit custom component)
calendar_features.py   Holiday calendar and calendar features, shared by training and the app
train_and_save.py      Builds the data, validates, scores the holdout, fits and saves the models
requirements.txt       Pinned versions (the pickled models depend on them)
.streamlit/config.toml Theme
models/                sarimax.pkl, linear_regression.joblib, random_forest.joblib
data/                  Processed CSV/JSON files the app reads, plus data/raw/ (source CSVs)
Broadway_Seasonality.ipynb  Team notebook: data prep, seasonal analysis, and (Section 3) next-week revenue forecasting
.github/workflows/     keep-awake.yml: visits the live app every 6 hours so it doesn't sleep
```

## Run locally

Use Python 3.13. The models were saved with the exact versions in `requirements.txt`.

```bash
pip install -r requirements.txt
streamlit run app.py
```

To rebuild the models and data files from scratch (about 2 minutes):

```bash
python train_and_save.py
```

The script checks every number against Section 3 of the notebook and prints PASS/FAIL for each. The slides list linear regression at $2.23M from an earlier version of the analysis; the notebook and app use the rerun result, $2.32M.

## Deploy (Streamlit Community Cloud)

1. Push this repo to a public GitHub repository.
2. At share.streamlit.io choose **Create app**, pick the repo and branch, and set the main file to `app.py`.
3. Under **Advanced settings**, set Python to **3.13** to match the saved models.
4. Deploy, then open the URL in an incognito window to confirm it's public.
5. Keep it awake: Community Cloud puts apps to sleep after several hours without visitors. In the GitHub repo, go to
   **Settings → Secrets and variables → Actions → Variables** and add `STREAMLIT_APP_URL` with the app's URL.
   The `keep-awake` workflow then opens the app every 6 hours and clicks the wake-up button if it has gone to sleep.
   You can also run it by hand from the **Actions** tab.

## Method in brief

- Weekly market totals from every show's weekly gross (nominal dollars). Descriptive charts use inflation-adjusted dollars (March 2020 CPI) and a seasonal index where 100 is an average week of that season.
- Target: total Broadway revenue next week. Every forecast is one week ahead and uses only data known before that week.
- Train on data before 2013, choose settings with expanding-window validation on 2013, 2014 and 2015, then score once on the holdout.
- SARIMAX: order (1,1,1), seasonal order (1,0,0,52), log revenue, with week/month sin and cos plus Christmas, New Year's and Thanksgiving flags as exogenous inputs.
- Holidays: eight holiday weeks (Thanksgiving, Christmas, New Year's, Presidents' Day weekend and break, Easter and the week after, Memorial Day, July 4, Labor Day), tagged when the holiday falls in the Monday–Sunday reporting week. Each is compared with regular weeks of the same month in the same season. "SARIMAX + all holidays" adds the five extra holidays as inputs; it was better on both the 2013–15 validation years and the test period.
- Planning bands: the 90th percentile of one-week-ahead validation misses, measured separately for regular and holiday weeks. The slides use one band (±$3.06M) for every week, which covered 88% of regular test weeks but only 71% of holiday weeks.

## Data

Playbill weekly grosses compiled by Alex Cookson:
[grosses.csv](https://raw.githubusercontent.com/tacookson/data/master/broadway-grosses/grosses.csv) and
[cpi.csv](https://raw.githubusercontent.com/tacookson/data/master/broadway-grosses/cpi.csv).
There are 47,524 show-week rows across 1,122 shows, from June 1985 to March 1, 2020. The 2019–20 season is incomplete and left out of the seasonal averages. One week (2015-12-27) is missing from the source data.
