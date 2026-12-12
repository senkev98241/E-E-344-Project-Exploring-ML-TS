"""Compare Family Prophet settings on the two 16-day report holdouts."""

import pandas as pd

from Other.ee344_family_forecast import (
    DATA,
    GROUP,
    recent_sales,
    recent_store_family_totals,
    rmsle,
    weekday_median,
)


CONFIGURATIONS = {
    "Current settings": {},
    "Changepoint prior = 0.01": {"changepoint_prior_scale": 0.01},
    "Changepoint prior = 0.20": {"changepoint_prior_scale": 0.20},
    "Yearly seasonality on": {"yearly_seasonality": True},
    "Multiplicative seasonality": {"seasonality_mode": "multiplicative"},
}
FORECAST_STARTS = ("2017-07-16", "2017-07-31")


def store_shares(recent, future):
    shares = recent_store_family_totals(recent, future)
    groups = shares.groupby("family")["sales"]
    family_sales = groups.transform("sum")
    # Split evenly for a family with no sales in the recent window.
    shares["share"] = (shares["sales"] / family_sales).where(
        family_sales > 0, 1 / groups.transform("size")
    )
    return shares[GROUP + ["share"]]


def forecast_family_totals(daily, dates, options):
    from prophet import Prophet

    settings = {
        "weekly_seasonality": True,
        "yearly_seasonality": False,
        "daily_seasonality": False,
    }
    settings.update(options)
    forecasts = []
    for family, sales in daily.groupby("family"):
        if sales["y"].nunique() == 1:
            forecast = dates.assign(yhat=sales["y"].iloc[0])
        else:
            model = Prophet(**settings)
            model.fit(sales[["ds", "y"]])
            forecast = model.predict(dates)[["ds", "yhat"]]
        forecasts.append(forecast.assign(family=family))
    return pd.concat(forecasts).rename(columns={"ds": "date"})


def compare_prophet_settings(configurations):
    keys = ["date", *GROUP]
    train = pd.read_csv(DATA / "train.csv", usecols=keys + ["sales"], parse_dates=["date"])
    scores = {}
    for start in pd.to_datetime(list(FORECAST_STARTS)):
        end = start + pd.Timedelta(days=15)
        window = f"{start:%b %d} to {end:%b %d}"
        history = train.loc[train["date"] < start]
        recent = recent_sales(history, start)
        holdout = train.loc[train["date"].between(start, end)]
        future = holdout[keys]
        actual = holdout["sales"].to_numpy()

        daily = history.groupby(["family", "date"], as_index=False)["sales"].sum()
        daily = daily.rename(columns={"date": "ds", "sales": "y"})
        dates = future[["date"]].drop_duplicates().rename(columns={"date": "ds"})
        allocation = future.merge(store_shares(recent, future), on=GROUP, how="left",
                                  validate="many_to_one")
        window_scores = {"Weekday median": rmsle(actual, weekday_median(recent, future))}
        for name, options in configurations.items():
            totals = forecast_family_totals(daily, dates, options)
            rows = allocation.merge(totals, on=["date", "family"], how="left",
                                    validate="many_to_one")
            predictions = (rows["yhat"].clip(lower=0) * rows["share"]).to_numpy()
            window_scores[name] = rmsle(actual, predictions)
            print(f"{window} | {name}: {window_scores[name]:.6f}", flush=True)
        scores[window] = window_scores
    return pd.DataFrame(scores).rename_axis(index="Configuration", columns="Window")


if __name__ == "__main__":
    print(compare_prophet_settings(CONFIGURATIONS).round(6).to_string())
