from pathlib import Path

import numpy as np
import pandas as pd


DATA = Path(__file__).resolve().parent / "data"
GROUP = ["store_nbr", "family"]
VALIDATION_START = pd.Timestamp("2017-07-31")
HISTORY_WEEKS = 8


def recent_sales(history, forecast_start):
    # Use only the eight weeks before the first day being predicted.
    start = forecast_start - pd.Timedelta(weeks=HISTORY_WEEKS)
    return history.loc[(history["date"] >= start) & (history["date"] < forecast_start)]


def weekday_median(recent, future):
    # A store's Wednesday beverage forecast comes from its recent Wednesdays.
    recent = recent.assign(weekday=recent["date"].dt.day_of_week)
    keys = GROUP + ["weekday"]
    medians = recent.groupby(keys, as_index=False)["sales"].median()

    # Match a recent median to each forecast row. Use zero if there is no match.
    rows = future.assign(weekday=future["date"].dt.day_of_week)
    rows = rows.merge(medians, on=keys, how="left", validate="many_to_one")
    return rows["sales"].fillna(0).to_numpy()


def predict_daily_sales(sales, dates):
    from prophet import Prophet

    # Prophet calls the date ds, the training target y, and the prediction yhat.
    model_input = sales.rename(columns={"date": "ds", "sales": "y"})
    if model_input["y"].nunique() == 1:
        return dates.assign(yhat=model_input["y"].iloc[0])

    model = Prophet(weekly_seasonality=True, yearly_seasonality=False, daily_seasonality=False)
    model.fit(model_input[["ds", "y"]])
    forecast = model.predict(dates.rename(columns={"date": "ds"}))
    return forecast[["ds", "yhat"]].rename(columns={"ds": "date"})


def recent_store_family_totals(recent, future):
    # Sum each store-family pair's recent sales and include every pair to forecast.
    totals = recent.groupby(GROUP, as_index=False)["sales"].sum()
    pairs = future[GROUP].drop_duplicates()
    totals = pairs.merge(totals, on=GROUP, how="left", validate="one_to_one")
    totals["sales"] = totals["sales"].fillna(0)
    return totals


def family_prophet(history, recent, future):
    # Add sales across stores. Each family gets one daily series and one model.
    daily = history.groupby(["family", "date"], as_index=False)["sales"].sum()
    dates = future[["date"]].drop_duplicates()
    forecasts = []
    for family, sales in daily.groupby("family"):
        forecast = predict_daily_sales(sales, dates)
        forecast["family"] = family
        forecasts.append(forecast)

    # Share = this store's recent sales for the family / all stores' recent sales for that family.
    shares = recent_store_family_totals(recent, future)
    family_sales = shares.groupby("family")["sales"].transform("sum")
    store_count = shares.groupby("family")["store_nbr"].transform("size")
    # Split evenly if the family had zero sales in the entire recent window.
    shares["share"] = shares["sales"].div(family_sales).where(family_sales > 0, 1 / store_count)

    # Match each original row to its share and its family forecast, then multiply.
    rows = future.merge(shares[GROUP + ["share"]], on=GROUP, how="left", validate="many_to_one")
    rows = rows.merge(pd.concat(forecasts), on=["date", "family"], how="left", validate="many_to_one")
    return (rows["yhat"].clip(lower=0) * rows["share"]).to_numpy()


def rmsle(actual, predicted):
    # Measure the average squared error on the log scale, then take the square root.
    log_error = np.log1p(predicted) - np.log1p(actual)
    return np.sqrt(np.mean(log_error ** 2))


def main():
    inputs = ["id", "date", "store_nbr", "family"]
    train = pd.read_csv(DATA / "train.csv", usecols=inputs + ["sales"], parse_dates=["date"])
    test = pd.read_csv(DATA / "test.csv", usecols=inputs, parse_dates=["date"])
    template = pd.read_csv(DATA / "sample_submission.csv", usecols=["id"])
    assert template["id"].equals(test["id"])

    # Compare both methods on the same 16 days with known sales.
    history = train.loc[train["date"] < VALIDATION_START]
    validation = train.loc[train["date"] >= VALIDATION_START]
    recent = recent_sales(history, VALIDATION_START)
    print(f"Validation: {validation['date'].min():%Y-%m-%d} to {validation['date'].max():%Y-%m-%d}")
    baseline = weekday_median(recent, validation[inputs])
    option3 = family_prophet(history, recent, validation[inputs])
    for name, prediction in [("Weekday median", baseline), ("Family Prophet", option3)]:
        assert len(prediction) == len(validation) and np.isfinite(prediction).all()
        print(f"{name}: RMSLE = {rmsle(validation['sales'].to_numpy(), prediction):.6f}")

    # Refit using all known sales, then fill the two-column Kaggle template.
    recent = recent_sales(train, test["date"].min())
    baseline = weekday_median(recent, test)
    option3 = family_prophet(train, recent, test)
    for name, prediction in [("weekday_median", baseline), ("family_prophet", option3)]:
        assert len(prediction) == len(template)
        assert np.isfinite(prediction).all() and (prediction >= 0).all()
        output = Path(f"submission_{name}.csv")
        template.assign(sales=prediction).to_csv(output, index=False)
        print(f"Saved {len(prediction):,} predictions to {output}")


if __name__ == "__main__":
    main()
