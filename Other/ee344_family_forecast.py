from pathlib import Path

import numpy as np
import pandas as pd


# 1. Set input paths, validation cutoff, and history window.
DATA = Path(__file__).resolve().parent / "data"
GROUP = ["store_nbr", "family"]
VALIDATION_START = pd.Timestamp("2017-07-31")
HISTORY_WEEKS = 8


# 2. Select recent history and build the weekday-median baseline.
def recent_sales(history, forecast_start):
    # Behavior: Keep sales from the eight weeks before the forecast starts.
    # Parameters: history is a sales DataFrame with a datetime date column.
    #   forecast_start is the Timestamp of the first day to forecast.
    # Return: A DataFrame with the original columns and only rows in that window.
    # Exception: KeyError if history has no date column.
    # Use only the eight weeks before the first day being predicted.
    start = forecast_start - pd.Timedelta(weeks=HISTORY_WEEKS)
    return history.loc[(history["date"] >= start) & (history["date"] < forecast_start)]


def weekday_median(recent, future):
    # Behavior: Forecast the median sales for the same store, family, and weekday.
    #   Use zero when no historical group matches a forecast row.
    # Parameters: recent contains dated store-family sales. future contains the
    #   date, store_nbr, and family for each row to forecast.
    # Return: A one-dimensional NumPy array in future row order.
    # Exception: KeyError if either table lacks a required column.
    # A store's Wednesday beverage forecast comes from its recent Wednesdays.
    recent = recent.assign(weekday=recent["date"].dt.day_of_week)
    keys = GROUP + ["weekday"]
    medians = recent.groupby(keys, as_index=False)["sales"].median()

    # Match a recent median to each forecast row. Use zero if there is no match.
    rows = future.assign(weekday=future["date"].dt.day_of_week)
    rows = rows.merge(medians, on=keys, how="left", validate="many_to_one")
    return rows["sales"].fillna(0).to_numpy()


# 3. Forecast each product family and split its total across stores.
def predict_daily_sales(sales, dates):
    # Behavior: Forecast one daily series with Prophet and weekly seasonality.
    #   If all observed sales values are identical, repeat that value.
    # Parameters: sales has date and sales columns for one family or store-family
    #   pair. dates is a DataFrame with one date row per requested forecast day.
    # Return: A DataFrame with date and yhat (predicted sales) columns.
    # Exception: ValueError if Prophet needs to fit but has too few usable
    #   training observations or receives invalid dates.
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
    # Behavior: Sum recent sales for each store-family pair in the forecast.
    #   Give pairs with no matching sales history a total of zero.
    # Parameters: recent contains store_nbr, family, and sales for historical
    #   rows. future contains store_nbr and family on each forecast row.
    # Return: A DataFrame with one store_nbr, family, and sales total per pair.
    # Exception: KeyError if either table lacks a required column.
    # Sum each store-family pair's recent sales and include every pair to forecast.
    totals = recent.groupby(GROUP, as_index=False)["sales"].sum()
    pairs = future[GROUP].drop_duplicates()
    totals = pairs.merge(totals, on=GROUP, how="left", validate="one_to_one")
    totals["sales"] = totals["sales"].fillna(0)
    return totals


def family_prophet(history, recent, future):
    # Behavior: Forecast total daily sales for each family across all stores.
    #   Allocate the total by recent store sales shares, or split it evenly
    #   when the family has zero recent sales.
    # Parameters: history holds all available dated store-family sales. recent
    #   holds the sales used for shares. future holds date, store_nbr, and family.
    # Return: A one-dimensional array of store-level forecasts in future row order.
    # Exception: ValueError if history produces no family forecasts or a daily
    #   series cannot be fitted.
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

    sales_share = shares["sales"] / family_sales

    # Split evenly if the family had zero sales in the entire recent window.
    equal_share = 1 / store_count
    shares["share"] = sales_share.where(family_sales > 0, equal_share)

    # Match each original row to its share and its family forecast, then multiply.
    rows = future.merge(
        shares[["store_nbr", "family", "share"]],
        on=["store_nbr", "family"],
        how="left",
        validate="many_to_one",
    )

    family_forecasts = pd.concat(forecasts)
    rows = rows.merge(
        family_forecasts,
        on=["date", "family"],
        how="left",
        validate="many_to_one",
    )

    nonnegative_forecast = rows["yhat"].clip(lower=0)
    store_forecast = nonnegative_forecast * rows["share"]
    return store_forecast.to_numpy()


# 4. Measure forecast error with RMSLE.
def rmsle(actual, predicted):
    # Behavior: Measure the root mean squared difference of log(1 + sales).
    # Parameters: actual and predicted contain corresponding nonnegative sales
    #   values as NumPy arrays or pandas Series with matching indexes.
    # Return: A scalar RMSLE score. Lower values mean smaller errors.
    # Measure the average squared error on the log scale, then take the square root.
    log_error = np.log1p(predicted) - np.log1p(actual)
    return np.sqrt(np.mean(log_error ** 2))


# 5. Run validation and save Kaggle predictions.
def main():
    # Behavior: Score both methods on validation sales, then forecast the test
    #   rows using all available training sales and write two Kaggle CSVs.
    # Parameters: No arguments. Reads train.csv, test.csv, and
    #   sample_submission.csv from DATA.
    # Return: None. Prints validation scores and writes the submission files.
    # Exception: FileNotFoundError if an input CSV is missing. AssertionError
    #   if the test IDs differ from the template or predictions fail the checks.
    #   OSError if a submission CSV cannot be written.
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
