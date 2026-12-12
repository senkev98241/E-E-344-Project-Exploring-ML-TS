# %%
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

# %%
oil = pd.read_csv("data/oil.csv", parse_dates=["date"])

all_dates = pd.DataFrame({
    'date': pd.date_range(start='2013-01-01', end='2017-08-31', freq='D')
})

# Merge oil data onto dataframe of all dates to include weekend dates
oil = all_dates.merge(oil, on="date", how="left").sort_values("date")

# Backfill on first date
oil.loc[oil["date"] == "2013-01-01", "dcoilwtico"] = oil.loc[oil["date"] == "2013-01-02", "dcoilwtico"].iloc[0]

# Forward fill, assume oil prices remain stable over weekends
oil = oil.ffill()

# %%
oil

# %%
oil.loc[0, "delta_dcoilwtico"] = 0
oil.loc[0, "MA7_delta_dcoilwtico"] = 0
oil.loc[0, "pct_delta_dcoilwtico"] = 0
oil.loc[0, "MA7_pct_delta_dcoilwtico"] = 0

for i in range(1, len(oil)):
    prev_price = oil.loc[i-1, "dcoilwtico"]
    raw_diff = oil.loc[i, "dcoilwtico"] - prev_price

    # 1. Raw (absolute) change
    oil.loc[i, "delta_dcoilwtico"] = raw_diff

    # 2. Relative (percentage) change (multiply by 100 if you want 5.0 instead of 0.05)
    oil.loc[i, "pct_delta_dcoilwtico"] = (raw_diff / prev_price) if prev_price != 0 else 0

    # 3. 7-day moving averages for both
    if i < 6:
        oil.loc[i, "MA7_delta_dcoilwtico"] = oil["delta_dcoilwtico"].iloc[0:i+1].mean()
        oil.loc[i, "MA7_pct_delta_dcoilwtico"] = oil["pct_delta_dcoilwtico"].iloc[0:i+1].mean()
    else:
        oil.loc[i, "MA7_delta_dcoilwtico"] = oil["delta_dcoilwtico"].iloc[i-6:i+1].mean()
        oil.loc[i, "MA7_pct_delta_dcoilwtico"] = oil["pct_delta_dcoilwtico"].iloc[i-6:i+1].mean()

# %%
oil

# %%
fig, ax = plt.subplots(1, 1, figsize=(8, 5))

ax.plot(oil['date'], oil['pct_delta_dcoilwtico'], label="Percentage daily price change")
ax.plot(oil['date'], oil['MA7_pct_delta_dcoilwtico'], color="orange", label="7-day moving average of percentage daily price change")


ax.legend()
ax.grid()
ax.grid(which='minor')
ax.minorticks_on()

fig.tight_layout()

# %%
fig, ax = plt.subplots(1, 2, figsize=(8, 5), sharey=True)

ax[0].plot(oil['date'], oil['pct_delta_dcoilwtico'], label="Percentage daily price change")
ax[1].plot(oil['date'], oil['MA7_pct_delta_dcoilwtico'], color="orange", label="7-day moving average of percentage daily price change")


fig.legend()
ax[0].grid()
ax[0].grid(which='minor')
ax[0].minorticks_on()
ax[1].grid()
ax[1].grid(which='minor')
ax[1].minorticks_on()

fig.tight_layout()

# %%
# export to CSCV
oil.to_csv("oil_preprocessed.csv", index=False)

# %% [markdown]
# # End preprocessing, move to prophet

# %%
from sklearn.linear_model import LinearRegression

# Only consider sales for each date as a starting point
sales = pd.read_csv("data/train.csv", usecols=["date", "sales"], parse_dates=["date"])

# Aggregate sum of sales for each date
daily = sales.groupby("date")["sales"].sum().sort_index()

daily = pd.merge(daily, oil, on='date', how='outer').set_index('date')

print(f"{len(sales):,} rows across {len(daily):,} observed days")
daily.head()

# %% [markdown]
# ## 1. Hold out 2017 dates
# 
# Train through December 31, 2016, and validate from January 01, 2017, through August 15, 2017.

# %%
last_day = daily.index.max()
validation_dates = pd.date_range(end=last_day, periods=243, name="date")

origin = daily.index.min()

def calendar_features(dates):
    features = pd.DataFrame({"elapsed_days": (dates - origin).days}, index=dates)
    for weekday in range(0, 7):
        features[f"weekday_{weekday}"] = (dates.day_of_week == weekday).astype(int)
    return features

daily_with_dayofweek = pd.merge(daily, calendar_features(daily.index), on='date', how='left')

train = daily_with_dayofweek.loc[daily.index < validation_dates[0]]
actual = daily_with_dayofweek.reindex(validation_dates)

print(f"Training: {train.index.min():%Y-%m-%d} to {train.index.max():%Y-%m-%d}")
print(f"Validation: {actual.index.min():%Y-%m-%d} to {actual.index.max():%Y-%m-%d}")

# %%
train["sales"] = train["sales"].fillna(0)

# %% [markdown]
# ## 2. Fit the two baselines
# 
# The Mean baseline predicts the average daily sales in the training period for every validation date. Linear Regression uses elapsed days to capture a long-term trend and one-hot weekday indicators to capture weekly seasonality. Both features are known at forecast time. Fit the model on the training period and clip negative predictions to zero.

# %%
train

# %%
print(list(train.columns) + [train.index.name])

features = (list(train.columns) + [train.index.name])[1:-1]
features

# %%
train["sales"][train["sales"].isna()]

# %%
actual

# %%
actual.columns[1:]


# %%
model = LinearRegression()
model.fit(train[features], train["sales"])

comparison = actual["sales"].to_frame("Actual")

comparison["Mean"] = train["sales"].mean()
comparison["Linear Regression"] = model.predict(actual[actual.columns[1:]])#.clip(min=0)

comparison.head()

# %% [markdown]
# ## 3. Fit Prophet
# 
# Prophet fits a trend that can change slope over time and a recurring weekly pattern. This first experiment uses additive weekly seasonality and the default trend settings. Prophet expects a date column named `ds` and a target column named `y`. Fit on the training days and predict only the validation dates.

# %%
from prophet import Prophet

prophet_train = train.rename_axis("ds").reset_index().rename(columns={"index": "ds", "sales": "y"})

prophet = Prophet(weekly_seasonality=True, yearly_seasonality=True, daily_seasonality=True)
prophet.fit(prophet_train)

prophet_val_dates = pd.DataFrame({"ds": actual.index})
forecast = prophet.predict(prophet_val_dates).set_index("ds")

comparison["Prophet"] = forecast["yhat"].clip(lower=0)

comparison.head()

# %%
prophet_train

# %%
prophet_val_dates

# %% [markdown]
# ## 4. Calculate RMSLE and plot the forecasts
# 
# Apply `log(1 + x)` to the actual and predicted values, then calculate the root mean squared difference. Lower RMSLE is better. Each validation date contributes one error based on its total sales.

# %%
def rmsle(actual, predicted):
    log_error = np.log1p(predicted) - np.log1p(actual)
    return np.sqrt(np.mean(log_error ** 2))

# Generate dataframe of two rows for each model measuring RMSLE
scores = pd.Series({
    name: rmsle(comparison["Actual"], comparison[name])
    for name in ["Mean", "Linear Regression", "Prophet"]
}, name="RMSLE").rename_axis("Model").to_frame()

display(scores.round(6))
scores.to_csv("prophet_scores_with_oil.csv")
comparison.to_csv("prophet_predictions_with_oil.csv")

ax = comparison.plot(figsize=(10, 4.5), marker="o", title="Daily sales · 16-day validation", linewidth = 1.5, markersize = 0.0)

ax.set(xlabel="Date", ylabel="Total sales")

ax.figure.autofmt_xdate()
ax.figure.tight_layout()

ax.figure.savefig("prophet_predictions_with_oil.png", dpi=160)

plt.grid()
plt.grid(which="minor")
plt.show()

# %%
fig, ax = plt.subplots(2, 1, figsize=(10,6))
ax[1].plot(oil['date'], oil['MA7_pct_delta_dcoilwtico'], label="MA")
ax[1].plot(oil['date'], oil['pct_delta_dcoilwtico'], label="Delta", color="orange")
ax[1].set_xlim(pd.Timestamp("2017-01-01"),pd.Timestamp("2017-08-15"))
ax[0] = comparison.plot(figsize=(10, 4.5), ax=ax[0], marker="o", title="Daily sales · 16-day validation", linewidth = 1.5, markersize = 0.0)

ax[0].set(xlabel="Date", ylabel="Total sales")

ax[0].figure.autofmt_xdate()
ax[0].figure.tight_layout()

# ax[0].figure.savefig("prophet_predictions_with_oil.png", dpi=160)

ax[0].grid()
ax[0].grid(which="minor")
ax[1].grid()
ax[1].grid(which="minor")
plt.show()


