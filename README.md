# E-E-344-Project-Exploring-ML-TS

We forecast daily sales for each store and product family in the Kaggle [Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) dataset. We score forecasts using root mean squared logarithmic error (RMSLE).

## Where to start

1. **Original comparison.** Open [ee344_forecast_validation.ipynb](ee344_forecast_validation.ipynb) for the weekday median (Baseline) and Family Prophet results. Both methods are implemented in [ee344_family_forecast.py](ee344_family_forecast.py).
2. **Prophet tuning.** Open [ee344_prophet_tuning.ipynb](ee344_prophet_tuning.ipynb) for the two 16-day holdout results. The experiment changes one trend or seasonality setting at a time. Each alternative trailed the default on at least one window. The code is in [ee344_prophet_tuning.py](ee344_prophet_tuning.py).
3. **Integrated forecasting.** Open [EE344_Integrated_Forecasting.ipynb](EE344_Integrated_Forecasting.ipynb) for feature preparation, the direct XGBoost and Prophet + XGBoost comparisons, and the results from removing feature groups. The saved validation runs use observed oil prices from the forecast windows.
4. **Chain-wide baselines.** [ee344_baselines.ipynb](ee344_baselines.ipynb) compares a historical-mean baseline with calendar-based linear regression for total daily sales across all stores. [ee344_prophet.ipynb](ee344_prophet.ipynb) adds Prophet to that comparison.

For the earlier preprocessing experiments, see [preprocess_stores.ipynb](preprocess_stores.ipynb), [preprocess_oil.ipynb](preprocess_oil.ipynb), and [data/holidays_preprocessing.ipynb](data/holidays_preprocessing.ipynb).

## Run locally

Run `python -m pip install -r requirements.txt` from the repository root. Open the notebooks from the root and select the same Python environment as the kernel. The integrated notebook installs XGBoost if it is missing.

- `python ee344_family_forecast.py` runs the original comparison and writes the two submission files.
- `python ee344_prophet_tuning.py` prints the two-window tuning results.
