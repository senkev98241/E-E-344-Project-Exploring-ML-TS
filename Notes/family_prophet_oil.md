Oil price test for Option 3

In ee344_family_forecast.py, make these three changes.


1) In main() (don't bother mess up with main if you're using ipynb for testing), 
read date and MA7_pct_delta_dcoilwtico from oil_preprocessed.csv 
in the repo root (DATA.parent). Parse date as a
datetime and rename the oil column to oil_change. Keep the current
validation run and add a second call with oil=oil before the test forecasts.

2) In family_prophet(), add oil=None to the arguments. If oil is passed in,
left-join it by date to daily and dates before the loop. Check for missing
oil values after both joins. Keep the store shares as they are.

3) In predict_daily_sales(), if oil_change is present, call
model.add_regressor("oil_change"). Include oil_change in the columns
passed to both fit() and predict(). Keep the existing constant-sales check.

Run python ee344_family_forecast.py and compare the two Option 3 RMSLEs
for July 31 to August 15, 2017. The previous score without oil was 0.5140.
Put both scores in Section 5.

The CSV uses actual oil prices from the holdout. Say so in the report.
For a forecast made on July 31, carry the last oil_change value known
before July 31 through the 16 days and report that score separately.
