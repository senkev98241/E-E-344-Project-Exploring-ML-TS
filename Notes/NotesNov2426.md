# General Note
Test data goes from August 16 to august 31, make sure to account for this during data preprocessing.

For validation, July 01 2017 to August 15 2027

# holiday_events
* Filter out transfered = True because holidays was not officially observed on these days
* Consider the holidays of Bridge, Additional, Transfered as separate from holidays
* Work Day effectively converts weekend day to week/work day due to Bridge, but we cannot compare it to any other weekends or weekday

* Specific items have higher sales during certain seasons/holidays

Rudra plans to preprocess for holidays

## Future plans for Holidays:
* Consider all holidays as equal, then separately consider the holidays types separately
* Also find which holiday types has no significant effects
* Holidays and transfered holidays are most likely to be significant
  *    Evevnts probably too because they are of significant but not a public holiday



# Oil
* Can join along any dataset among the dat column
  * 43 dates have no price; use forward fill to fill in missing prices
  * Create intermediate dataset to also include all weekend dates not originally listed in `oil.csv`, then forward fill on oil price.
    * Alternatively, use linear interpolation for missing prices.
* Add rolling average (7-day?), change in daily price

# Stores
Store number
All unique data, no missing data values

* First implementation, onehot encode store numbers
  * We believe the clusters have little effect
* City/State provides informaiton about locations and holidays observed
* Type and cluster are completely different codes

# Transactions
* Use dataset as given, it appears .dropna() was done as given.
* If a store number doesn't have a transaction count for a particular date, ignore is.
* Transaction count for each store for each date as a measure of "retail sail activity"
* Keep disaggregated on store number, but could also aggregate on date.

# TODO:

Work on preprocesing of data and joining on the train data

Join on Date and Store Number if applicable

* Holiday_events: Rudra
  * 
* Oil: Kevin
* Sotres: Leonard
  * Evaluate effects of clusters if 
  * Evaluate locality of holidays, regiona/state/city (after holiday_events)
Transactions: No preprocessing needed, all should use


# When checking preprocessing
Sum of sales on date AND store numbers

`sales.groupby(['date', 'store_nbr'])['sales'].sum()`

Handle family and onpromotion in the future


