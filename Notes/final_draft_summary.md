@hat could be on the report:
We prepared store metadata, holiday flags, and oil price features, and built a weekday-median baseline and a Family Prophet model using historical sales.
Kevin filled gaps in daily oil prices, calculated daily changes and seven-day averages, and tested these features in a chain-wide sales regression that scored 0.3265 RMSLE on a different validation window from the original regression.
Rudra matched national, regional, and local holidays to applicable stores and exported a store-day calendar with flags for holidays, transfers, and compensating workdays.
On July 31-August 15, 2017, Family Prophet scored 0.5140 RMSLE versus 0.5373 for the baseline, but the baseline won on the validation window starting July 16. (It's alright, as we've got something at least.)


Next, keep one row per date, store, and product family, join store metadata by store number, holidays by date and store, and oil by date, then test each feature set separately on the same validation split. (if we couldn't we couldn't, it's enough)