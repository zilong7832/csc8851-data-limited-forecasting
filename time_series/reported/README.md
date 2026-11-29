# Results for the original period

Each test score uses the same hourly origins as the primary study. The classical extensions and diagnostic choices were made after reviewing the main benchmark. The chronological later 120-day block and hybrid are awaiting evaluation.

* `scores.csv` gives MAE and RMSE for each station, horizon, history and forecaster. Learned rows are individual seeds. Seasonal AR uses validation-selected order 24 in every setting.
* `paired.csv` reports each listed comparator minus normalized linear MAE and a pointwise 95% interval using 2,000 circular block replicates of length 168 hours. Linear errors are averaged across three seeds.
* `training_acf.csv` and `training_profile.csv` quantify training-season recurrence. `residual_acf.csv` gives error autocorrelations for full-history day-ahead models at lead 1 and lead 24.
* `daily_peak_metrics.csv` summarizes peak magnitude and timing across 120 nonoverlapping original test days with full history at H=24. Learned metrics are averaged across days and seeds. `forecast_case.csv` contains the first forecast day.
* `ar_selection.csv` records both candidate orders' validation MSE in squared degrees Celsius.

ETTh2 at H=96 and 25% history has seasonal AR MAE 3.297°C, linear 3.418°C and patch 3.654°C. The paired AR-minus-linear interval is [−0.334, +0.074]°C. All six ETTh2 AR-minus-linear intervals include zero. These test-period comparisons guided the prospective extension. The standalone diagnostics script regenerates the full-resolution data.
