# Seasonal-residual forecast results

The supplementary experiment completed 48 fits and selected 36 residual-patch checkpoints on the original validation dates. Its primary comparison was fixed before evaluating 21 February through 20 June 2018. For each station and horizon, the 90-, 180- and 360-day training subsets share an endpoint. Each forecast uses the most recent 168 hourly observations.

In the later block, residual patch lowered mean MAE relative to the pooled daily reference in 12/12 settings, relative to seasonal AR in 11/12 and relative to direct patch in 5/12. Compared with direct patch, one pointwise 95% interval favors residual patch, two favor direct patch and nine include zero. The intervals resample 168-hour circular blocks of matched hourly origins with 2,000 replicates. Normalized linear achieved the lowest mean MAE and RMSE in all twelve settings among the eight methods evaluated. MLP and LSTM were evaluated only in the original benchmark.

For ETTh2 with 90 training days and a 96-hour horizon, later MAE in °C is 5.023 for the daily reference, 4.589 for residual patch, 4.709 for direct patch and 4.581 for linear. At full history and a 24-hour horizon, later ETTh2 peak MAE is 4.83°C for seasonal AR and 5.08°C for linear. Peak magnitude scores use nonoverlapping midnight origins.

| File | Contents |
| --- | --- |
| mean_scores.csv, scores_by_seed.csv | Celsius MAE and RMSE for both periods, mean and per-seed |
| paired_intervals.csv | Paired residual-patch MAE minus each reference, with percentile intervals |
| validation_search.csv, ar_validation.csv | Validation-only selection records |
| peak_metrics.csv, daily_peaks.csv.gz | Peak magnitude and timing summaries, plus the per-day records |
| lead_mae.csv.gz, first_origin_curves.csv.gz | Error by lead, and the complete first-origin forecast curves |
| manifest.json, COMPLETE.json | Server environment, counts and hashes for the uncompressed return files and selected checkpoint weights |

The data and code in the [experiment instructions](../README.md) reproduce the results. Running the server experiment regenerates the weights. The CSVs in gzip files are byte-for-byte identical to the uncompressed outputs after decompression. Independent CPU inference from the returned weights reproduced all 336 server MAE and RMSE entries within 0.00007°C and the endpoints of all 96 paired intervals within 0.00005°C.

Run `python time_series/results/plot_results.py --out figures` from the repository root to render the primary forest plot, the cross-period peak scatter and the first-day forecast overlay in PDF and PNG format.
