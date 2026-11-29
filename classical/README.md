# Comparing patch Transformers with classical oil-temperature forecasts

This CPU extension adds additive Holt–Winters and seasonal ARIMA to the eight forecasters already evaluated on ETTh1 and ETTh2. The classical models were added after both test periods had been examined. The earlier, prespecified comparison of direct and residual patch models on later dates is documented in the repository's time_series directory.

## Reproduce the classical fits and the figure

Run these commands from the repository root with Python 3.12. The data directory contains the original hourly CSVs and OT is the only variable used. No GPU or neural checkpoints are needed to refit the classical models or to draw the published comparison.

    python -m pip install -r classical/requirements.txt
    python classical/run_classical.py --data-dir data --out classical/results
    python classical/plot_comparison.py --scores classical/results/ten_method_scores.csv --out classical/figures

The published ten-method file includes the eight existing methods. To rebuild this file and the paired comparisons from neural checkpoints, install the root project's PyTorch dependencies and use the original and seasonal return archives described in the repository. From the repository root, prepare the original checkpoints once, extract the seasonal return archive, and run the comparison on CPU.

    python time_series/prepare_from_repo.py --original /path/to/Team17_RESULTS --out ts_study
    python classical/compare.py --framework ts_study --supplement /path/to/Team17_TS_RESULTS --out classical/results

The supplemental directory must contain mean_scores.csv, validation_search.csv and checkpoints. Inference uses each selected seed separately. The runner verifies that recomputed neural MAEs match the returned scores within 0.0002 °C before calculating paired intervals.

## Forecast design

Each origin uses exactly the most recent 168 temperatures. Each of two stations has a 24-hour and a 96-hour horizon and a trailing training history of 90, 180 or 360 days. Zero-based row boundaries are 8,640 for the end of training, 11,520 for the end of validation, 14,400 for the end of the original test and 17,280 for the end of the later test. Every target lies inside its own period. The forecast origins match across methods, giving 2,857 origins at 24 hours and 2,785 at 96 hours in each 120-day block.

Holt–Winters updates a local level, trend and additive 24-hour seasonal profile. The two candidates use an undamped trend or damping fixed at 0.98. Seasonal ARIMA fits (1,0,q) × (0,1,1) with period 24 and q in {0,1}. It models daily differences and forecast errors using conditional least squares. At each station and history length, two candidates per family are fit to the training data. This gives 24 fits. Each horizon separately chooses the lower validation MSE. At each test origin the selected coefficients remain fixed, and the states are reconstructed from the most recent 168 observations.

## Results and interpretation

The ten common methods comprise four fixed rules (last value, repeat day, repeat week, pooled daily profile), three fitted classical models (seasonal autoregression, Holt–Winters and SARIMA), normalized direct linear forecasting and the direct and residual patch Transformers. MLP and LSTM were evaluated in the original benchmark only.

Normalized linear attains the lowest hourly MAE in nine of twelve original settings and all twelve later settings. Seasonal autoregression wins the other three original settings. Both patch models beat Holt–Winters in all twelve later settings. Direct patch beats SARIMA in nine and residual patch in eight. Five of the direct-versus-SARIMA intervals and four of the residual-versus-SARIMA intervals lie wholly below zero. All 24 later patch-versus-Holt–Winters intervals lie below zero. These are pointwise 95% intervals from 2,000 circular bootstrap resamples of 168 consecutive origins. Lower MAE in one setting is distinct from an interval excluding zero.

## Files

- results/ten_method_scores.csv contains per-setting MAE and RMSE for 240 method-setting-period combinations. The overview figure weights the twelve settings equally within each period.
- results/scores.csv, selection.csv and manifest.json give classical scores, selected and unselected candidates, fitted coefficients, data hashes, versions and split boundaries.
- results/peak_metrics.csv gives daily peak magnitude and timing errors at 120 midnight origins per site and block for the 24-hour horizon.
- results/paired_patch_classical.csv gives 96 matched patch-minus-classical MAE contrasts, interval endpoints and origin counts.
- Running the classical fits also generates lead_mae.csv, first_origin.csv and origin_errors.csv.gz for lead-specific accuracy, the first forecast and paired inference. All three files accompany the complete project materials.

The additive smoothing and seasonal ARIMA methods follow the terminology of Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*, third edition, chapters 8 and 9 (https://otexts.com/fpp3/).
