# Daily recurrence, error persistence and oil-temperature peaks

[Completed supplementary results and original server tables](results/README.md) include both periods, per-seed errors, paired intervals, and daily peak measurements.

## Reproduce the tables

From the project root, run the original GPU study as described in the top-level README and extract its Team17_RESULTS.zip. Use that extracted directory as the first argument below. The preparation step copies the original inputs and weights into a fresh directory and records checksums. It also supports independently reproduced original weights.

```bash
python time_series/prepare_from_repo.py --original /path/to/Team17_RESULTS --out ts_study
cd ts_study
python run_supplement.py --check
python completed_analysis.py --root . --original original --out diagnostics
```

The diagnostics command only evaluates the original test period. All completed comparisons were exploratory extensions after the primary study. For compact summaries see [reported results](reported/README.md). To train the supplementary hybrid and evaluate the later period, run `python run_supplement.py` on a CUDA-enabled Linux machine using PyTorch 2.4+ in the prepared directory. The return file is Team17_TS_RESULTS.zip. Re-running in the same environment resumes the checkpointed fits.

## Frozen comparison

The supplementary hypothesis is that a fixed recent daily profile can help a small patch model use a short record more efficiently. At each origin, split its 168 observations into seven consecutive 24-hour segments. Center each segment, average the seven shapes and restore the latest segment mean to get B. Train a two-layer patch encoder on the residual around B. Global training-set scaling and the original non-affine window normalization remain active. Parameter counts and training budgets match the original patch encoder. The residual network receives the normalized input week.

Use ETTh1 and ETTh2, horizons 24 and 96 hours, and contiguous trailing 25%, 50% and 100% histories. Two learning rates are compared on seed 0. Seeds 1 and 2 refit the winner. All 48 fits use the original validation block and all selections are fixed before scoring. Training stops at 100 epochs or after ten epochs without a validation improvement. The original 72 normalized linear and patch fits are loaded from the first experiment.

Score two chronological target blocks, [11520,14400) and [14400,17280) in zero-based row numbers. The later 120 days were reserved when designing this extension. The original test block informed the extension and its results there are exploratory. At each hourly origin, the preceding week is available. Every predicted target falls within its designated block. Forecasts are conditional on the observed past at each origin.

The primary contrast is hybrid minus original patch MAE on the **later** block in each of the 12 settings. Secondary contrasts use direct linear, pooled profile and seasonal-difference AR. MAE and RMSE are reported in Celsius. Compare errors at matched forecast origins, average over leads and seeds, and use 2,000 circular bootstrap samples of 168-hour blocks for pointwise intervals. Interpret all 12 contrasts jointly as a descriptive grid. A negative estimate favors the hybrid. The analysis also saves error by lead and evaluates peak magnitude, bias and timing at 120 nonoverlapping midnight origins per station at H=24. Ties in peak timing use the first maximum. Fixed baselines are last value, last day, last week and the pooled daily profile. The seasonal AR fits an intercept and lag coefficients by OLS on the 24-hour differences. The order (1 or 24) is selected separately by validation MSE.


For publication figures, run `python make_diagnostic_figures.py` in the prepared directory after generating the diagnostics (Matplotlib required). The server results also include first-origin forecast curves and daily peak magnitude/timing for each model on both blocks.
