"""Classical comparators for hourly univariate forecasts. No future input enters a forecast."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

L = 168
TRAIN, VALID, TEST, CONFIRM = 8640, 11520, 14400, 17280


def split_windows(series, start, stop, horizon):
    a = sliding_window_view(np.asarray(series[start-L:stop], dtype=np.float64), L+horizon)
    return a[:, :L], a[:, L:]


def profile(x, horizon):
    days = x.reshape(-1, 7, 24)
    shape = (days - days.mean(axis=2, keepdims=True)).mean(axis=1)
    return days[:, -1, :].mean(axis=1, keepdims=True) + shape[:, np.arange(horizon) % 24]


def baselines(x, h):
    return {"last_value": np.repeat(x[:, -1:], h, axis=1),
            "last_day": x[:, -24:][:, np.arange(h) % 24],
            "last_week": x[:, :h],
            "daily_profile": profile(x, h)}


def fit_sar(train, p):
    # Conditional OLS, including intercept, on the seasonal difference.
    diff = train[24:] - train[:-24]
    a = sliding_window_view(diff, p+1)
    design = np.column_stack([np.ones(len(a)), a[:, :p][:, ::-1]])
    beta, *_ = np.linalg.lstsq(design, a[:, -1], rcond=None)
    return beta


def forecast_sar(x, h, beta):
    p = len(beta)-1
    # At each step restore from the available value one day earlier.
    levels = np.empty((len(x), 24+h)); levels[:, :24] = x[:, -24:]
    diffs = np.empty((len(x), p+h)); diffs[:, :p] = (x[:, 24:]-x[:, :-24])[:, -p:]
    for j in range(h):
        diffs[:, p+j] = beta[0] + diffs[:, j:j+p] @ beta[:0:-1]
        levels[:, 24+j] = levels[:, j] + diffs[:, p+j]
    return levels[:, 24:]


def select_sar(series, horizon, percent):
    train = series[TRAIN-TRAIN*percent//100:TRAIN]
    xv, yv = split_windows(series, TRAIN, VALID, horizon)
    candidates = []
    for p in (1,24):
        beta = fit_sar(train, p)
        mse = np.mean((forecast_sar(xv, horizon, beta)-yv)**2)
        candidates.append((float(mse), p, beta))
    winner = min(candidates, key=lambda item:item[:2])
    return winner[2], [{"order":p,"val_mse":mse,"chosen":p==winner[1]} for mse,p,_ in candidates]


def acf(a, max_lag):
    x = np.asarray(a, dtype=float) - np.mean(a)
    return np.array([np.dot(x[:len(x)-k], x[k:])/np.dot(x,x) for k in range(max_lag+1)])


def score(yhat, y):
    e = yhat-y
    return dict(mae=float(np.abs(e).mean()),rmse=float(np.sqrt(np.square(e).mean())))
