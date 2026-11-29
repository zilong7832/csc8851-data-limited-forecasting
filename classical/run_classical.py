"""Fit two classical model families under the Team 17 fixed-window protocol."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import statsmodels
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import least_squares
from scipy.signal import lfilter
from statsmodels.tsa.holtwinters import ExponentialSmoothing

LOOKBACK, PERIOD = 168, 24
TRAIN, VALID, TEST, END = 8640, 11520, 14400, 17280
BLOCKS = {"original": (VALID, TEST), "later": (TEST, END)}


def windows(series, start, stop, h):
    a = sliding_window_view(series[start-LOOKBACK:stop], LOOKBACK+h)
    return a[:, :LOOKBACK], a[:, LOOKBACK:]


def fit_hw(train, phi):
    level = train[:PERIOD].mean()
    model = ExponentialSmoothing(
        train[PERIOD:], trend="add", damped_trend=phi < 1, seasonal="add",
        seasonal_periods=PERIOD, initialization_method="known",
        initial_level=level, initial_trend=0.0, initial_seasonal=train[:PERIOD]-level)
    args = dict(optimized=True, use_brute=False)
    if phi < 1:
        args["damping_trend"] = phi
    for method in ["L-BFGS-B", "SLSQP"]:
        fit = model.fit(method=method, **args)
        if fit.mle_retvals.success:
            return [float(fit.params[key]) for key in
                    ("smoothing_level", "smoothing_trend", "smoothing_seasonal")] + [phi]
    raise RuntimeError("Holt-Winters fit failed: " + str(fit.mle_retvals.message))


def predict_hw(x, h, pars):
    alpha, beta, gamma, phi = pars
    level = x[:, :PERIOD].mean(axis=1)
    trend = np.zeros(len(x))
    season = x[:, :PERIOD] - level[:, None]
    for t in range(PERIOD, x.shape[1]):
        slot = t % PERIOD
        shifted = level + phi * trend
        error = x[:, t] - shifted - season[:, slot]
        new_level = shifted + alpha * error
        trend = beta * (new_level - level) + (1-beta) * phi * trend
        season[:, slot] += gamma * error
        level = new_level
    leads = np.arange(1, h+1)
    trend_factor = np.cumsum(phi ** leads)
    return level[:, None] + trend[:, None] * trend_factor + season[:, (x.shape[1]+leads-1) % PERIOD]


def polynomials(pars):
    phi, theta, seasonal_ma = pars
    ar = [1., -phi]
    seasonal = np.zeros(PERIOD+1)
    seasonal[[0, PERIOD]] = [1, seasonal_ma]
    return ar, np.convolve([1., theta], seasonal)


def fit_sarima(train, q):
    difference = train[PERIOD:] - train[:-PERIOD]
    def expand(v):
        return [v[0], v[1] if q else 0., v[-1]]
    def residual(v):
        ar, ma = polynomials(expand(v))
        return lfilter(ar, ma, difference)[PERIOD+1:]
    # Conditional sum of squares with zero presample innovations.
    start = [0.6, -0.1, -0.5] if q else [0.6, -0.5]
    fit = least_squares(residual, start, bounds=(-0.98, 0.98), max_nfev=220)
    if not fit.success:
        raise RuntimeError(f"SARIMA fit failed: {fit.message}")
    return list(map(float, expand(fit.x)))


def predict_sarima(x, h, pars):
    ar, ma = polynomials(pars)
    difference = x[:, PERIOD:] - x[:, :-PERIOD]
    errors = lfilter(ar, ma, difference, axis=1)
    # For a linear innovations model the conditional mean sets future shocks to zero.
    shocks = np.zeros((len(x), len(ma)-1+h))
    shocks[:, :len(ma)-1] = errors[:, -(len(ma)-1):]
    values = np.empty((len(x), PERIOD+h))
    values[:, :PERIOD] = x[:, -PERIOD:]
    last = difference[:, -1]
    k = len(ma)-1
    for j in range(h):
        last = pars[0]*last + ma[1]*shocks[:, k+j-1] + ma[24]*shocks[:, k+j-24] + ma[25]*shocks[:, k+j-25]
        values[:, PERIOD+j] = values[:, j] + last
    return values[:, PERIOD:]


def verify_filters():
    # Independent direct filtering check on a nonstationary level with daily recurrence.
    rng = np.random.default_rng(144)
    x = (np.sin(np.arange(168)*2*np.pi/24) + rng.normal(size=168)).reshape(1,-1)
    coeffs = [.61,-.23,-.47]
    ar, ma = polynomials(coeffs)
    d = np.diff(x[0].reshape(7,24),axis=0).ravel()
    innovations = lfilter(ar,ma,d)
    future = lfilter(ma,ar,np.r_[innovations,np.zeros(96)])[-96:]
    levels = x[0,-24:].copy()
    expected = []
    for j,v in enumerate(future):
        levels[j%24] += v
        expected.append(levels[j%24])
    np.testing.assert_allclose(predict_sarima(x,96,coeffs)[0],expected,atol=1e-10)
    # A constant level and an exact season are fixed points for both models.
    regular = np.tile(np.arange(24.)-4,7)[None,:]
    for fn,pars in [(predict_hw,[.5,.12,.2,.98]),(predict_sarima,coeffs)]:
        np.testing.assert_allclose(fn(regular,96,pars),np.tile(regular[:,:24],(1,4)),atol=1e-9)
        np.testing.assert_allclose(fn(x+6.,24,pars),fn(x,24,pars)+6.,atol=1e-9)
    lev=x[0,:24].mean()
    mod=ExponentialSmoothing(x[0,24:], trend="add",damped_trend=True,seasonal="add",seasonal_periods=24,initialization_method="known",initial_level=lev,initial_trend=0.,initial_seasonal=x[0,:24]-lev)
    fit=mod.fit(smoothing_level=.5,smoothing_trend=.12,smoothing_seasonal=.2,damping_trend=.98,optimized=False)
    # Independent statsmodels state and forecast check, reconstructing seasons by phase.
    np.testing.assert_allclose(predict_hw(x,96,[.5,.12,.2,.98])[0],fit.level[-1]+np.cumsum(.98**np.arange(1,97))*fit.trend[-1]+np.tile(fit.season[-24:],4),atol=1e-9)


def run(data, out):
    verify_filters()
    out.mkdir(parents=True,exist_ok=True)
    scores, selected, peaks, leads, curves, origins = [], [], [], [], [], []
    hashes = {}
    for site in ["ETTh1","ETTh2"]:
        path = data / (site+".csv")
        hashes[site] = hashlib.sha256(path.read_bytes()).hexdigest()
        series = pd.read_csv(path)["OT"].to_numpy(float)
        assert np.isfinite(series[:END]).all() and len(series)>=END
        for percent in [25,50,100]:
            train=series[TRAIN-TRAIN*percent//100:TRAIN]
            for model,options,fit,predict in [
                    ("holt_winters",[("damped",.98),("undamped",1.)],fit_hw,predict_hw),
                    ("sarima",[("q0",0),("q1",1)],fit_sarima,predict_sarima)]:
                candidates=[(key,fit(train,param)) for key,param in options]
                for h in [24,96]:
                    xv,yv=windows(series,TRAIN,VALID,h)
                    val=[float(np.mean((predict(xv,h,coef)-yv)**2)) for _,coef in candidates]
                    best=int(np.argmin(val))
                    meta=dict(site=site,horizon=h,percent=percent,model=model)
                    for j,(key,coef) in enumerate(candidates):
                        selected.append(dict(**meta,candidate=key,coefficients=json.dumps(coef),validation_mse=val[j],chosen=j==best))
                    for block,(start,stop) in BLOCKS.items():
                        x,y=windows(series,start,stop,h)
                        yhat=predict(x,h,candidates[best][1])
                        abs_error=np.abs(yhat-y)
                        assert np.isfinite(yhat).all() and len(y)==stop-start-h+1
                        m={**meta,"block":block}
                        scores.append(dict(**m,mae=abs_error.mean(),rmse=np.sqrt(np.mean((yhat-y)**2)),n_origins=len(x)))
                        leads.extend(dict(**m,lead=j+1,mae=v) for j,v in enumerate(abs_error.mean(axis=0)))
                        origins.append(pd.DataFrame({**m,"origin_row":np.arange(start,stop-h+1),"absolute_error":abs_error.mean(axis=1)}))
                        curves.extend(dict(**m,lead=j+1,prediction=v,observed=y[0,j]) for j,v in enumerate(yhat[0]))
                        if h==24:
                            yp,yt=yhat[::24],y[::24]
                            peaks.append(dict(**m,days=len(yt),peak_mae=np.abs(yp.max(1)-yt.max(1)).mean(),timing_mae_hours=np.abs(yp.argmax(1)-yt.argmax(1)).mean()))
                print(site,percent,model,flush=True)
    for name,rows in [('scores',scores),('selection',selected),('peak_metrics',peaks),('lead_mae',leads),('first_origin',curves)]:
        pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    pd.concat(origins,ignore_index=True).to_csv(out/'origin_errors.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    manifest=dict(data_sha256=hashes,lookback=LOOKBACK,period=PERIOD,validation_rows=[TRAIN,VALID],test_blocks=BLOCKS,
                  python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,statsmodels=statsmodels.__version__,
                  comparison='Retrospective classical extension; original and later outcomes had previously been inspected.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    run(args.data_dir,args.out)
