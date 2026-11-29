"""Recreate post-hoc diagnostics on the ORIGINAL test set. The later period is not read."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from ts_methods import L, TRAIN, VALID, TEST, split_windows, baselines, select_sar, forecast_sar, score, acf
from final.protocol import Setting
from final.engine import load_model,predict
from final.summarize import circular_interval


def run(root, original, out):
    out.mkdir(parents=True,exist_ok=True)
    weights=pd.read_csv(original/'test_by_seed.csv')
    scores=[]; correlations=[]; cases=[]; peaks=[]; residual=[]; gaps=[]; choices=[]; daymeans=[]; profiles=[]
    for site in ('ETTh1','ETTh2'):
        raw=pd.read_csv(root/'data'/f'{site}.csv',nrows=TEST)
        ts=raw.OT.to_numpy()
        days=ts[:TRAIN].reshape(-1,24); centered=(days-days.mean(1,keepdims=True)).ravel()
        for label,a in [('raw',ts[:TRAIN]),('day_centered',centered)]:
            correlations += [dict(site=site,series=label,lag=i,r=v) for i,v in enumerate(acf(a,168))]
        for d,v in enumerate(ts.reshape(-1,24).mean(1)): daymeans.append(dict(site=site,day=d,temperature=v))
        for j in range(24):
            vals=centered.reshape(-1,24)[:,j]
            profiles.append(dict(site=site,hour=j,mean=vals.mean(),p10=np.quantile(vals,.1),p90=np.quantile(vals,.9)))
        for h in (24,96):
            x,y=split_windows(ts,VALID,TEST,h)
            fixed=baselines(x,h)
            for pc in (25,50,100):
                b,records=select_sar(ts,h,pc)
                meta=dict(site=site,horizon=h,percent=pc)
                choices.extend([{**meta,**v} for v in records])
                forecasts={**fixed,'seasonal_AR':forecast_sar(x,h,b)}
                original_mae={}
                for m in ('linear','transformer'):
                    tr=ts[TRAIN-TRAIN*pc//100:TRAIN].astype('float32')
                    mu,sd=tr.mean(),tr.std()
                    xx=torch.tensor((x-mu)/sd,dtype=torch.float32)
                    per_seed=[]
                    for seed in (0,1,2):
                        rr=weights[(weights.dataset==site)&(weights.horizon==h)&(weights.percent==pc)&
                                   (weights.model==m)&(weights.variant=='main')&(weights.seed==seed)].iloc[0]
                        model,_=load_model(original,Setting(site,h,pc,m),rr.lr,seed,torch.device('cpu'))
                        yh=predict(model,xx,h).numpy()*sd+mu
                        assert abs(score(yh,y)['mae']-rr.mae)<.0005
                        forecasts[f'{m}_s{seed}']=yh
                        per_seed.append(np.abs(yh-y).mean(1))
                    original_mae[m]=np.mean(per_seed,axis=0)
                for m,yh in forecasts.items():
                    scores.append({**meta,'model':m,**score(yh,y)})
                    if h==24 and pc==100:
                        daypred=yh[::24]; truth=y[::24]; assert len(truth)==120
                        for day,(yp,yt) in enumerate(zip(daypred,truth)):
                            dh=int(yp.argmax())-int(yt.argmax())
                            peaks.append(dict(site=site,model=m,day=day,true_peak=yt.max(),pred_peak=yp.max(),
                                peak_bias=yp.max()-yt.max(),peak_abs=abs(yp.max()-yt.max()),peak_timing_abs=abs(dh)))
                        for lead in (1,24):
                            rr=y[:,lead-1]-yh[:,lead-1]
                            residual.extend(dict(site=site,model=m,lead=lead,lag=k,r=v)
                                        for k,v in enumerate(acf(rr,48)))
                        for j in range(24): cases.append(dict(site=site,model=m,lead=j+1,truth=y[0,j],prediction=yh[0,j]))
                for m in ('seasonal_AR','daily_profile','last_day','last_week'):
                    delta=np.abs(forecasts[m]-y).mean(1)-original_mae['linear']
                    lo,hi=circular_interval(delta,168,np.random.default_rng(17027))
                    gaps.append({**meta,'model':m,'delta_mae_vs_linear':delta.mean(),'low95':lo,'high95':hi})
    for name,rows in [('scores',scores),('training_acf',correlations),('training_profile',profiles),('daily_means',daymeans),
                    ('forecast_case',cases),('daily_peaks',peaks),('residual_acf',residual),('paired',gaps),('ar_selection',choices)]:
        pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    ap.add_argument('--original',type=Path,default=Path('original'));ap.add_argument('--out',type=Path,default=Path('diagnostics'))
    args=ap.parse_args();torch.set_num_threads(2);run(args.root,args.original,args.out)
