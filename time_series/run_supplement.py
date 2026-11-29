"""Matched seasonal residual experiment and out-of-period comparison for Team 17."""
import argparse
import fcntl
import json
import os
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from torch import nn
from models import InstanceNorm, PatchTransformer, n_params
from final.protocol import RATES, SEEDS, Setting, sha, save_json
from final.engine import fit, load_model, predict, checkpoint_path
from final.summarize import circular_interval
from ts_methods import L, TRAIN, VALID, TEST, CONFIRM, split_windows, select_sar, forecast_sar, baselines, profile, score

ROOT = Path(__file__).resolve().parent
CELLS = [(s,h,p) for s in ('ETTh1','ETTh2') for h in (24,96) for p in (25,50,100)]


class SeasonalResidual(nn.Module):
    def __init__(self, horizon):
        super().__init__()
        self.horizon = horizon
        self.patch = PatchTransformer(L, horizon)

    def forward(self, x):
        days = x.reshape(-1,7,24)
        shape = (days - days.mean(2,keepdim=True)).mean(1)
        level = days[:,-1].mean(1,keepdim=True)
        reference = level + shape.repeat(1,self.horizon//24)
        return reference + self.patch(x)


class HybridSetting(Setting):
    def network(self):
        return InstanceNorm(SeasonalResidual(self.horizon))


def check():
    inputs = json.loads((ROOT/'inputs_sha256.json').read_text())
    for name, digest in inputs.items():
        if sha(ROOT/name) != digest:
            raise ValueError(f'Input or source changed: {name}')
    rows = pd.read_csv(ROOT/'original/test_by_seed.csv')
    for site in ('ETTh1','ETTh2'):
        dates = pd.to_datetime(pd.read_csv(ROOT/'data'/f'{site}.csv',usecols=['date']).date)
        assert len(dates)>=CONFIRM and dates.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all()
    # Pure inference/synthetic fixtures. No model fitting or future scores.
    x = torch.arange(2*L,dtype=torch.float32).reshape(2,L)/20
    for h in (24,96):
        hy = HybridSetting('ETTh1',h,100,'hybrid').network().eval()
        assert n_params(hy) == n_params(Setting('ETTh1',h,100,'transformer').network())
        with torch.no_grad():
            for par in hy.model.patch.parameters(): par.zero_()
            actual=hy(x).numpy()
        np.testing.assert_allclose(actual,profile(x.numpy(),h),atol=4e-5)
        np.testing.assert_allclose(forecast_sar(x.numpy(),h,np.zeros(25)),baselines(x.numpy(),h)['last_day'])
    for site,h,pct in CELLS:
        for name in ('linear','transformer'):
            subset = rows[(rows.dataset==site)&(rows.horizon==h)&(rows.percent==pct)&(rows.model==name)&(rows.variant=='main')]
            assert set(subset.seed)==set(SEEDS) and len(subset)==3
            for row in subset.itertuples():
                path=checkpoint_path(ROOT/'original',Setting(site,h,pct,name),row.lr,row.seed)
                assert str(path.relative_to(ROOT)) in inputs
                model,_=load_model(ROOT/'original',Setting(site,h,pct,name),row.lr,row.seed,torch.device('cpu'))
                with torch.no_grad(): assert model(x[:1]).shape==(1,h)
    print(f'Checked {len(inputs)} input/source hashes, 72 original checkpoints, both horizons and the seasonal identity.',flush=True)
    return rows


def csv(out, name, rows):
    frame=pd.DataFrame(rows)
    if frame.empty or frame.isna().any().any(): raise ValueError('Incomplete '+name)
    frame.to_csv(out/(name+'.csv'),index=False)
    return frame


def train_grid(out, device):
    choices={}; trials=[]
    for site,h,p in CELLS:
        setting=HybridSetting(site,h,p,'hybrid')
        fits=[fit(out,setting,lr,0,device) for lr in RATES]
        best=min(fits,key=lambda trial:trial['best_val_mse'])['lr']
        for trial in fits:
            trials.append(dict(site=site,horizon=h,percent=p,lr=trial['lr'],best_val_mse=trial['best_val_mse'],
                               best_epoch=trial['best_epoch'],selected=trial['lr']==best))
        for seed in SEEDS[1:]: fit(out,setting,best,seed,device)
        choices[(site,h,p)]=best
    assert len(list((out/'checkpoints').glob('*.pt')))==48
    csv(out,'validation_search',trials)
    return choices


def evaluate(out,device,rows,choices):
    metrics=[];paired=[];peaks=[];leads=[];order=[];selected=[];examples=[];days=[]
    for site,h,p in CELLS:
        ts=pd.read_csv(ROOT/'data'/f'{site}.csv',usecols=['OT']).OT.to_numpy()
        tr=ts[TRAIN-TRAIN*p//100:TRAIN].astype(np.float32)
        mu,sd=tr.mean(),tr.std()
        beta,candidates=select_sar(ts,h,p)
        meta=dict(site=site,horizon=h,percent=p)
        order.extend([{**meta,**item} for item in candidates])
        nets=[]
        for name in ('linear','transformer','hybrid'):
            setting=HybridSetting(site,h,p,name) if name=='hybrid' else Setting(site,h,p,name)
            for seed in SEEDS:
                prior=rows[(rows.dataset==site)&(rows.horizon==h)&(rows.percent==p)&(rows.model==name)&(rows.variant=='main')&(rows.seed==seed)]
                lr=choices[(site,h,p)] if name=='hybrid' else float(prior.iloc[0].lr)
                root=out if name=='hybrid' else ROOT/'original'
                network,info=load_model(root,setting,lr,seed,device)
                if name=='hybrid': selected.append(checkpoint_path(out,setting,lr,seed))
                nets.append((name,seed,network,None if name=='hybrid' else float(prior.iloc[0].mae)))
        for block,start,stop in [('original',VALID,TEST),('later',TEST,CONFIRM)]:
            common={**meta,'block':block}
            x,y=split_windows(ts,start,stop,h); assert len(y)==2880-h+1
            xx=torch.as_tensor((x-mu)/sd,dtype=torch.float32,device=device)
            fixed={**baselines(x,h),'seasonal_AR':forecast_sar(x,h,beta)}
            preds=[(name,-1,yh,None) for name,yh in fixed.items()]
            preds += [(name,seed,predict(net,xx,h).cpu().numpy()*sd+mu,old) for name,seed,net,old in nets]
            errs={}
            for name,seed,yh,old in preds:
                item={**common,'model':name,'seed':seed}; vals=score(yh,y)
                if not np.isfinite(list(vals.values())).all(): raise ValueError(item)
                if old is not None and block=='original' and abs(vals['mae']-old)>0.002: raise ValueError('Original checkpoint score mismatch')
                metrics.append({**item,**vals,'origins':len(y)})
                examples.extend({**item,'origin_row':start,'lead':j+1,'observed':float(yt),'prediction':float(pred)}
                                for j,(yt,pred) in enumerate(zip(y[0],yh[0])))
                errors=np.abs(yh-y);errs.setdefault(name,[]).append(errors.mean(1))
                leads.extend({**item,'lead':j+1,'mae':float(v)} for j,v in enumerate(errors.mean(0)))
                if h==24:
                    yp,yt=yh[::24],y[::24];assert len(yt)==120
                    d=yp.max(1)-yt.max(1)
                    days.extend({**item,'origin_row':start+24*j,'observed_peak':float(truth.max()),'predicted_peak':float(pred.max()),
                                 'true_peak_lead':int(truth.argmax())+1,'predicted_peak_lead':int(pred.argmax())+1}
                                for j,(truth,pred) in enumerate(zip(yt,yp)))
                    peaks.append({**item,'days':len(d),'peak_bias':d.mean(),'peak_mae':abs(d).mean(),
                                  'timing_mae_hours':np.abs(yp.argmax(1)-yt.argmax(1)).mean()})
            for ref in ('transformer','linear','daily_profile','seasonal_AR'):
                delta=np.mean(errs['hybrid'],axis=0)-np.mean(errs[ref],axis=0)
                lo,hi=circular_interval(delta,168,np.random.default_rng(17027))
                paired.append({**common,'reference':ref,'delta_hybrid_mae':delta.mean(),'low95':lo,'high95':hi})
    results=csv(out,'scores_by_seed',metrics)
    assert len(results)==336 and not results.duplicated(['site','horizon','percent','block','model','seed']).any()
    assert results.groupby(['site','horizon','percent','block']).size().eq(14).all()
    assert len(paired)==96 and len(peaks)==168 and len(selected)==len(set(selected))==36
    assert len(days)==20160 and len(examples)==20160
    for name,table in [('paired_intervals',paired),('peak_metrics',peaks),('lead_mae',leads),('ar_validation',order),('first_origin_curves',examples),('daily_peaks',days)]:csv(out,name,table)
    results.groupby(['site','horizon','percent','block','model'],as_index=False)[['mae','rmse']].mean().to_csv(out/'mean_scores.csv',index=False)
    return selected


def run():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true');args=parser.parse_args()
    torch.set_num_threads(1); rows=check()
    if args.check:return
    if not torch.cuda.is_available(): raise SystemExit('CUDA GPU required for the 48 hybrid training fits. For CPU validation use --check.')
    device=torch.device('cuda:0')
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    out=ROOT/'ts_run';out.mkdir(exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise SystemExit('This run directory is active in another process.')
        manifest=dict(inputs_sha256=sha(ROOT/'inputs_sha256.json'),torch=str(torch.__version__),gpu=torch.cuda.get_device_name(device),
                      cuda=torch.version.cuda,numpy=np.__version__,pandas=pd.__version__,later_rows=[TEST,CONFIRM])
        if (out/'manifest.json').exists() and json.loads((out/'manifest.json').read_text())!=manifest:
            raise ValueError('Resume requires matching code, data and runtime. Use a fresh unpacked directory for a different run.')
        save_json(out/'manifest.json',manifest)
        choices=train_grid(out,device)
        selected=evaluate(out,device,rows,choices)
        files=sorted(out.glob('*.csv'))+[out/'manifest.json']+selected
        save_json(out/'COMPLETE.json',dict(fits=48,selected_checkpoints=36,score_rows=336,
                  sha256={str(f.relative_to(out)):sha(f) for f in files}))
        temp=ROOT/'Team17_TS_RESULTS.tmp'
        with ZipFile(temp,'w',ZIP_DEFLATED) as z:
            for f in files+[out/'COMPLETE.json']: z.write(f,'Team17_TS_RESULTS/'+str(f.relative_to(out)))
        os.replace(temp,ROOT/'Team17_TS_RESULTS.zip')
        print('Finished: Team17_TS_RESULTS.zip',flush=True)


if __name__=='__main__':run()
