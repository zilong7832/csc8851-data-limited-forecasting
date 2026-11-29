"""Join the completed experiments and calculate paired, pointwise uncertainty."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def run(framework, supplement, out):
    sys.path.insert(0,str(framework.resolve()))
    from run_supplement import HybridSetting, Setting, load_model, predict, split_windows
    from final.summarize import circular_interval
    torch.set_num_threads(2)
    old=pd.read_csv(supplement/'mean_scores.csv')
    new=pd.read_csv(out/'scores.csv')
    keys=['site','horizon','percent','block','model']
    all_scores=pd.concat([old,new],ignore_index=True)[keys+['mae','rmse']].sort_values(keys)
    assert len(all_scores)==240 and not all_scores[keys].duplicated().any()
    assert all_scores.groupby(keys[:-1]).size().eq(10).all()
    all_scores.to_csv(out/'ten_method_scores.csv',index=False)
    original=pd.read_csv(framework/'original/test_by_seed.csv').query("variant=='main' and model=='transformer'")
    lr=pd.read_csv(supplement/'validation_search.csv').query('selected').set_index(keys[:3]).lr
    error=pd.read_csv(out/'origin_errors.csv.gz')
    rows=[]
    for (s,h,pct),sub in original.groupby(['dataset','horizon','percent']):
        series=pd.read_csv(framework/'data'/(s+'.csv')).OT.to_numpy()
        train=series[8640-8640*pct//100:8640].astype(np.float32)
        nets={}
        for model,cls,root in [('transformer',Setting,framework/'original'),('hybrid',HybridSetting,supplement)]:
            nets[model]=[load_model(root,cls(s,h,pct,model),lr.loc[(s,h,pct)] if model=='hybrid' else float(sub.loc[sub.seed.eq(seed),'lr'].iloc[0]),seed,torch.device('cpu'))[0] for seed in range(3)]
        for block,start,stop in [('original',11520,14400),('later',14400,17280)]:
            x,y=split_windows(series,start,stop,h)
            xx=torch.as_tensor((x-train.mean())/train.std(),dtype=torch.float32)
            truth=all_scores.query('site==@s and horizon==@h and percent==@pct and block==@block').set_index('model')
            subset=error.query('site==@s and horizon==@h and percent==@pct and block==@block')
            for model in nets:
                with torch.inference_mode():
                    err=np.mean([np.abs(predict(net,xx,h).numpy()*train.std()+train.mean()-y).mean(1) for net in nets[model]],axis=0)
                assert abs(err.mean()-truth.loc[model,'mae'])<2e-4
                for ref in ['holt_winters','sarima']:
                    by_origin=subset[subset.model.eq(ref)].sort_values('origin_row')
                    np.testing.assert_array_equal(by_origin.origin_row,np.arange(start,stop-h+1))
                    d=err-by_origin.absolute_error.to_numpy()
                    lo,hi=circular_interval(d,168,np.random.default_rng(170008),repetitions=2000)
                    rows.append(dict(site=s,horizon=h,percent=pct,block=block,patch_model=model,reference=ref,mae_difference=d.mean(),low95=lo,high95=hi,n_origins=len(d)))
    assert len(rows)==96
    pd.DataFrame(rows).to_csv(out/'paired_patch_classical.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['framework','supplement','out']:
        parser.add_argument('--'+name,required=True,type=Path)
    a=parser.parse_args()
    run(a.framework,a.supplement,a.out)
