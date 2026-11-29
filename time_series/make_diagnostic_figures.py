from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
r=Path(__file__).resolve().parent
figdir=r/'figures';figdir.mkdir(exist_ok=True)
def read(name):return pd.read_csv(r/'diagnostics'/(name+'.csv'))
def data(site):return pd.read_csv(r/'data'/(site+'.csv'),nrows=14400)
blue='#195792';teal='#007E80';gold='#AC5A19';ink='#152F42';light='#62798B';purple='#805394'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'text.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink,'axes.edgecolor':'#8CA2AF','xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlelocation':'left','legend.frameon':False,'figure.facecolor':'white','savefig.facecolor':'white','axes.axisbelow':True,'pdf.fonttype':42,'axes.unicode_minus':True})
def layout(n=1,w=11.9,h=3.65,ratios=None):
 f,axes=plt.subplots(1,n,figsize=(w,h),squeeze=False,layout='constrained',gridspec_kw={'width_ratios':ratios} if ratios else {})
 for ax in axes.flat:ax.grid(axis='y',alpha=.25)
 return f,axes[0]
def save(f,n):
 f.savefig(figdir/(n+'.png'),dpi=165);f.savefig(figdir/(n+'.pdf'));plt.close(f)
s2=data('ETTh2');week=s2.OT[11520-168:11520].to_numpy().reshape(7,24)
f,(a,)=layout(w=7.65,h=3.70)
a.plot(np.arange(-168,0),week.ravel(),color=blue,lw=2);a.axvspan(0,24,color='#F8EDD9');a.axvline(0,color=gold,ls='--')
a.text(11,26,'Next\nday',color=gold,ha='center',weight='bold');a.set(xlabel='Hours relative to the first test forecast',ylabel='Oil temperature (°C)',xticks=[-168,-120,-72,-24,0,24],xlim=(-168,24));save(f,'week')
f,(a,b)=layout(2,ratios=[1,1.07]);tp=read('training_profile');ta=read('training_acf')
for site,col in [('ETTh1',blue),('ETTh2',teal)]:
 sub=tp.query('site==@site');a.plot(sub.hour,sub['mean'],lw=2.9,label=site,color=col)
 sub=ta.query("site==@site and series=='day_centered' and lag<=72");b.plot(sub.lag,sub.r,color=col,lw=2.4,label=site)
 rr=sub.query('lag==24').r.iloc[0];b.plot(24,rr,'o',color=col);b.annotate(f'{rr:.2f}',(24,rr),xytext=(6,5),textcoords='offset points',color=col,weight='bold',fontsize=12)
a.set(title='Average shape of a training day',xlabel='Hour of day',ylabel='Deviation from daily mean (°C)',xticks=[0,6,12,18,23]);a.axhline(0,lw=.8,color=light);a.legend(loc='upper left')
b.set(title='How strongly the shape repeats',xlabel='Lag (hours)',ylabel='Autocorrelation',xticks=[0,12,24,36,48,60,72],ylim=(-.82,1.1));b.axhline(0,lw=.8,color=light);b.axvline(24,color=light,ls=':',lw=1);save(f,'rhythm')
f,(a,)=layout(w=7.55,h=3.85);a.grid(False)
im=a.imshow(week-week.mean(1,keepdims=True),aspect='auto',cmap='RdBu_r',vmin=-8,vmax=8)
a.set(xlabel='Hour of day',xticks=[0,6,12,18,23],yticks=range(7),yticklabels=[f'Oct {j}' for j in range(17,24)])
cb=f.colorbar(im,ax=a,pad=.025,shrink=.89);cb.set_label('From daily mean (°C)');save(f,'heat')
f,(a,b)=layout(2);date=s2.date.iloc[11520][:10]
t=s2.OT[11520-72:11520].to_numpy()
a.plot(np.arange(-48,0),t[-48:],color=teal,lw=2.6,label='Latest 48 readings')
a.plot(np.arange(-48,0),t[:-24],color=gold,lw=2,ls='--',label='Same hours a day earlier')
a.set(xlabel='Hours before forecast',ylabel='Oil temperature (°C)',title='Align the last two days');a.legend(fontsize=11)
b.plot(np.arange(-48,0),t[-48:]-t[:-24],color=blue,lw=2.5);b.axhline(0,color=light,lw=1)
b.set(xlabel='Hours before forecast',ylabel='Change over 24 hours (°C)',title='Model the difference');save(f,'difference')
f,axes=layout(2);pairs=read('paired').query("model=='seasonal_AR'")
for a,site in zip(axes,('ETTh1','ETTh2')):
 sub=pairs.query('site==@site').reset_index(drop=True)
 a.axvspan(-.40,0,color='#EAF5F3');a.axvline(0,color=light,lw=1.2)
 for k,v in enumerate(sub.itertuples()):
  y=5-k;col=teal if v.horizon==24 else blue
  a.plot([v.low95,v.high95],[y,y],color=col,lw=2.4);a.plot(v.delta_mae_vs_linear,y,'o',color=col,ms=7)
 a.set(yticks=range(6),yticklabels=[f'{v.horizon}h  /  {v.percent}%' for v in list(sub.itertuples())[::-1]],xlim=(-.40,.34),ylim=(-.6,5.6),title=site,xlabel='Seasonal AR minus linear MAE (°C)')
 a.grid(axis='y',visible=False);a.grid(axis='x',alpha=.22)
save(f,'forest')
f,axes=layout(2);rc=read('residual_acf')
for a,site in zip(axes,('ETTh1','ETTh2')):
 for model,label,col,lead in [('linear_s0','Linear, lead 1',blue,1),('seasonal_AR','Seasonal AR, lead 1',teal,1),('linear_s0','Linear, lead 24',gold,24)]:
  sub=rc.query('site==@site and model==@model and lead==@lead and 1<=lag<=36')
  a.plot(sub.lag,sub.r,lw=2.2,label=label,color=col,ls='--' if lead==24 else '-')
 a.axhline(0,color=light,lw=1);a.set(xlabel='Lag between hourly forecast origins',ylabel='Error autocorrelation',title=site,ylim=(-.55,1),xticks=[1,6,12,18,24,30,36])
axes[1].legend(loc='upper right',fontsize=10.5);save(f,'residual')
f,(a,)=layout(w=7.55,h=3.95)
q=read('daily_peaks').query("site=='ETTh2' and model=='linear_s0'")
a.scatter(q.true_peak,q.pred_peak,s=22,alpha=.73,color=blue,edgecolors='none')
v=[min(q.true_peak.min(),q.pred_peak.min())-1,max(q.true_peak.max(),q.pred_peak.max())+1]
a.plot(v,v,color=gold,ls='--',label='Perfect daily maximum');a.set(xlim=v,ylim=v,xlabel='Observed daily maximum (°C)',ylabel='Forecast daily maximum (°C)');a.legend();save(f,'peaks')
f,(a,)=layout(w=7.55,h=3.85)
q=read('forecast_case').query("site=='ETTh2'")
obs=q.query("model=='linear_s0'");a.plot(obs.lead,obs.truth,color=ink,lw=3.4,label='Observed')
for m,c,l,s in [('linear_s0',blue,'Linear','-'),('transformer_s0',gold,'Patch','--'),('seasonal_AR',teal,'Seasonal AR',':')]:
 d=q.query('model==@m');a.plot(d.lead,d.prediction,color=c,lw=2.5,label=l,ls=s)
a.plot(16,obs.truth.max(),'o',color=ink);a.annotate('35.15°C',(16,obs.truth.max()),xytext=(-3,-18),textcoords='offset points',ha='right',fontsize=12,weight='bold')
a.set(xlabel='Forecast lead (hours)',ylabel='Oil temperature (°C)',xticks=[1,4,8,12,16,20,24]);a.legend(ncol=2,fontsize=11,loc='upper left');save(f,'case')
