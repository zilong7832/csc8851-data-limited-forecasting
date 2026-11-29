from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
S=Path(__file__).resolve().parent
import argparse
parser=argparse.ArgumentParser(description='Render the later-period comparison and application figures.')
parser.add_argument('--out',type=Path,required=True)
figdir=parser.parse_args().out
figdir.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(S/'paired_intervals.csv').query("block=='later' and reference=='transformer'").sort_values(['site','horizon','percent'])
blue='#195792';teal='#007E80';gold='#AC5A19';ink='#152F42';light='#62798B';purple='#805394'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.labelcolor':ink,'text.color':ink,'axes.edgecolor':'#8CA2AF','xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlelocation':'left','legend.frameon':False,'pdf.fonttype':42,'axes.axisbelow':True})
def save(f,n):
 f.savefig(figdir/(n+'.png'),dpi=180);f.savefig(figdir/(n+'.pdf'));plt.close(f)
f,axes=plt.subplots(1,2,figsize=(11.7,3.75),layout='constrained')
for ax,site in zip(axes,['ETTh1','ETTh2']):
 sub=d[d.site.eq(site)]
 ax.axvspan(-.325,0,color='#e9f3f1');ax.axvline(0,color='#7b8b95',lw=1.3)
 for i,row in enumerate(sub.itertuples()):
  y=5-i;c=teal if row.horizon==24 else blue
  ax.plot([row.low95,row.high95],[y,y],color=c,lw=2.65)
  ax.scatter(row.delta_hybrid_mae,y,28,color=c,zorder=3)
 ax.set(yticks=range(5,-1,-1),yticklabels=[f'{h}h  /  {p}%' for h,p in zip(sub.horizon,sub.percent)],xlim=(-.325,.163),ylim=(-.55,5.55),xticks=[-.3,-.2,-.1,0,.1],xlabel='Residual patch minus patch MAE (°C)',title=site)
 ax.grid(axis='x',color='#d5dfe3',lw=.7);ax.tick_params(axis='y',length=0)
save(f,'transfer')
df=pd.read_csv(S/'daily_peaks.csv.gz').query("site=='ETTh2' and percent==100 and seed==0 and model=='linear'")
f,ax=plt.subplots(figsize=(7.3,3.9),layout='constrained')
for bl,color,mark,lbl in [('original',blue,'o','Original 120 days'),('later',gold,'^','Later 120 days')]:
 g=df[df.block.eq(bl)]
 ax.scatter(g.observed_peak,g.predicted_peak,s=18,alpha=.67,c=color,marker=mark,label=lbl,edgecolors='none')
mins=min(df.observed_peak.min(),df.predicted_peak.min())-1;maxs=max(df.observed_peak.max(),df.predicted_peak.max())+1
ax.plot([mins,maxs],[mins,maxs],color=ink,lw=1.1,ls='--');ax.set(xlim=(mins,maxs),ylim=(mins,maxs),xlabel='Measured daily maximum (°C)',ylabel='Forecast daily maximum (°C)');ax.grid(axis='y',alpha=.18);ax.legend(loc='upper left',fontsize=11)
save(f,'peak_periods')
f,ax=plt.subplots(figsize=(7.2,3.8),layout='constrained')
c=pd.read_csv(S/'first_origin_curves.csv.gz').query("block=='original' and site=='ETTh2' and horizon==24 and percent==100")
for m,seed,col,ls,label in [('linear',0,blue,':','Linear'),('transformer',0,gold,'--','Patch'),('hybrid',0,teal,'-','Residual patch')]:
 sub=c[(c.model==m)&(c.seed==seed)].sort_values('lead');ax.plot(sub.lead,sub.prediction,lw=2.1,color=col,ls=ls,label=label)
ax.plot(sub.lead,sub.observed,lw=2.9,color=ink,label='Measured');ax.scatter([16],[35.1465],s=22,color=ink,zorder=3)
ax.set(xlim=(1,24),xticks=[1,4,8,12,16,20,24],xlabel='Forecast lead (hours)',ylabel='Oil temperature (°C)');ax.grid(axis='y',alpha=.22);ax.legend(ncol=2,loc='upper left',fontsize=10.5)
save(f,'case_hybrid')
