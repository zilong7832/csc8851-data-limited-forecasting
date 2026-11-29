"""Draw the two test-period comparisons from per-setting MAE."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METHODS = [
    ('last_value','Last value'),('last_day','Repeat day'),('last_week','Repeat week'),
    ('daily_profile','Daily profile'),('seasonal_AR','Seasonal AR'),('holt_winters','Holt–Winters'),
    ('sarima','SARIMA'),('linear','Normalized linear'),('transformer','Direct patch'),('hybrid','Residual patch')]
COLORS=['#75848C']*4+['#805394']*3+['#175996','#A9541D','#007A73']


def plot(scores, directory):
    directory.mkdir(parents=True, exist_ok=True)
    df=pd.read_csv(scores)
    keys=['site','horizon','percent','block','model']
    assert df[keys].drop_duplicates().shape[0]==len(df)==240
    av=df.groupby(['block','model']).mae.mean()
    labels=[n for _,n in METHODS]
    fig, axes=plt.subplots(1,2,figsize=(11.6,4.2),sharey=True)
    fig.subplots_adjust(left=.15,right=.982,bottom=.13,top=.91,wspace=.21)
    for ax,period,title in zip(axes,['original','later'],['Original 120 days','Later 120 days']):
        vals=np.array([av[period,key] for key,_ in METHODS])
        for i,(val,col) in enumerate(zip(vals,COLORS)):
            ax.hlines(i,0,val,lw=2.7,color=col,alpha=.47)
            ax.scatter(val,i,s=39,color=col,zorder=3)
            ax.text(val+.11,i,f'{val:.3f}',va='center',ha='left',size=11,color='#233A47')
        for y in [3.5,6.5]:
            ax.axhline(y,color='#DDE5E8',lw=.7,zorder=0)
        ax.set(xlim=(0,5.45),ylim=(9.65,-.65),yticks=range(10),yticklabels=labels,xticks=range(0,6))
        ax.set_title(title,loc='left',weight='bold',fontsize=14,color='#173347')
        ax.set_xlabel('Mean absolute error (°C)',fontsize=13,color='#173347')
        ax.tick_params(labelsize=12,length=0,colors='#273D49',pad=4)
        ax.grid(axis='x',lw=.6,color='#E1E7E8');ax.set_axisbelow(True)
        ax.spines[['top','right','left']].set_visible(False);ax.spines['bottom'].set_color('#A1AFB4')
    for ext in ('png','pdf'):
        fig.savefig(directory/('ten_methods.'+ext),dpi=210,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scores',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();plot(a.scores,a.out)
