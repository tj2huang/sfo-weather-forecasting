"""Rebuild report figures from the saved walk-forward results."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from study import OUT

NAVY,TEAL,RUST = '#19364B','#007668','#BD4D29'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False,
                     'axes.labelcolor':NAVY,'text.color':NAVY,
                     'xtick.color':NAVY,'ytick.color':NAVY})

def effects():
    curves = pd.read_csv(OUT/'curves.csv.gz',parse_dates=['month'])
    fig,axes = plt.subplots(1,3,figsize=(11,3.6),layout='constrained')
    for ax,(key,label) in zip(axes,[
        ('pressure_gap_hpa','Sacramento minus SFO (hPa)'),
        ('remaining_warming_f','NBM high minus morning temp (°F)'),
        ('sfo_westerly_kt','Wind from the west (knots)')]):
        ax.grid(axis='y',color='#dee7ea')
        ax.axhline(0,color=NAVY,lw=.8)
        for t,g in curves[curves.feature==key].groupby('month'):
            last = t==curves.month.max()
            ax.plot(g.value,g.effect_f,color=TEAL if last else '#86A0AB',
                    lw=2.6 if last else .9,alpha=1 if last else .34)
        ax.set_xlabel(label)
        ax.tick_params(length=0)
    axes[0].set_ylabel('Contribution to correction (°F)')
    fig.suptitle('GAM estimates across 36 monthly fits',fontsize=15,fontweight='bold')
    fig.savefig(OUT/'effects.png',dpi=150,bbox_inches='tight')
    plt.close(fig)

def comparison():
    labels = {'inland':'Inland temperatures','warming':'Morning warming','clouds':'Clouds and visibility',
              'flow':'Wind and pressure changes','guidance':'Forecast uncertainty','all':'All five groups'}
    df = pd.read_csv(OUT/'contrasts.csv').set_index('model')
    fig,ax = plt.subplots(figsize=(8.5,3.6),layout='constrained')
    ax.axvline(0,color=NAVY,lw=1)
    for j,k in enumerate(labels):
        row = df.loc['gam_'+k]
        color = TEAL if row.delta_mse<0 else RUST
        ax.plot([row.lo,row.hi],[j,j],color=color,lw=2)
        ax.scatter(row.delta_mse,j,color=color,s=55,zorder=3)
    ax.set_yticks(range(len(labels)),list(labels.values()))
    ax.set_ylim(len(labels)-.4,-.6)
    ax.set_xlabel('Change in mean squared error (°F²)    /    Negative favors added features')
    ax.tick_params(length=0,pad=8)
    ax.set_title('Adding one feature group to the GAM',loc='left',fontsize=15,fontweight='bold',pad=12)
    ax.grid(axis='x',color='#dee7ea')
    fig.savefig(OUT/'features.png',dpi=150,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':
    effects()
    comparison()
