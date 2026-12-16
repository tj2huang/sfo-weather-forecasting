"""Lab 06 visualization from the saved forecasts."""
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from figures import TEAL, NAVY, RUST, OUT


def plot():
    data = pd.read_csv(OUT/'distribution_predictions.csv',index_col='date')
    calibration = pd.read_csv(OUT/'spread_calibration.csv')
    fig,(left,right) = plt.subplots(1,2,figsize=(11,4.2),gridspec_kw={'width_ratios':[1.28,1]})
    fig.subplots_adjust(left=.055,right=.98,top=.77,bottom=.17,wspace=.25)
    for ax in (left,right):
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#dce6e9')
        ax.tick_params(length=0,pad=6)
    left.set_title('Two mornings near 68°F',loc='left',weight='bold',fontsize=14,pad=36)
    idx = np.arange(6)
    for day,shift,color in [('2023-07-26',-.19,TEAL),('2025-02-28',.19,NAVY)]:
        row = data.loc[day]
        label = f"{pd.Timestamp(day):%b %d, %Y}   SD {row.sd_f:.2f}°F"
        left.bar(idx+shift,row[[f'p{k}' for k in range(1,7)]],width=.36,color=color,label=label)
    left.set_xticks(idx,['≤64','65–66','67–68','69–70','71–72','≥73'])
    left.set_ylim(0,.46)
    left.yaxis.set_major_formatter(PercentFormatter(1))
    left.legend(frameon=False,ncol=2,loc='lower left',bbox_to_anchor=(-.02,1),fontsize=9,
                columnspacing=1.5,handlelength=1.1)
    left.set_xlabel('Illustrative daily high bins (°F)',labelpad=10)

    right.set_title('How well does spread predict error?',loc='left',weight='bold',fontsize=14,pad=36)
    right.text(0,1.04,'Each point represents one fifth of the forecasts',transform=right.transAxes)
    right.plot([1.35,3.2],[1.35,3.2],ls='--',lw=1.2,color='#8296A3')
    right.scatter(calibration.predicted_rms_sd,calibration.rmse,color=TEAL,s=58,zorder=2)
    right.annotate('Widest fifth',xy=(calibration.predicted_rms_sd.iloc[-1],calibration.rmse.iloc[-1]),
                   xytext=(-10,-24),textcoords='offset points',ha='right',color=RUST,
                   arrowprops={'arrowstyle':'-','color':RUST})
    right.set(xlim=(1.35,3.2),ylim=(1.35,3.2),xticks=[1.5,2,2.5,3],yticks=[1.5,2,2.5,3])
    right.set_xlabel('Predicted spread, RMS standard deviation (°F)',labelpad=10)
    right.set_ylabel('Observed RMSE (°F)',labelpad=9)
    fig.savefig(OUT/'distribution.png',dpi=155,bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    plot()
