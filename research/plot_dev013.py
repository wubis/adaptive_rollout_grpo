"""Rebuild the report figures and bounded historical AUCs from public summaries."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

HERE = Path(__file__).resolve().parent
# DEV-011 and DEV-012, same 64 development questions at steps 0, 10, 20.
HISTORICAL = [(83, 90019, (26,31,32)), (97,92733,(26,26,25)), (113,89961,(26,25,25))]
TEAL, BLUE, GOLD, GREY = '#15776d','#235589','#c2801d','#526271'


def midpoint_bounds(total):
    # Ten updates, two prompts per update, eight responses with lengths 1..384.
    count = 10*2*8
    return max(count,total-384*count),min(384*count,total-count)


def bounded_auc(total, scores):
    a,b,c = scores
    values = [(t*(a+b)+(total-t)*(b+c))/(2*total*64) for t in midpoint_bounds(total)]
    return min(values),max(values)


def save(fig, name):
    path = HERE/'figures'
    path.mkdir(exist_ok=True)
    fig.savefig(path/(name+'.png'),dpi=240,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def historical():
    fig, axes = plt.subplots(1,3,figsize=(10,3.25),sharex=True,sharey=True,layout='constrained')
    for ax,(seed,total,counts) in zip(axes,HISTORICAL):
        low,high = [t/1000 for t in midpoint_bounds(total)]
        y0,y1,y2 = [100*n/64 for n in counts]
        end = total/1000
        ax.fill([0,low,end,high],[y0,y1,y2,y1],color=BLUE,alpha=.10,edgecolor='none')
        for t in [low,high]:
            ax.plot([0,t,end],[y0,y1,y2],color=BLUE,lw=.7,alpha=.5)
        ax.hlines(y1,low,high,color=TEAL,lw=3)
        ax.plot([0,end],[y0,y2],'o',color=BLUE,ms=6)
        ax.set_title(f'Seed {seed} · '+('discovery' if seed==83 else 'replication'),loc='left')
        ax.set(xticks=[0,30,60,90],ylim=(37.2,51.5),xlim=(-4,98))
        ax.text(end,y2+.5,f'{counts[-1]}/64',ha='right',color=BLUE,fontsize=9)
        ax.grid(axis='y')
    axes[0].set_ylabel('Recorded accuracy (%)')
    fig.supxlabel('Cumulative generated training tokens (thousands)',fontsize=10)
    save(fig,'fixed8_learning')


def screen(data):
    fig,(ax,bar) = plt.subplots(1,2,figsize=(10,3.9),layout='constrained',gridspec_kw={'width_ratios':[1,1.12]})
    points = data['points']
    x = [p['predicted']*1e8 for p in points]; y=[p['observed']*1e8 for p in points]
    ax.axhline(0,color=GREY,linewidth=.8); ax.axvline(0,color=GREY,linewidth=.8)
    ax.scatter(x,y,s=29,color=TEAL,alpha=.75,edgecolor='white',linewidth=.4)
    ax.set(title='Prediction on 36 decision prompts',xlabel='Predicted gain / token (×10⁻⁸)',ylabel='Measured gain / token (×10⁻⁸)')
    ax.text(.97,.96,f"Spearman ρ = {data['primary']['rho']:.3f}",va='top',ha='right',transform=ax.transAxes,fontsize=9)
    values = data['paired_gain_per_token']
    order = ['candidate','random_expectation','round_robin','coefficient','cost_only']
    names = ['Gradient predictor','Random (expected)','Round-robin','Coefficient only','Cost only']
    bar.barh(names,[values[k]*1e8 for k in order],height=.58,color=[TEAL,BLUE,BLUE,GREY,GREY]);bar.invert_yaxis()
    bar.axvline(0,color='#24313c',lw=.8);bar.set(title='One extension per pair',xlabel='Aggregate measured gain / token (×10⁻⁸)')
    bar.grid(axis='x'); save(fig,'marginal_value')


def allocation(data):
    fig,(a,b) = plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    arms = ['fixed8','random','round_robin','candidate','coefficient','cost_only']
    names = ['Fixed-8','Random','Round-robin','Gradient predictor','Coefficient only','Cost only']
    for ax,labels,series,colors in [
        (a,['4 responses','8 responses'],[[data['arms'][k]['sizes'].get(str(n),0) for k in arms] for n in (4,8)],[GOLD,TEAL]),
        (b,['Loss-eligible','History'],[[data['arms'][k][metric]/1000 for k in arms] for metric in ('eligible_loss_tokens','history_tokens')],[BLUE,GOLD])]:
        left=np.zeros(len(arms))
        for label,values,color in zip(labels,series,colors):
            ax.barh(names,values,height=.62,left=left,label=label,color=color);left+=values
        ax.invert_yaxis();ax.legend(loc='upper center',bbox_to_anchor=(.5,-.18),frameon=False,ncol=2,fontsize=8)
    a.set(title='Allocated group sizes',xlabel='Decision prompts',xlim=(0,38));a.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=5))
    b.set(title='Charged replay cost',xlabel='Generated completion tokens (thousands)',xlim=(0,95));b.axvline(90,color=GREY,ls='--',lw=.9)
    save(fig,'allocation_cost')


if __name__ == '__main__':
    plt.rcParams.update({'font.size':9,'axes.titlesize':11,'axes.titleweight':'bold','axes.titlelocation':'left',
                         'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'grid.alpha':.22,
                         'font.family':'DejaVu Sans','text.color':'#20313c','axes.labelcolor':'#20313c'})
    results=json.loads((HERE/'dev013_results.json').read_text())
    historical(); screen(results); allocation(results)
    for seed,total,scores in HISTORICAL:
        print(seed,midpoint_bounds(total),bounded_auc(total,scores))
