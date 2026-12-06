"""Plot the actual on-policy DEV-015 trajectories from the public verified summary."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

COLORS={'fixed8':'#244f83','adaptive':'#08756b','random':'#a56925'}
LABELS={'fixed8':'Fixed-8','adaptive':'Adaptive (uniform)','random':'Random depth'}
STYLES={'fixed8':('o','-'),'adaptive':('s','--'),'random':('^',':')}


def draw(result, directory):
    runs=result['arms']
    seeds=sorted({r['seed'] for r in runs})
    fig, axes=plt.subplots(1,len(seeds),figsize=(3.9*len(seeds),3.7),squeeze=False,
                           sharey=True,layout='constrained')
    for axis,seed in zip(axes[0],seeds):
        for arm in COLORS:
            cells=[r for r in runs if r['seed']==seed and r['arm']==arm]
            if not cells:continue
            curve=cells[0]['curve'];marker,style=STYLES[arm]
            axis.plot([c['actual']/1000 for c in curve],[100*c['accuracy'] for c in curve],
                      marker=marker,ls=style,label=LABELS[arm],color=COLORS[arm],ms={'fixed8':9,'adaptive':5.5,'random':3.5}[arm],lw=1.6,
                      markerfacecolor=COLORS[arm] if arm=='random' else 'none',markeredgewidth=1.2)
        axis.set_title(f'Paired seed {seed}',loc='left',fontweight='bold')
        axis.set_xticks([0,30,60,90]);axis.set_xlim(-3,93);axis.grid(axis='y',alpha=.22)
    axes[0][0].set_ylabel('Recorded held-out accuracy (%)')
    axes[0][-1].legend(fontsize=8,frameon=False,loc='upper right')
    fig.supxlabel('Actual cumulative generated training tokens (thousands)',fontsize=10)
    directory.mkdir(exist_ok=True,parents=True)
    fig.savefig(directory/'dev015_learning.png',dpi=240,bbox_inches='tight');plt.close(fig)
    fig,(a,b)=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    xs=np.arange(len(seeds));width=.26
    for i,arm in enumerate(COLORS):
        selected={r['seed']:r for r in runs if r['arm']==arm}
        points=[selected.get(s) for s in seeds]
        a.bar(xs+(i-1)*width,[100*(r['group_sizes'].get('12/4',0)+r['group_sizes'].get('4/12',0))/r['steps']
                    if r else np.nan for r in points],width,label=LABELS[arm],color=COLORS[arm])
        b.bar(xs+(i-1)*width,[r['wall_seconds']/60 if r else np.nan for r in points],width,color=COLORS[arm])
    for ax in (a,b):
        ax.set_xticks(xs,labels=[str(s) for s in seeds]);ax.set_xlabel('Paired seed');ax.grid(axis='y',alpha=.2)
    a.set(title='Allocation frequency',ylabel='Updates with 4/12 or 12/4 groups (%)')
    b.set(title='Compute per trajectory',ylabel='Worker minutes including evaluation')
    a.legend(fontsize=8,frameon=False)
    fig.savefig(directory/'dev015_allocation_compute.png',dpi=240,bbox_inches='tight');plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('result',type=Path);p.add_argument('directory',type=Path)
    a=p.parse_args();draw(json.loads(a.result.read_text()),a.directory)
