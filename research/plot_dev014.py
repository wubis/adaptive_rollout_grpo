"""Visualize the registered full-gradient screen from its public aggregate."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from research.run_dev013 import ranks
from research.plot_dev013 import BLUE,GOLD,GREY,TEAL,save


def operational(rows,stats):
    n=len(rows);selected=stats['selected_indices'];tables={}
    for key in ('fixed8','priority','round_robin','random_expectation','binary'):
        if key=='fixed8': weights=np.ones(n)
        elif key=='random_expectation': weights=np.full(n,.5)
        else: weights=np.array([i in selected[key] for i in range(n)],dtype=float)
        eligible=sum(r['fresh_tokens']-(1-w)*r['extra_tokens'] for w,r in zip(weights,rows))
        history=sum(r['history_tokens'] for r in rows) if key in ('priority','binary') else 0
        mixed=sum(w*r['mixed8']+(1-w)*r['mixed4'] for w,r in zip(weights,rows))
        tables[key]=dict(prompts=n,fours=n-sum(weights),eights=sum(weights),eligible=eligible,history=history,
                         charged=eligible+history,mixed=mixed)
    return tables


def paired_sensitivity(rows, stats):
    """Descriptive pair-bootstrap differences of aggregate gain/cost ratios."""
    pairs = np.arange(len(rows)).reshape(-1, 2)
    selected = np.asarray(stats['selected_indices']['priority'])
    costs = np.array([r['extra_tokens'] for r in rows])
    gains = np.array([r['mse_reduction'] for r in rows])
    if not np.all(np.any(pairs == selected[:, None], axis=1)):
        raise ValueError("Each selected extension must belong to its registered pair")
    resamples = np.random.default_rng(7919).integers(len(pairs), size=(4000, len(pairs)))

    def ratios(pair_gains, pair_costs):
        return pair_gains[resamples].sum(axis=1) / pair_costs[resamples].sum(axis=1)

    candidate = ratios(gains[selected], costs[selected])
    controls = {
        'round_robin': ratios(gains[pairs[:, 0]], costs[pairs[:, 0]]),
        'random_expectation': ratios(gains[pairs].mean(axis=1), costs[pairs].mean(axis=1)),
    }
    return {key: np.quantile(candidate - baseline, [.025, .975]).tolist()
            for key, baseline in controls.items()}


def draw(summary):
    stats,report=summary['statistics'],summary['execution'];rows=report['prompts']
    fig,(ax,bar)=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    x=ranks([r['priority'] for r in rows]); y=ranks([r['mse_reduction']/r['extra_tokens'] for r in rows])
    ax.plot([1,16],[1,16],lw=.8,color=GREY,linestyle='--')
    ax.scatter(x,y,s=38,c=TEAL,edgecolors='white',linewidth=.5,zorder=3)
    ax.set(title='Full-gradient prediction',xlabel='Predicted priority rank',ylabel='Measured MSE reduction / token rank',
           xlim=(.3,16.7),ylim=(.3,16.7),xticks=[1,4,8,12,16],yticks=[1,4,8,12,16])
    ax.text(.03,.95,f"Spearman ρ = {stats['primary']['rho']:.3f}",transform=ax.transAxes,va='top')
    names=['Gradient disagreement','Random (expected)','Round-robin','Mixed pairs / token']
    vals=[stats['paired_gain_per_token'][k] for k in ('priority','random_expectation','round_robin','binary')]
    bar.barh(names,vals,color=[TEAL,BLUE,BLUE,GREY],height=.58);bar.invert_yaxis();bar.axvline(0,lw=.8,color=GREY)
    bar.ticklabel_format(axis='x',style='sci',scilimits=(0,0),useMathText=True)
    bar.set(title='One extension per pair',xlabel='Aggregate MSE reduction / token');bar.grid(axis='x',alpha=.2)
    save(fig,'full_gradient_value')


if __name__=='__main__':
    summary=json.loads((Path(__file__).parent/'dev014_results.json').read_text())
    plt.rcParams.update({'font.size':9,'axes.titlesize':11,'axes.titleweight':'bold','axes.titlelocation':'left',
                         'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True})
    draw(summary)
    rows, stats = summary['execution']['prompts'], summary['statistics']
    print(json.dumps(dict(arms=operational(rows, stats),
                          post_hoc_paired_difference_intervals=paired_sensitivity(rows, stats)), indent=2))
