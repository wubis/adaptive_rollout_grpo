"""Aggregate the fixed DEV-015 endpoints from locally reconciled trajectory reports."""
import argparse
from collections import Counter
import itertools
import math
from pathlib import Path
import numpy as np
from research.run_dev015 import SPEC, read
from learning_controls import save


def per_arm(report):
    updates=report['updates'];c=Counter(tuple(u['sizes']) for u in updates)
    counts=Counter(); rescued=0;eligible=0;targeted=0
    for u in updates:
        un=[len(set(p))==1 for p in u['probe_rewards']]
        active=un[0]!=un[1]
        counts['discordant_probes']+=active
        counts['both_uniform']+=all(un);counts['both_mixed']+=not any(un)
        for i in range(2):
            if active and un[i]:
                eligible+=1;targeted+=int(u['extensions'][i]==8)
                rescued+=int(0<u['successes'][i]<u['sizes'][i])
    curve=[dict(target=int(t),actual=e['train_tokens'],correct=sum(e['rewards']),n=len(e['rewards']),
                accuracy=np.mean(e['rewards']),eval_tokens=e['generated'],step=e['step'])
           for t,e in report['evaluations'].items()]
    area=sum((b['actual']-a['actual'])*(a['accuracy']+b['accuracy'])/2 for a,b in zip(curve,curve[1:]))
    tokens=sum(u['generated'] for u in updates)
    return dict(seed=report['seed'],arm=report['arm'],archive_sha256=report['archive_sha256'],
                initial_adapter=report['initial_adapter'],terminal_adapter=report['terminal_adapter'],
                steps=len(updates),train_tokens=tokens,optimized=sum(u['optimized'] for u in updates),
                evaluation_tokens=report['generated_by_role']['evaluation'],input_tokens=sum(report['input_by_role'].values()),
                inputs_by_role=report['input_by_role'],tokens_by_role=report['generated_by_role'],
                v2_status=report['statuses'],strict_literal=report.get('strict_literal',{}),peak_bytes=report['peak_bytes'],wall_seconds=report['seconds'],
                collection_seconds=sum(u['gen_seconds'] for u in updates),
                update_seconds=sum(u['update_seconds'] for u in updates),
                evaluation_seconds=sum(e['seconds'] for e in report['evaluations'].values()),
                group_sizes={f'{a}/{b}':n for (a,b),n in sorted(c.items())},activation=dict(counts),
                mixed_groups=sum(u['mixed'] for u in updates),groups=2*len(updates),
                uniform_in_discordant_pairs=eligible,uniform_given_eight=targeted,uniform_ended_mixed=rescued,
                reduced_cap_updates=sum(u['cap']<384 for u in updates),
                peak_logprob_error=max((u['max_logprob_error'] for u in updates),default=0),
                unique_train_prompts=len({p for u in updates for p in u['prompts']}),
                curve=curve,auc=area/tokens if tokens else None)


def compare(completed, spec):
    arms=[per_arm(r) for r in completed]
    by={(r['seed'],r['arm']):r for r in completed}
    seeds=[s for s in spec['seeds'] if all((s,a) in by for a in spec['arms'])]
    result={}
    by_arm_row={(r['seed'],r['arm']):r for r in arms}
    initialization_checks={}
    for seed in seeds:
        group=[by[seed,a] for a in spec['arms']]
        baseline_hashes=[r.get('evaluation_tokens_sha256',{}).get('0') for r in group]
        initialization_checks[str(seed)]=dict(
            adapter_sha256=group[0]['initial_adapter'],
            baseline_response_sha256=baseline_hashes[0],
            identical_baseline_responses=(len(set(baseline_hashes))==1 if all(baseline_hashes) else None),
        )
        if (len({r['initial_adapter'] for r in group})!=1
                or any(r['evaluations']['0']['rewards']!=group[0]['evaluations']['0']['rewards'] for r in group)):
            raise ValueError('Initial policy or paired baseline prediction differs')
        for target in spec['targets']:
            spends=[r['evaluations'][str(target)]['train_tokens'] for r in group]
            if max(spends)>target or min(spends)<target*(1-spec['spend_tolerance_fraction']):
                raise ValueError('Observed spends violate the registered comparison')
    for control in ('fixed8','random'):
        if not seeds:continue
        paired=np.array([np.array(by[s,'adaptive']['evaluations']['90000']['rewards'])-
                         np.array(by[s,control]['evaluations']['90000']['rewards']) for s in seeds])
        d=100*paired.mean(axis=1);mean=float(d.mean());n=len(d)
        signs=np.array(list(itertools.product((-1,1),repeat=n)))
        p=float(np.mean(abs((signs*d).mean(axis=1))>=abs(mean)-1e-12))
        sd=float(d.std(ddof=1)) if n>1 else None
        # Student-t 0.975 quantiles for the only possible nondegenerate sample sizes.
        margin={2:12.7062047364,3:4.3026527297}[n]*sd/math.sqrt(n) if n>1 else None
        question_mean=100*paired.mean(axis=0);rng=np.random.default_rng(spec['bootstrap_seed'])
        indices=rng.integers(len(question_mean),size=(spec['bootstrap_repeats'],len(question_mean)))
        auc_changes=[100*(by_arm_row[s,'adaptive']['auc']-by_arm_row[s,control]['auc']) for s in seeds]
        checkpoints={}
        for t in (0,*spec['targets']):
            checkpoints[str(t)]=[100*(np.mean(by[s,'adaptive']['evaluations'][str(t)]['rewards'])-
                                      np.mean(by[s,control]['evaluations'][str(t)]['rewards'])) for s in seeds]
        result[control]=dict(paired_seed_differences_pp=d.tolist(),mean_pp=mean,sample_sd_pp=sd,
            paired_auc_differences_pp=auc_changes,mean_auc_difference_pp=float(np.mean(auc_changes)),
            paired_curve_differences_pp=checkpoints,
            seed_t_interval_pp=[mean-margin,mean+margin] if n>1 else None,sign_flip_p=p,
            conditional_question_interval_pp=np.quantile(question_mean[indices].mean(axis=1),[.025,.975]).tolist(),
            wins=(paired>0).sum(axis=1).tolist(),losses=(paired<0).sum(axis=1).tolist())
    qualifies=(len(seeds)==spec['required_pairs'] and all(r['mean_pp']>=spec['meaningful_pp'] and
                     min(r['paired_seed_differences_pp'])>0 for r in result.values()))
    return dict(arms=arms,complete_triplets=seeds,initialization_checks=initialization_checks,
                comparisons=result,favorable_recorded_endpoint=qualifies,
                independent_adjudication=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('verified',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();spec=read(SPEC);runs=[]
    for s in spec['seeds']:
        for arm in spec['arms']:
            f=a.verified/f'{s}-{arm}-90000.json'
            if f.exists():runs.append(read(f))
    save(a.output,compare(runs,spec))
