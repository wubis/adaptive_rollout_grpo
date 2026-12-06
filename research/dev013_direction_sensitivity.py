"""Post-hoc uncertainty diagnostic. Resample prompts independently in all three roles."""
import argparse
from collections import Counter
import json
import math
import numpy as np
from methods.first_token_value import Draw,Predictor,dot,group_gradient,reward_direction
from research.dev013_inputs import load
from research.run_dev013 import spearman


def run(cache):
    spec,_,groups,(fit_ids,ref_ids,ids)=load(cache)
    draws={p:[Draw(r['token_ids'][0],r['generated_tokens'],r['reward']) for r in rows] for p,rows in groups.items()}
    fit=[draws[p] for p in fit_ids]; ref=[draws[p] for p in ref_ids]; deltas=[]
    for p in ids:
        rows=draws[p][4:12];center=[d.token for d in draws[p][12:16]]
        g4=group_gradient(rows[:4],center);g8=group_gradient(rows,center)
        cost=sum(d.length for d in rows[4:])
        deltas.append({t:(g8.get(t,0.)-g4.get(t,0.))/cost for t in set(g4)|set(g8)})
    generator=np.random.default_rng(spec['bootstrap_seed']); values=[];cosines=[]
    for _ in range(spec['bootstrap_repeats']):
        predictor=Predictor.fit([fit[i] for i in generator.integers(len(fit),size=len(fit))])
        h=reward_direction([ref[i] for i in generator.integers(len(ref),size=len(ref))])
        selected=generator.integers(len(ids),size=len(ids))
        estimates=[predictor.predict(draws[ids[i]][:4])['candidate'] for i in selected]
        outcomes=[dot(h,deltas[i]) for i in selected]
        rho=spearman(estimates,outcomes)
        if rho is not None:values.append(rho)
        denom=math.sqrt(dot(h,h)*dot(predictor.h,predictor.h))
        if denom:cosines.append(dot(h,predictor.h)/denom)
    frequencies=Counter(d.token for rows in draws.values() for d in rows)
    return dict(scope='post-hoc prompt bootstrap across fitting, reference and decision populations',
                resamples=spec['bootstrap_repeats'],seed=spec['bootstrap_seed'],defined_rhos=len(values),
                rho_percentiles=np.quantile(values,[.025,.5,.975]).tolist(),
                direction_cosine_percentiles=np.quantile(cosines,[.025,.5,.975]).tolist(),
                distinct_first_tokens=len(frequencies),most_common_count=max(frequencies.values()),
                uniform_first_token_questions=sum(len({d.token for d in rows})==1 for rows in draws.values()),
                questions=len(draws))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cache');a=p.parse_args();print(json.dumps(run(a.cache),indent=2))
