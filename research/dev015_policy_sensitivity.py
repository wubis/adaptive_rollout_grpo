"""Post-hoc adapter-change and greedy-response diagnostics on verified terminal checkpoints."""
import argparse
import io
import json
from pathlib import Path
import zipfile
import torch
from learning_controls import save, sha
from research.run_dev015 import SPEC, read


def checkpoint(archive,expected_sha):
    if sha(archive)!=expected_sha:raise ValueError('Archive differs from independent reconciliation')
    with zipfile.ZipFile(archive) as z:
        state=json.loads(z.read('summary.json'))
        cp=json.loads(z.read('progress.json'))['checkpoint']
        tensors=torch.load(io.BytesIO(z.read(cp+'/weights.pt')),map_location='cpu',weights_only=True)
        step_to_target={e['step']:int(t) for t,e in state['evaluations'].items()}
        draws={}
        for line in z.open('draws.jsonl'):
            r=json.loads(line)
            if r['phase']=='evaluation':draws[step_to_target[r['step']],r['prompt_id']]=r['ids']
    return tensors,draws


def effective_norm(tensors):
    # All initial B factors are zero; ||BA||_F^2 = tr(B^T B A A^T).
    total=0.;blocks=0
    for name,a in tensors.items():
        if '.lora_A.' not in name:continue
        b=tensors[name.replace('.lora_A.','.lora_B.')].double();a=a.double()
        total+=((b.T@b)*(a@a.T)).sum().item()
        blocks+=1
    if blocks==0: raise ValueError('Missing LoRA factors')
    return 2*max(total,0)**.5  # Frozen alpha=16, rank=8.


def analyze(downloads,verified):
    spec=read(SPEC);arms=[];comparisons=[]
    for seed in spec['seeds']:
        trajectories={}
        for arm in spec['arms']:
            name=f'{seed}-{arm}'
            init,starts=checkpoint(downloads/(name+'-0.zip'),read(verified/(name+'-0.json'))['archive_sha256'])
            weights,views=checkpoint(downloads/(name+'-90000.zip'),read(verified/(name+'-90000.json'))['archive_sha256'])
            if effective_norm(init)!=0:raise ValueError('Expected zero initial effective LoRA update')
            delta={p:(v-init[p]).double() for p,v in weights.items()}
            changed_by_target={}
            for t in spec['targets']:
                changed_by_target[str(t)]=sum(v!=views[t,q] for (_,q),v in starts.items())
            arms.append(dict(seed=seed,arm=arm,changed_tensors=sum(torch.count_nonzero(v).item()>0 for v in delta.values()),
                        tensor_count=len(weights),largest_parameter_change=max(v.abs().max().item() for v in delta.values()),
                        effective_weight_change_frobenius=effective_norm(weights),
                        changed_greedy_sequences_from_initial=changed_by_target))
            trajectories[arm]=views
        for control in ('fixed8','random'):
            counts={str(t):sum(trajectories['adaptive'][target,q]!=response
                               for (target,q),response in trajectories[control].items() if target==t)
                    for t in [0,*spec['targets']]}
            comparisons.append(dict(seed=seed,control=control,different_greedy_sequences=counts))
    return dict(status='post_hoc_descriptive',arms=arms,adaptive_vs_control=comparisons)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('downloads','verified','output'):p.add_argument(arg,type=Path)
    a=p.parse_args();torch.set_num_threads(1);save(a.output,analyze(a.downloads,a.verified))
