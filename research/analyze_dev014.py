"""Compute preregistered DEV-014 endpoints from a complete GPU measurement."""
import argparse
import json
from pathlib import Path
from research.dev013_inputs import ROOT, digest
from research.run_dev013 import correlation


def analyze(report, spec):
    rows=report['prompts']
    if (report['status']!='complete' or len(rows)!=spec['questions']
            or [r['prompt_id'] for r in rows]!=report['questions'] or report['pending'] is not None):
        raise ValueError('All registered questions and a clean ledger are required')
    tokens=sum(r['history_tokens']+r['fresh_tokens']+r['reference_tokens'] for r in rows)
    if (tokens+report['smoke_generated']!=report['generated'] or report['generated']>spec['maximum_generated_tokens']
            or report['smoke_input']+sum(r['input_tokens'] for r in rows)!=report['input_tokens']):
        raise ValueError('Role token totals do not reconcile')
    scores=[r['priority'] for r in rows]
    primary=correlation(scores,[r['mse_reduction']/r['extra_tokens'] for r in rows],spec)
    cached=correlation(scores,[r['two_block_mse_reduction']/r['extra_tokens'] for r in rows],spec)
    pairs=[(j,j+1) for j in range(0,len(rows),2)]
    selected={key:[max(pair,key=lambda i:rows[i][key]) for pair in pairs] for key in ('priority','binary')}
    selected['round_robin']=[p[0] for p in pairs]
    def evaluate(indices):
        return sum(rows[i]['mse_reduction'] for i in indices)/sum(rows[i]['extra_tokens'] for i in indices)
    gain={k:evaluate(indices) for k,indices in selected.items()}
    gain['random_expectation']=evaluate(range(len(rows)))
    overhead=sum(r['online_seconds'] for r in rows)/(.5*sum(r['fresh_seconds'] for r in rows))
    changed=sum(x!=y for x,y in zip(selected['priority'],selected['round_robin']))
    gates=dict(rank=primary['rho'] is not None and primary['rho']>=spec['minimum_rho'],
               interval=bool(primary['interval'] and primary['interval'][0]>0),
               random=gain['priority']>gain['random_expectation'],round_robin=gain['priority']>gain['round_robin'],
               changes=changed>=spec['minimum_changed_pairs'],overhead=overhead<=spec['maximum_overhead_fraction'])
    return dict(primary=primary,two_block_reference=cached,paired_gain_per_token=gain,changed_pairs=changed,
                overhead_fraction=overhead,online_seconds=sum(r['online_seconds'] for r in rows),
                zero_priorities=scores.count(0),gates=gates,decision='advance' if all(gates.values()) else 'stop',
                collected_tokens={k:sum(r[k] for r in rows) for k in ('history_tokens','fresh_tokens','reference_tokens')},
                selected_indices=selected)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('summary',type=Path);args=p.parse_args()
    path=ROOT/'research/dev014_protocol.json';report=json.loads(args.summary.read_text())
    if report['config_sha256']!=digest(path): raise ValueError('Protocol changed')
    print(json.dumps(analyze(report,json.loads(path.read_text())),indent=2,allow_nan=False))
