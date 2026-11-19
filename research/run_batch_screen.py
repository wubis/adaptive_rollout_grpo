"""Reproduce the recorded-label screen and two explicit partial-audit sensitivities.

Uses an original response cache or validated derived metadata plus targeted review. Never revises
the raw cache or deployed scorer. No new generation, training or GPU is used.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import platform
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from batch_allocation_replay import checkpoint_summary, screen, write_report
from replay_strategies import load_rows


def require_development_plan(plan):
    if not plan.get('calibration_only') or plan['held_out']:
        raise ValueError('Requires the calibration-only cache')


def load_inputs(run_dir):
    raw=run_dir/'rollouts.jsonl'
    if raw.exists():
        plan=json.loads((run_dir/'config.json').read_text())
        require_development_plan(plan)
        cache,rows,_,digest=load_rows(raw,plan['calibration'],plan['max_new_tokens'])
        metadata=[json.loads(line) for line in raw.read_text().splitlines()]
        exported=dict(config=plan,cache_sha256=digest,audit_rows=metadata)
        kind='original_response_cache'
    else:
        exported=json.loads((run_dir/'audit-export.json').read_text())
        plan=exported['config']
        require_development_plan(plan)
        source=run_dir/'metadata.jsonl'
        cache,rows,_,digest=load_rows(source,plan['calibration'],plan['max_new_tokens'])
        metadata=[json.loads(line) for line in source.read_text().splitlines()]
        if metadata!=exported['metadata']:
            raise ValueError('Derived metadata differs from the saved export')
        kind='derived_metadata_with_original_cache_provenance'
    return plan,cache,rows,digest,metadata,exported,kind


def run_scenarios(run_dir, output, review_path):
    if output.exists():
        raise FileExistsError('Use a new output directory')
    plan,cache,rows,digest,metadata,exported,kind=load_inputs(run_dir)
    review=json.loads(review_path.read_text())
    if review['cache_sha256']!=exported['cache_sha256']:
        raise ValueError('Review cache hash mismatch')
    full={(r['prompt_id'],r['completion_index']):r for r in exported['audit_rows']}
    seen=set()
    for r in review['rows']:
        key=(r['prompt_id'],r['completion_index'])
        if key in seen or r['reviewed_reward'] not in (None,0,1):
            raise ValueError('Invalid or duplicate review row')
        seen.add(key)
        if (hashlib.sha256(full[key]['completion'].encode()).hexdigest()!=r['completion_sha256']
                or rows[key[0]][key[1]]['reward']!=r['recorded_reward']):
            raise ValueError('Review answer/reward mismatch')
    source_names=['batch_allocation_replay.py','methods/batch_uncertainty.py','research/run_batch_screen.py',
        'analyze_replay_strategies.py','replay_strategies.py','replay_feasibility.py']
    provenance=dict(original_raw_cache_sha256=exported['cache_sha256'],
        input_sha256=digest,
        derived_metadata_sha256=digest if kind.startswith('derived_') else None,metadata_rows=len(metadata),
        review_sha256=hashlib.sha256(review_path.read_bytes()).hexdigest(),
        source_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in source_names},
        python_version=platform.python_version(),input_kind=kind)
    scenarios=[]
    # These scenarios were specified before running their results; no allocator
    # parameters or budget settings vary by labels.
    for name in ('recorded','clear_corrections_only','unresolved_assumed_correct'):
        revised=copy.deepcopy(rows)
        overrides=[]
        if name!='recorded':
            for r in review['rows']:
                value=r['reviewed_reward']
                if value is None:
                    if name=='clear_corrections_only': continue
                    value=1
                if value==r['recorded_reward']: continue
                pid,index=r['prompt_id'],r['completion_index']
                revised[pid][index].update(reward=value,verifier_status='correct' if value else 'incorrect')
                overrides.append(dict(prompt_id=pid,completion_index=index,reward=value))
        current={pid:tuple((r['generated_tokens'],r['reward']) for r in values) for pid,values in revised.items()}
        report=screen(current,revised,cap=plan['max_new_tokens'])
        report.update(provenance=provenance,scenario=name,overrides=overrides)
        write_report(report,output/name)
        scenarios.append(dict(scenario=name,overrides=overrides,config=report['config'],
            summary=report['summary'],checkpoints=checkpoint_summary(report),
            comparisons=report['comparisons'],report_sha256=hashlib.sha256((output/name/'report.json').read_bytes()).hexdigest()))
    result=dict(version='batch-screen-scenarios-v1',scope='exploratory_recorded_and_partial_label_sensitivity',
        provenance=provenance,scenarios=scenarios,
        caveats=['No complete clean-cache or independent efficacy evaluation.',
            'All 84 targeted labels were preliminarily reviewed; team confirmation remains pending.',
            'Partial corrections are diagnostic scenarios, not an implemented automated scorer.',
            'Full per-chunk traces are saved separately in each scenario report.'])
    (output/'scenarios.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps([dict(scenario=r['scenario'],overrides=len(r['overrides']),summary=r['summary']) for r in scenarios],indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--review',type=Path,default=ROOT/'research/evidence/2026-11-19-targeted-scorer-review.json')
    a=p.parse_args()
    run_scenarios(a.run_dir,a.output_dir,a.review)
