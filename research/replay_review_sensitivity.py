"""Apply separately recorded audit labels in memory and rerun development only.

This does not modify raw data or implement an automated scorer. Targeted
labels are deliberately used in a retrospective sensitivity, never as a claim
of an online feature or independent evaluation.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analyze_replay_strategies import develop
from replay_feasibility import is_mixed, load_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--review', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output path')
    exported = json.loads((args.run_dir/'audit-export.json').read_text())
    review = json.loads(args.review.read_text())
    assert review['cache_sha256']==exported['cache_sha256']
    plan = exported['config']
    assert plan.get('calibration_only') and not plan['held_out']
    cache, _, metadata_hash = load_cache(args.run_dir/'metadata.jsonl', plan['calibration'], plan['max_new_tokens'])
    rows = defaultdict(list)
    for row in exported['metadata']:
        rows[row['prompt_id']].append(row)
    for values in rows.values():
        values.sort(key=lambda row: row['completion_index'])
    full = {(r['prompt_id'],r['completion_index']):r for r in exported['audit_rows']}
    seen = set()
    for r in review['rows']:
        key = (r['prompt_id'],r['completion_index'])
        assert key not in seen
        seen.add(key)
        assert hashlib.sha256(full[key]['completion'].encode()).hexdigest()==r['completion_sha256']
        assert rows[key[0]][key[1]]['reward']==r['recorded_reward']
        assert r['reviewed_reward'] in (None,0,1)
    variants = []
    for mode in ('clear_corrections_only', 'unresolved_assumed_correct'):
        revised = {pid:[dict(row) for row in values] for pid,values in rows.items()}
        overrides = []
        for r in review['rows']:
            value = r['reviewed_reward']
            if value is None:
                if mode=='clear_corrections_only':
                    continue
                value = 1
            if value==r['recorded_reward']:
                continue
            pid,i = r['prompt_id'],r['completion_index']
            revised[pid][i].update(reward=value,verifier_status='correct' if value else 'incorrect',
                                  answer_source='audit_sensitivity_override')
            overrides.append(dict(prompt_id=pid,completion_index=i,old=r['recorded_reward'],new=value))
        revised_cache={pid:tuple((row['generated_tokens'],row['reward']) for row in values) for pid,values in revised.items()}
        result = develop(revised_cache,revised,plan)
        variants.append(dict(mode=mode,overrides=overrides,summary=result['summary'],
            prediction_summary=result['prediction_summary'],comparisons=result['comparisons'],
            uniform_after_four=sum(not is_mixed(values[:4]) for values in revised_cache.values())))
    output = dict(scope='post_hoc_partial_targeted_audit_sensitivity',
        original_cache_sha256=exported['cache_sha256'],metadata_sha256=metadata_hash,
        review_sha256=hashlib.sha256(args.review.read_bytes()).hexdigest(),
        review_group_summary=review['group_summary'],variants=variants,
        caveats=['Only targeted reviewed answers are corrected; unreviewed labels may still be wrong.',
                 'Preliminary judgments are not independent team adjudication.',
                 'The unresolved-correct scenario is an endpoint sensitivity, not a finding.',
                 'Fit, folds, seeds and budget rules are unchanged; no hyperparameter search.',
                 'No raw file or deployed scorer is modified; no GPU generation or training occurs.'])
    with args.output.open('x') as file:
        json.dump(output,file,indent=2)
        file.write('\n')
    print(json.dumps([{k:v[k] for k in ('mode','uniform_after_four','summary')} for v in variants],indent=2))


if __name__=='__main__':
    main()
