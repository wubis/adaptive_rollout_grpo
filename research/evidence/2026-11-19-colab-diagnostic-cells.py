# Archived analysis cells from the dated Colab run.
# Reads saved artifacts only; the runtime directory must already exist.
# Run in the existing Colab runtime; no model generation or training.

# Analyze saved artifacts only. No model generation or training.
import json, pathlib, hashlib
from collections import Counter, defaultdict
RUN = pathlib.Path('/content/adaptive_rollout_grpo/artifacts/replay.colab-20261119T172930Z')
report = json.loads((RUN / 'candidate-development/report.json').read_text())
rows = [json.loads(line) for line in (RUN / 'rollouts.jsonl').read_text().splitlines()]
by_prompt = defaultdict(list)
for row in rows: by_prompt[row['prompt_id']].append(row)
for values in by_prompt.values(): values.sort(key=lambda row: row['completion_index'])
def mixed(values): return len({row['reward'] for row in values}) == 2
uniform = {pid: values for pid, values in by_prompt.items() if not mixed(values[:4])}
summary = dict(cache_sha256=hashlib.sha256((RUN / 'rollouts.jsonl').read_bytes()).hexdigest(),
    completions=len(rows), prompts=len(by_prompt), generated_tokens=sum(row['generated_tokens'] for row in rows),
    statuses=dict(Counter(row['verifier_status'] for row in rows)), truncated=sum(row['truncated'] for row in rows),
    uniform_after_four=len(uniform), all_fail_after_four=sum(values[0]['reward']==0 for values in uniform.values()),
    all_correct_after_four=sum(values[0]['reward']==1 for values in uniform.values()),
    mixed_by_count={str(n):sum(mixed(values[:n]) for values in by_prompt.values()) for n in (4,8,12,16)},
    eventual_mix_among_initial_uniform=sum(mixed(values) for values in uniform.values()),
    collection=json.loads((RUN/'collection.json').read_text()), prediction=report['prediction_summary'], arms={})
summary['collection'] = {k:v for k,v in summary['collection'].items() if k != 'prompts'}
for arm in ('pooled_cost','token_cost','shrinkage_cost','prefix_probability','4','8','12','16'):
    comp=[r for r in report['comparisons'] if r['arm']==arm]
    switches=[]; unique_groups={}; gains=[]; examples=[]; rounds=0; unsupported=0; continuations=0; trajectory_differences=0
    for fold in report['folds']:
        for trial in fold['paired']['reports']:
            run=trial['runs'][arm]
            trajectory_differences += run['trajectory_differs_from_pooled']
            ds=run.get('selection_diagnostics')
            for window in run['windows']:
                for record in window['rounds']:
                    rounds+=1; unsupported+=record.get('unsupported_continuations',0)
                    continuations+=sum(a['start']>0 for a in record['actions'])
                    if ds is None and arm=='token_cost':
                        p=record['pooled_cost']; t=record['token_cost']
                        changed={(a['prompt_id'],a['start']) for a in p}!={(a['prompt_id'],a['start']) for a in t}
                        switches.append(dict(changed=changed,both_action_types=record['both_action_types'],changed_action_type=sum(a['start']>0 for a in p)!=sum(a['start']>0 for a in t)))
                        if changed and len(examples)<3: examples.append(dict(fold=fold['fold'],seed=trial['seed'],pooled=p,selected=t))
            if ds is not None:
                switches.extend(ds)
                for d in ds:
                    if d['changed'] and len(examples)<3: examples.append(dict(fold=fold['fold'],seed=trial['seed'],**d))
            for group in run['groups']:
                if group['reason']=='mixed': unique_groups[(group['prompt_id'],group['rollouts'])]=group
    classified=Counter()
    for (pid,n), group in unique_groups.items():
        prefix=by_prompt[pid][:n]; negative=[r for r in prefix if r['reward']==0]
        classified['parseable_negative_contrast']+=any(r['verifier_status']=='incorrect' for r in negative)
        classified['unparseable_only_negative']+=all(r['verifier_status']=='unparseable' for r in negative)
        classified['truncated_negative_overlap']+=any(r['truncated'] for r in negative)
        classified['initially_all_fail']+=len({r['reward'] for r in prefix[:4]})==1 and prefix[0]['reward']==0
        classified['initially_all_correct']+=len({r['reward'] for r in prefix[:4]})==1 and prefix[0]['reward']==1
    summary['arms'][arm]=dict(aggregate=next(r for r in report['summary'] if r['arm']==arm),
        evaluated_rounds=rounds, continuation_actions=continuations,unsupported_offers=unsupported,
        trajectory_differences=trajectory_differences,diagnostic_rounds=len(switches),
        coavailable_rounds=sum(d['both_action_types'] for d in switches),changed_rounds=sum(d['changed'] for d in switches),
        type_switch_rounds=sum(d['changed_action_type'] for d in switches),examples=examples,
        repeated_mixed_groups=sum(r['mixed_groups'] for r in comp),
        repeated_parseable=sum(r['parseable_contrast'] for r in comp),
        repeated_unparseable_only=sum(r['unparseable_only_negative'] for r in comp),
        repeated_truncated_negative=sum(r['truncated_negative_groups'] for r in comp),
        unique_prompt_prefix_groups=len(unique_groups),unique_group_classification=dict(classified),
        positive_pairs=sum(r['gain_over_pooled']>0 for r in comp),negative_pairs=sum(r['gain_over_pooled']<0 for r in comp),
        stop_reasons=dict(Counter(r['stop_reason'] for r in comp)))
print('DIAGNOSTICS_JSON_START')
print(json.dumps(summary, indent=2))
print('DIAGNOSTICS_JSON_END')
(RUN/'diagnostics-summary.json').write_text(json.dumps(summary,indent=2))

# Inspect the single changed decision; saved data only.
import json
f = next(f for f in report['folds'] if f['fold']==3)
e = f['fit']['estimates']
pid = 'math-algebra-train-537'
first = by_prompt[pid][:4]
state = '4:' + str(first[0]['reward'])
print('SWITCH_DETAIL_START')
detail = dict(fold=3,order_seed=71,prompt_id=pid,initial_rewards=[r['reward'] for r in first],
    prefix_tokens=sum(r['generated_tokens'] for r in first), fresh_estimate=e['fresh'], continuation_estimate=e[state],
    continuation_next_chunk=[{k:r[k] for k in ('completion_index','reward','verifier_status','truncated','generated_tokens')} for r in by_prompt[pid][4:8]],
    displaced_fresh_chunk=[{k:r[k] for k in ('completion_index','reward','verifier_status','truncated','generated_tokens')} for r in by_prompt['math-algebra-train-912'][:4]])
print(json.dumps(detail,indent=2))
print('SWITCH_DETAIL_END')
summary['switch_detail']=detail
(RUN/'diagnostics-summary.json').write_text(json.dumps(summary,indent=2))
from IPython.display import Markdown, display
display(Markdown('## Saved-cache diagnostics (no new generation)\n\n| Method | Dispatch changes | Continuation actions | Unique mixed groups | Unparseable-only negative groups |\n|---|---:|---:|---:|---:|\n' + '\n'.join('| '+a+' | '+str(summary['arms'][a]['changed_rounds'])+' / '+str(summary['arms'][a]['evaluated_rounds'])+' | '+str(summary['arms'][a]['continuation_actions'])+' | '+str(summary['arms'][a]['unique_prompt_prefix_groups'])+' | '+str(summary['arms'][a]['unique_group_classification']['unparseable_only_negative'])+' |' for a in ('pooled_cost','token_cost','shrinkage_cost','prefix_probability')) + '\n\nParsing metadata are not independently adjudicated correctness.'))
