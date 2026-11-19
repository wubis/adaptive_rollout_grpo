# Export saved diagnostic/audit data only; no generation or training.
import base64,gzip,hashlib,json,pathlib
run=pathlib.Path('/content/adaptive_rollout_grpo/artifacts/replay.colab-20261119T172930Z')
raw=(run/'rollouts.jsonl').read_bytes()
assert hashlib.sha256(raw).hexdigest()=='bcf1b38b760950f137d137349bbf679b87269a2266859a7244526e78677191e4'
all_rows=[json.loads(line) for line in raw.splitlines()]
rep=json.loads((run/'candidate-development/report.json').read_text())
config=json.loads((run/'config.json').read_text())
lookup={(r['prompt_id'],r['completion_index']):r for r in all_rows}
groups={}
for fold in rep['folds']:
    for trial in fold['paired']['reports']:
        for g in trial['runs']['pooled_cost']['groups']:
            if g['reason']!='mixed': continue
            rs=[lookup[(g['prompt_id'],i)] for i in range(g['rollouts'])]
            negatives=[r for r in rs if r['reward']==0]
            if all(r['verifier_status']=='unparseable' for r in negatives):
                groups[(g['prompt_id'],g['rollouts'])]=dict(prompt_id=g['prompt_id'],rollouts=g['rollouts'],selection_reason='pooled_unparseable_only_negative')
for pid,n in [('math-algebra-train-537',8),('math-algebra-train-912',4),('math-algebra-train-325',4)]:
    groups[(pid,n)]=dict(prompt_id=pid,rollouts=n,selection_reason='single_changed_decision')
needed={(pid,i) for pid,n in groups for i in range(n)}
bundle=dict(scope='saved_cache_metadata_and_targeted_audit_export',cache_sha256=hashlib.sha256(raw).hexdigest(),
 config=config,collection=json.loads((run/'collection.json').read_text()),report=rep,
 metadata=[{k:v for k,v in r.items() if k not in ('completion','token_ids')} for r in all_rows],
 audit_groups=list(groups.values()),audit_rows=[{k:v for k,v in r.items() if k!='token_ids'} for r in all_rows if (r['prompt_id'],r['completion_index']) in needed])
encoded=base64.b64encode(gzip.compress(json.dumps(bundle).encode())).decode()
print('AUDIT_EXPORT_START')
print(encoded)
print('AUDIT_EXPORT_END')
print('Targeted groups:',len(groups),'full answers:',len(bundle['audit_rows']),'all metadata rows:',len(bundle['metadata']))
