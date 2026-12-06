"""Independently reconcile a private DEV-015 archive with the registered allocation and scorer."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import zipfile

from learning_controls import sha
from research.dev013_audit import extract, rational
from methods.probe_reuse import extensions, step_cap
from research.run_dev015 import MANIFEST, SPEC, read, verify_rows
from verifier import parse_answer
from verifier_v2 import grade_answer


def verify(path, data, tokenizer, source, target=None):
    spec=read(SPEC);verify_rows(data,read(MANIFEST))
    with zipfile.ZipFile(path) as z:
        if z.testzip(): raise ValueError('Archive CRC failure')
        load=lambda filename:json.loads(z.read(filename))
        state=load('summary.json');progress=load('progress.json')
        if load('ledger.json')!=state['ledger'] or state['ledger']['pending'] is not None:
            raise ValueError('Live ledger differs from the clean boundary')
        ids=state['identities'];seed=int(ids['seed']);arm=ids['arm']
        if (seed not in spec['seeds'] or arm not in spec['arms'] or ids['source']!=source
                or ids['manifest']!=sha(MANIFEST) or ids['protocol']!=sha(SPEC)):
            raise ValueError('Unregistered source, population or trajectory')
        cp=progress['checkpoint']+'/'; mb=z.read(cp+'manifest.json'); manifest=json.loads(mb)
        raw=z.read('draws.jsonl')
        if (hashlib.sha256(mb).hexdigest()!=progress['sha256'] or manifest['identities']!=ids
                or manifest['step']!=state['step'] or manifest['rollout_sha256']!=hashlib.sha256(raw).hexdigest()
                or load(cp+'state.json')!=state or any(hashlib.sha256(z.read(cp+k)).hexdigest()!=h
                                                        for k,h in manifest['files'].items())):
            raise ValueError('Checkpoint or raw prefix hash failed')
        if any(f'step-{i:03d}/manifest.json' not in z.namelist() for i in range(state['step']+1)):
            raise ValueError('Missing intermediate checkpoint identity')
    records=[json.loads(line) for line in raw.splitlines()]
    cursor=0
    inputs=Counter();generated=Counter();statuses=Counter();literals=Counter()
    expected_q={r['prompt_id']:r for rows in data.values() for r in rows}
    scores={p:parse_answer(q['gold_answer']) for p,q in expected_q.items()}
    numeric={p:rational(q['gold_answer']) for p,q in expected_q.items()}
    lengths={}
    from checkpointed_fixed8 import formatted
    def consume(q,phase,step,block,i,cap):
        nonlocal cursor
        r=records[cursor];cursor+=1
        pid=q['prompt_id']
        if (r['prompt_id'],r['phase'],r['step'],r['block'],r['index'])!=(pid,phase,step,block,i):
            raise ValueError('Unexpected question, generation role or order')
        if pid not in lengths: lengths[pid]=len(tokenizer.encode(formatted(q['problem'])).ids)
        tokens=r['ids']
        if not 1<=len(tokens)<=cap or tokenizer.decode(tokens,skip_special_tokens=True)!=r['completion']:
            raise ValueError('Completion does not match its token ledger')
        # EOS from the immutable Qwen2.5-Math-1.5B generation configuration.
        if (151643 in tokens[:-1] or r['truncated'] != (tokens[-1]!=151643)
                or r['truncated'] and len(tokens)!=cap):
            raise ValueError('EOS and truncation disagree')
        if lengths[pid]!=r['input_tokens']:raise ValueError('Logical input length differs')
        grade=grade_answer(r['completion'],q['problem'],scores[pid],truncated=r['truncated'])
        if (grade.reward,grade.status)!=(r['reward'],r['status']):raise ValueError('V2 score differs')
        inputs[phase]+=lengths[pid];generated[phase]+=len(tokens);statuses[phase,grade.status]+=1
        statuses[phase,'truncated']+=int(r['truncated'])
        literal=extract(r['completion'],r['truncated'])
        if numeric[pid] is not None and literal is not None:
            literals[phase,'covered']+=1
            literals[phase,'correct']+=int(numeric[pid]==literal)
            literals[phase,'disagree']+=int((numeric[pid]==literal)!=grade.reward)
        return r

    eval_token_hashes={}
    def evaluate_at(t,step,spent):
        before=generated['evaluation'];observations=[];view_hash=hashlib.sha256()
        for j,q in enumerate(data['evaluation']):
            row=consume(q,'evaluation',step,j//spec['eval_batch'],0,spec['answer_cap'])
            observations.append(row['reward'])
            view_hash.update(json.dumps([row['prompt_id'],row['ids']],separators=(',',':')).encode()+b'\n')
        eval_token_hashes[str(t)]=view_hash.hexdigest()
        e=state['evaluations'][str(t)]
        if (e['step'],e['train_tokens'],e['generated'],e['rewards'])!=(step,spent,generated['evaluation']-before,observations):
            raise ValueError('Held-out evaluation differs')

    order=list(data['train']);random.Random(seed+spec['order_seed_offset']).shuffle(order)
    spent=0;target_index=0;expected_evals=['0'];evaluate_at(0,0,0)
    for step,u in enumerate(state['updates'],1):
        horizon=spec['targets'][target_index];cap=step_cap(spent,horizon,spec['answer_cap'])
        rows=order[2*step-2:2*step];before=generated['probe']+generated['extension']
        coin=random.Random(f'dev015:{seed}:{step}').randrange(2)
        def four(slot,phase,block):
            out=[consume(rows[slot],phase,step,block,j,cap) for j in range(4)]
            expected=seed*100000+step*16+slot*4+(0 if phase=='probe' else 1+block)
            if any(o['seed']!=expected for o in out):raise ValueError('Wrong collection stream')
            return [o['reward'] for o in out]
        probes=[four(slot,'probe',0) for slot in range(2)]
        allocation=extensions(arm,probes,coin); rewards=[list(r) for r in probes]
        for slot,count in enumerate(allocation):
            for block in range(count//4):rewards[slot].extend(four(slot,'extension',block))
        cost=generated['probe']+generated['extension']-before
        expected=dict(step=step,arm=arm,cap=cap,prompts=[r['prompt_id'] for r in rows],coin=coin,
                      probe_rewards=probes,extensions=list(allocation),generated=cost,optimized=cost,
                      sizes=[len(r) for r in rewards],successes=[sum(r) for r in rewards],
                      mixed=sum(len(set(r))>1 for r in rewards))
        if any(u[k]!=v for k,v in expected.items()) or not 0<=u['max_logprob_error']<=0.01:
            raise ValueError('Failed update or probe-reuse reconciliation')
        spent+=cost
        if not step_cap(spent,horizon,spec['answer_cap']):
            evaluate_at(horizon,step,spent);target_index+=1;expected_evals.append(str(horizon))
    if (len(records)!=cursor or state['step']!=len(state['updates']) or state['train_tokens']!=spent
            or generated['evaluation']!=state['eval_tokens'] or sum(generated.values())!=state['ledger']['generated_tokens']
            or sum(inputs.values())!=state['ledger']['input_tokens'] or list(state['evaluations'])!=expected_evals
            or target is not None and expected_evals[-1]!=str(target)):
        raise ValueError('Consumption, trajectory or checkpoint differs')
    if progress['complete']!=(expected_evals[-1]==str(spec['targets'][-1])):
        raise ValueError('Terminal status differs')
    summary=dict(archive_sha256=sha(path),seed=seed,arm=arm,source=source,initial_adapter=state['initial_adapter'],
                 terminal_adapter=state['adapter'],resources=state['resources'],steps=state['step'],
                 verified_responses=cursor,generated_by_role=dict(generated),input_by_role=dict(inputs),
                 statuses={f'{phase}_{k}':v for (phase,k),v in statuses.items()},peak_bytes=state['peak_bytes'],
                 strict_literal={f'{phase}_{k}':v for (phase,k),v in literals.items()},
                 seconds=state['seconds'],evaluations=state['evaluations'],evaluation_tokens_sha256=eval_token_hashes,
                 updates=state['updates'])
    return summary, records
