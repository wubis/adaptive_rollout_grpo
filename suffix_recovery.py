"""Bounded DEV-004 paired-prefix/suffix measurement on fresh development data.

One actual 1024-token stream supplies each paired 384-token view. This is not
an online pause/resume throughput benchmark or a GRPO learning comparison.
Heavy model, dataset and verifier imports occur only in the relevant command.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from fractions import Fraction
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from random import Random
import subprocess
import sys
from time import perf_counter
import zipfile

from fixed8 import SAMPLING
from verifier import boxed_answer

ROOT = Path(__file__).resolve().parent
VERSION = 'suffix-recovery-v1'
SHORT_CAP, LONG_CAP, GROUP_SIZE = 384, 1024, 8
PROMPTS_PER_LEVEL = 4
SPLIT_SEED, ROLLOUT_SEED = 1709, 2309
TOKEN_LIMIT, WALL_SECONDS, EXTRA_BUDGET = 163840, 3600, 1536
MODEL_ID = 'Qwen/Qwen2.5-Math-1.5B'
MODEL_REVISION = '4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalized(problem):
    return ' '.join(problem.casefold().split())


def read_json(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8') as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write('\n')


def exclusions(source_rows=None):
    """All previously assigned IDs, including untouched reserved replay data."""
    ids, problems = set(), set()
    for filename in ['pilot_math.json', 'replay_feasibility.json', 'calibration_study.json']:
        plan = read_json(ROOT/filename)
        for field in ['training', 'validation', 'calibration', 'held_out']:
            for row in plan.get(field, []):
                ids.add(row['prompt_id'])
                problems.add(normalized(row['problem']))
        ids.update(plan.get('prior_validation_ids', []))
        ids.update(plan.get('excluded_ids', []))
    for line in (ROOT/'validation_smoke.jsonl').read_text().splitlines():
        row = json.loads(line)
        ids.add(row['prompt_id'])
        problems.add(normalized(row['problem']))
    if source_rows is not None:
        for pid in ids:
            index = int(pid.rsplit('-', 1)[1])
            if not 0 <= index < len(source_rows):
                raise ValueError('Prior source index is absent from the dataset')
            problems.add(normalized(source_rows[index]['problem']))
    return ids, problems


def select_prompts(rows, excluded_ids, excluded_problems, parse_gold):
    strata = {f'Level {level}': [] for level in range(1, 6)}
    seen = set(excluded_problems)
    for index, row in enumerate(rows):
        pid, key = f'math-algebra-train-{index}', normalized(row['problem'])
        if pid in excluded_ids or key in seen:
            continue
        gold = boxed_answer(row['solution'])
        if row['level'] not in strata or not gold or not parse_gold(gold):
            continue
        seen.add(key)
        strata[row['level']].append(dict(prompt_id=pid, problem=row['problem'],
                                        gold_answer=gold, level=row['level']))
    if any(len(values) < PROMPTS_PER_LEVEL for values in strata.values()):
        raise ValueError('Insufficient fresh parseable questions in at least one level')
    rng = Random(SPLIT_SEED)
    selected = [row for values in strata.values() for row in rng.sample(values, PROMPTS_PER_LEVEL)]
    rng.shuffle(selected)
    return selected, {key: len(value) for key, value in strata.items()}


def prepare(source, output_dir):
    import pyarrow.parquet as parquet
    from verifier import parse_answer

    previous = read_json(ROOT/'replay_feasibility.json')
    if sha256(source) != previous['dataset_sha256']:
        raise ValueError('Dataset bytes differ from the pinned Algebra train source')
    rows = parquet.read_table(source).to_pylist()
    ids, problems = exclusions(rows)
    prompts, sizes = select_prompts(rows, ids, problems, parse_answer)
    plan = {key: previous[key] for key in ['dataset', 'dataset_revision', 'dataset_file', 'dataset_sha256']}
    plan.update(version=VERSION, development_only=True, prompts=prompts,
        split_seed=SPLIT_SEED, rollout_seed=ROLLOUT_SEED,
        sampling_rule='Ascending rows; exclude prior IDs/text; deduplicate normalized text; parseable boxed gold; Random(1709).sample four per level 1..5, then shuffle.',
        excluded_ids=sorted(ids), excluded_normalized_problems=sorted(problems),
        stratum_population_sizes=sizes, model_id=MODEL_ID, model_revision=MODEL_REVISION,
        dtype='float32', attention='eager', sampling={'do_sample':True, 'num_return_sequences':GROUP_SIZE, **SAMPLING},
        short_cap=SHORT_CAP, long_cap=LONG_CAP, samples_per_prompt=GROUP_SIZE,
        max_generated_tokens=TOKEN_LIMIT, collection_wall_seconds=WALL_SECONDS,
        additional_token_ceiling=EXTRA_BUDGET, spend_comparability_gap=SHORT_CAP,
        min_eligible_all_fail_questions=5, min_spend_comparable_all_fail_questions=5,
        min_extra_recovery_groups=2, min_relative_recovery_yield_gain=0.1,
        max_all_eligible_yield_loss=0.1, advancement_requires_scorer_audit=True,
        verifier='final-answer-v2', verifier_sha256=sha256(ROOT/'verifier_v2.py'),
        verifier_dependency_sha256=sha256(ROOT/'verifier.py'),
        source_sha256={name:sha256(ROOT/name) for name in ['suffix_recovery.py','fixed8.py','smoke_fixed8.py']},
        caveats=['Fresh development measurement, not reserved final evaluation.',
                 'Paired prefixes project a single long-cap sample; separate short-cap batch RNG need not match.',
                 'The sampler has no max-length-dependent logits processors.',
                 'No resumed-generation latency, KV-cache efficiency or GRPO accuracy is measured.',
                 'Known scorer errors require a fresh answer audit before interpretation.'])
    check_plan(plan)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_new(output_dir/'config.json', plan)
    write_new(output_dir/'preparation.json', dict(config_sha256=sha256(output_dir/'config.json'),
        dataset_sha256=sha256(source), source_file=Path(source).name, prompts=len(prompts)))
    return plan


def check_plan(plan):
    expected = dict(version=VERSION, development_only=True, model_id=MODEL_ID,
        model_revision=MODEL_REVISION, dtype='float32', attention='eager',
        split_seed=SPLIT_SEED, rollout_seed=ROLLOUT_SEED,
        sampling={'do_sample':True,'num_return_sequences':GROUP_SIZE,**SAMPLING},
        short_cap=SHORT_CAP, long_cap=LONG_CAP, samples_per_prompt=GROUP_SIZE,
        max_generated_tokens=TOKEN_LIMIT, collection_wall_seconds=WALL_SECONDS,
        additional_token_ceiling=EXTRA_BUDGET, spend_comparability_gap=SHORT_CAP,
        min_eligible_all_fail_questions=5, min_spend_comparable_all_fail_questions=5,
        min_extra_recovery_groups=2, min_relative_recovery_yield_gain=0.1,
        max_all_eligible_yield_loss=0.1, advancement_requires_scorer_audit=True,
        verifier='final-answer-v2',
        verifier_sha256=sha256(ROOT/'verifier_v2.py'),
        verifier_dependency_sha256=sha256(ROOT/'verifier.py'))
    expected.update({k:read_json(ROOT/'replay_feasibility.json')[k]
                     for k in ['dataset','dataset_revision','dataset_file','dataset_sha256']})
    if any(plan.get(key) != value for key, value in expected.items()):
        raise ValueError('Plan differs from the frozen DEV-004 settings')
    for name, digest in plan['source_sha256'].items():
        if name not in ['suffix_recovery.py','fixed8.py','smoke_fixed8.py'] or sha256(ROOT/name) != digest:
            raise ValueError('Collection source differs from its frozen hash')
    if set(plan['source_sha256']) != {'suffix_recovery.py','fixed8.py','smoke_fixed8.py'}:
        raise ValueError('Incomplete collection source identities')
    prior_ids, prior_problems = exclusions()
    if set(plan['excluded_ids']) != prior_ids or not prior_problems <= set(plan['excluded_normalized_problems']):
        raise ValueError('Exclusion manifest does not cover all prior assignments')
    ids, problems, levels = set(), set(), Counter()
    for row in plan['prompts']:
        pid, key = row['prompt_id'], normalized(row['problem'])
        if (pid in prior_ids or key in set(plan['excluded_normalized_problems']) or pid in ids or key in problems
                or not row.get('gold_answer') or not row.get('problem')):
            raise ValueError('Duplicate, prior or invalid development question')
        ids.add(pid); problems.add(key); levels[row['level']] += 1
    if len(ids) != 20 or levels != {f'Level {i}':4 for i in range(1,6)}:
        raise ValueError('Need exactly four fresh questions at every level')


def paired_views(token_ids, decode, eos_ids):
    """EOS is charged and makes the short view complete even at exactly384."""
    if (not token_ids or len(token_ids)>LONG_CAP or not eos_ids
            or any(type(t) is not int or t<0 for t in token_ids)):
        raise ValueError('Invalid generated token IDs')
    eos = next((i+1 for i,t in enumerate(token_ids) if t in eos_ids), None)
    if eos is None and len(token_ids) != LONG_CAP:
        raise ValueError('A non-EOS completion must reach its generation cap')
    full = list(token_ids[:eos] if eos is not None else token_ids)
    short = full[:SHORT_CAP]
    return ({'token_ids':short, 'generated_tokens':len(short),
             'completion':decode(short), 'truncated':not any(t in eos_ids for t in short)},
            {'token_ids':full, 'generated_tokens':len(full),
             'completion':decode(full), 'truncated':eos is None})


def _snapshot(output_dir, metrics):
    temp=output_dir/'collection.tmp'
    temp.write_text(json.dumps(metrics,indent=2,allow_nan=False)+'\n')
    temp.replace(output_dir/'collection.json')


def collect_core(plan, output_dir, generate, decode, grade, set_seed, eos_ids,
                 *, clock=perf_counter, runtime=None):
    """Injected inference boundary permits CPU accounting/EOS/failure tests."""
    check_plan(plan)
    started=clock()
    metrics=dict(status='running',version=VERSION,config_sha256=sha256(output_dir/'config.json'),
        generated_tokens=0, charged_tokens_upper_bound=0, inflight_reservation_tokens=0,
        saved_completions=0, completed_prompts=0, generation_seconds=0.0,
        max_generated_tokens=TOKEN_LIMIT, runtime=runtime or {}, eos_token_ids=list(eos_ids))
    def save():
        metrics['elapsed_seconds']=clock()-started
        metrics['charged_tokens_upper_bound']=metrics['generated_tokens']+metrics['inflight_reservation_tokens']
        _snapshot(output_dir,metrics)
    raw=output_dir/'rollouts.jsonl'
    with raw.open('x',encoding='utf-8',buffering=1) as log:
        try:
            save()
            for position,prompt in enumerate(plan['prompts']):
                if clock()-started >= WALL_SECONDS:
                    raise TimeoutError('Frozen collection wall ceiling reached')
                if metrics['generated_tokens']+GROUP_SIZE*LONG_CAP>TOKEN_LIMIT:
                    raise RuntimeError('Next batch cannot fit its worst-case reserve')
                seed=ROLLOUT_SEED+position
                set_seed(seed)
                metrics['inflight_reservation_tokens']=GROUP_SIZE*LONG_CAP
                metrics['inflight_prompt_id']=prompt['prompt_id']
                save()  # Persist the unknown-generation reserve before inference.
                begin=clock()
                completions=generate(prompt['problem'],LONG_CAP)
                metrics['generation_seconds']+=clock()-begin
                if len(completions)!=GROUP_SIZE:
                    raise ValueError('Expected exactly eight completions')
                pairs=[paired_views(list(ids),decode,eos_ids) for ids in completions]
                tokens=sum(long['generated_tokens'] for _,long in pairs)
                metrics['generated_tokens']+=tokens
                metrics['inflight_reservation_tokens']=0
                save()  # All returned generation is charged even if scoring fails.
                records=[]
                for index,(short,long) in enumerate(pairs):
                    for view in [short,long]:
                        scored=grade(view['completion'],prompt['problem'],prompt['gold_answer'],view['truncated'])
                        if scored.reward not in (0,1) or scored.status not in ['correct','incorrect','unparseable']:
                            raise ValueError('Invalid grade')
                        view.update(reward=scored.reward,verifier_status=scored.status,
                                    answer=scored.answer,answer_source=scored.source)
                    records.append(dict(prompt_id=prompt['prompt_id'],completion_index=index,seed=seed,
                        generated_tokens=long['generated_tokens'],token_ids=long['token_ids'],
                        eos_token_ids=list(eos_ids),short=short,long=long))
                log.write(''.join(json.dumps(r)+'\n' for r in records)); log.flush()
                metrics['saved_completions']+=len(records)
                metrics['completed_prompts']+=1
                save()
                print('SUFFIX_CHECKPOINT_READY',metrics['completed_prompts'],metrics['generated_tokens'],flush=True)
            metrics.update(status='passed',cache_sha256=sha256(raw))
        except BaseException as error:
            metrics.update(status='failed',error=str(error))
            raise
        finally:
            save()
    return metrics


def _collect_worker(plan_path,output_dir):
    import torch
    from transformers import GenerationConfig
    from smoke_fixed8 import load_policy
    from verifier import parse_answer
    from verifier_v2 import grade_answer

    plan=read_json(plan_path); check_plan(plan)
    if not torch.cuda.is_available():
        raise RuntimeError('DEV-004 collection requires CUDA')
    model,tokenizer=load_policy()
    eos=model.generation_config.eos_token_id
    if eos is None: eos=tokenizer.eos_token_id
    eos_ids=[eos] if isinstance(eos,int) else list(eos)
    pad=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0]
    gold={p['gold_answer']:parse_answer(p['gold_answer']) for p in plan['prompts']}
    if not all(gold.values()): raise ValueError('Unparseable manifest gold')
    @torch.no_grad()
    def generate(problem,cap):
        text='Solve the problem and put the final answer in \\boxed{}.\n\n'+f'Problem: {problem}\nSolution:'
        encoded=tokenizer(text,return_tensors='pt').to(model.device)
        config=GenerationConfig(do_sample=True,num_return_sequences=GROUP_SIZE,max_new_tokens=cap,
            eos_token_id=eos_ids,pad_token_id=pad,**SAMPLING)
        output=model.generate(**encoded,generation_config=config,
                             return_dict_in_generate=True,output_scores=False)
        return output.sequences[:,encoded.input_ids.shape[1]:].tolist()
    def grade(text,problem,answer,truncated):
        return grade_answer(text,problem,gold[answer],truncated=truncated)
    runtime=dict(gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,
                 packages={name:version(name) for name in ['torch','transformers','math-verify']})
    collect_core(plan,output_dir,generate,
        lambda ids:tokenizer.decode(ids,skip_special_tokens=True),grade,torch.manual_seed,eos_ids,runtime=runtime)


def collect_supervised(plan_path,output_dir):
    """A parent timeout kills blocked inference, preserving prior snapshots."""
    plan=read_json(plan_path); check_plan(plan)
    if plan_path.resolve() != (output_dir/'config.json').resolve():
        raise ValueError('Collect the exact prepared config in its own run directory')
    if (output_dir/'rollouts.jsonl').exists() or (output_dir/'collection.json').exists():
        raise FileExistsError('Automatic resume/overwrite is disabled; preserve this run and prepare a new protocol')
    preparation=read_json(output_dir/'preparation.json')
    if preparation['config_sha256']!=sha256(plan_path):
        raise ValueError('Prepared manifest was changed')
    started=perf_counter()
    command=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'_worker',
             '--plan',str(plan_path.resolve()),'--output-dir',str(output_dir.resolve())]
    status=0; failure=None
    with (output_dir/'collection-console.txt').open('x') as console:
        process=subprocess.Popen(command,stdout=console,stderr=subprocess.STDOUT)
        try:
            status=process.wait(timeout=WALL_SECONDS)
            if status: failure=f'Collection worker exited with status {status}'
        except subprocess.TimeoutExpired:
            process.kill(); process.wait(); status=124
            failure='Frozen 3600-second supervisor wall limit reached; worker killed'
    metrics=read_json(output_dir/'collection.json') if (output_dir/'collection.json').exists() else dict(
        generated_tokens=0,inflight_reservation_tokens=0,saved_completions=0,completed_prompts=0)
    if not failure:
        try:
            load_pairs(output_dir)
        except (ValueError,KeyError,FileNotFoundError) as error:
            failure=f'Worker output validation failed: {error}'
            status=1
    metrics['supervisor_elapsed_seconds']=perf_counter()-started
    if failure:
        metrics.update(status='failed',supervisor_error=failure)
        metrics['charged_tokens_upper_bound']=metrics['generated_tokens']+metrics.get('inflight_reservation_tokens',0)
    _snapshot(output_dir,metrics)
    backup=output_dir.with_name(output_dir.name+'.zip')
    with zipfile.ZipFile(backup,'x',zipfile.ZIP_DEFLATED) as archive:
        for path in output_dir.rglob('*'):
            if path.is_file(): archive.write(path,str(path.relative_to(output_dir.parent)))
    print('SUFFIX_COLLECTION_FINISHED',json.dumps(metrics),flush=True)
    print('Backup:',backup,flush=True)
    if status: raise RuntimeError(failure)
    return metrics


def mixed(views):
    return len({v['reward'] for v in views})==2


def simulate_policy(prefix,reveal,kind,*,budget=EXTRA_BUDGET):
    """Only observed short-prefix states select actions; reveal follows reserve."""
    if kind not in ['extend','restart'] or len(prefix)!=4 or type(budget) is not int or budget<0:
        raise ValueError('Invalid policy/prefix')
    current=deepcopy(prefix); actions=[]; spent=0
    if mixed(current):
        return dict(actions=[],extra_tokens=0,unused_tokens=budget,mixed=True,stop_reason='initially_mixed',
                    verified_correct=sum(v['reward'] for v in current),
                    parsed_contrast=any(v['verifier_status']=='incorrect' for v in current))
    indices=[i for i,v in enumerate(prefix) if v['truncated']] if kind=='extend' else list(range(4,8))
    reserve=LONG_CAP-SHORT_CAP if kind=='extend' else SHORT_CAP
    stop='no_eligible_suffixes' if not indices else 'maximum_actions'
    for index in indices:
        if spent+reserve>budget:
            stop='reservation'; break
        # The callback is the sole access to hidden long/restart outcomes.
        view=deepcopy(reveal(index))
        cost=view['generated_tokens']-prefix[index]['generated_tokens'] if kind=='extend' else view['generated_tokens']
        if not 1<=cost<=reserve:
            raise ValueError('Revealed action exceeds its reserve')
        before=spent; spent+=cost
        actions.append(dict(index=index,reserved_tokens=reserve,tokens_before=before,
                            generated_tokens=cost,tokens_after=spent,
                            before_reward=prefix[index]['reward'] if kind=='extend' else None,
                            after_reward=view['reward']))
        if kind=='extend': current[index]=view
        else: current.append(view)
        if mixed(current): stop='mixed'; break
    return dict(actions=actions,extra_tokens=spent,unused_tokens=budget-spent,
                mixed=mixed(current),stop_reason=stop,
                verified_correct=sum(v['reward'] for v in current),
                parsed_contrast=mixed(current) and any(v['verifier_status']=='incorrect' for v in current))


def load_pairs(directory):
    plan=read_json(directory/'config.json'); check_plan(plan)
    collection=read_json(directory/'collection.json')
    raw=directory/'rollouts.jsonl'
    if collection.get('status')!='passed' or collection.get('cache_sha256')!=sha256(raw):
        raise ValueError('Analysis requires a complete successful, hash-validated collection')
    if collection['config_sha256']!=sha256(directory/'config.json'):
        raise ValueError('Collection/config identity mismatch')
    rows=[json.loads(line) for line in raw.read_text().splitlines()]
    expected=[(p['prompt_id'],i) for p in plan['prompts'] for i in range(GROUP_SIZE)]
    if [(r['prompt_id'],r['completion_index']) for r in rows]!=expected:
        raise ValueError('Incomplete, duplicate or reordered paired rows')
    positions={p['prompt_id']:position for position,p in enumerate(plan['prompts'])}
    for row in rows:
        ids=row['long']['token_ids']; eos_ids=row['eos_token_ids']
        first_eos=next((i for i,t in enumerate(ids) if t in eos_ids),None)
        if (not ids or not eos_ids or len(ids)>LONG_CAP
                or any(type(t) is not int or t<0 for t in ids)
                or (first_eos is not None and first_eos!=len(ids)-1)
                or (first_eos is None and len(ids)!=LONG_CAP)
                or row['seed']!=ROLLOUT_SEED+positions[row['prompt_id']]
                or row['token_ids']!=ids or row['generated_tokens']!=len(ids)):
            raise ValueError('Long-token accounting mismatch')
        for name,cap in [('short',SHORT_CAP),('long',LONG_CAP)]:
            view=row[name]
            if (view['token_ids']!=ids[:cap] or view['generated_tokens']!=len(view['token_ids'])
                    or type(view['reward']) is not int or view['reward'] not in [0,1]
                    or view['verifier_status'] not in ['correct','incorrect','unparseable']
                    or view['reward']!=(view['verifier_status']=='correct')
                    or view['truncated']!=not_eos(view['token_ids'],eos_ids)):
                raise ValueError('Paired view validation failed')
    if sum(r['generated_tokens'] for r in rows)!=collection['generated_tokens']:
        raise ValueError('Collection token total does not reconcile')
    return plan,rows,collection


def not_eos(ids,eos_ids):
    return not any(token in eos_ids for token in ids)


def efficacy_gate(eligible,comparable,plan):
    """Directional development gates; an unreviewed scorer cannot authorize advancement.

    Inputs contain initially all-fail, truncated-probe questions only. Recovery
    means acquiring at least one credited correct answer under the frozen
    verifier; an all-correct group losing correctness never counts. Rates use
    additional actual tokens, excluding common probes. Independent correctness
    adjudication is still required before advancement.
    """
    def counts(stats,arm):
        group=stats[arm]
        n,t=group['correct_answer_recovery_groups'],group['extra_tokens']
        if (type(n) is not int or type(t) is not int or not 0<=n<=stats['questions']
                or t<0 or (n>0 and t==0)):
            raise ValueError('Invalid recovery counts or token debit')
        return n,t
    if comparable['questions']>eligible['questions']:
        raise ValueError('Spend-comparable set is not an eligible subset')
    ec,et=counts(comparable,'extend'); rc,rt=counts(comparable,'restart')
    all_ec,all_et=counts(eligible,'extend'); all_rc,all_rt=counts(eligible,'restart')
    margin=Fraction(str(plan['min_relative_recovery_yield_gain']))
    tolerance=Fraction(str(plan['max_all_eligible_yield_loss']))
    def rate(n,t): return 1000*n/t if t else None
    # Cross-multiply rational margins, avoiding rounded displayed-rate gates.
    comparable_gain=(ec>=plan['min_extra_recovery_groups'] if rc==0 else
                     et>0 and ec*rt>=(1+margin)*rc*et)
    all_preserved=(all_rc==0 or
                   (all_et>0 and all_ec*all_rt>=(1-tolerance)*all_rc*all_et))
    checks=dict(
        all_fail_eligible_support=eligible['questions']>=plan['min_eligible_all_fail_questions'],
        all_fail_comparable_support=comparable['questions']>=plan['min_spend_comparable_all_fail_questions'],
        additional_recovered_groups=ec-rc>=plan['min_extra_recovery_groups'],
        comparable_relative_yield=comparable_gain,
        all_eligible_yield_preserved=all_preserved,
    )
    directional_pass=all(checks.values())
    if not checks['all_fail_eligible_support']:
        decision='inconclusive_too_few_eligible_all_fail_questions'
    elif not checks['all_fail_comparable_support']:
        decision='inconclusive_too_few_spend_comparable_all_fail_questions'
    elif directional_pass:
        decision='hold_for_scorer_audit'
    else:
        decision='stop_fixed_extension_rule'
    return dict(decision=decision,checks=checks,directional_development_gate_passed=directional_pass,
        primary_population='initially_all_fail_uniform_truncated_questions',
        primary_metric='correct_answer_recovery_groups_per_1000_additional_actual_tokens_on_spend_comparable_questions',
        comparable_recovery=dict(extend_groups=ec,restart_groups=rc,group_difference=ec-rc,
            extend_extra_tokens=et,restart_extra_tokens=rt,
            extend_yield_per_1000=rate(ec,et),restart_yield_per_1000=rate(rc,rt)),
        all_eligible_recovery=dict(extend_groups=all_ec,restart_groups=all_rc,
            extend_extra_tokens=all_et,restart_extra_tokens=all_rt,
            extend_yield_per_1000=rate(all_ec,all_et),restart_yield_per_1000=rate(all_rc,all_rt)),
        scorer_audit_status='not_assessed',advancement_requires_scorer_audit=True,
        interpretation='Directional development evidence only; no significance or GRPO learning-gain claim.')


def analyze(directory):
    plan,rows,collection=load_pairs(directory)
    counters=Counter(completions=len(rows),short_correct=0,long_correct=0,
                     short_truncated=0,long_truncated=0,new_correct=0,lost_correct=0,new_parseable=0)
    questions=[]
    for row in rows:
        short,long=row['short'],row['long']
        counters['short_correct']+=short['reward']; counters['long_correct']+=long['reward']
        counters['short_truncated']+=short['truncated']; counters['long_truncated']+=long['truncated']
        counters['new_correct']+=short['reward']==0 and long['reward']==1
        counters['lost_correct']+=short['reward']==1 and long['reward']==0
        counters['new_parseable']+=short['verifier_status']=='unparseable' and long['verifier_status']!='unparseable'
    for position,prompt in enumerate(plan['prompts']):
        pairs=rows[position*GROUP_SIZE:(position+1)*GROUP_SIZE]
        prefix=[r['short'] for r in pairs[:4]]
        eligible=not mixed(prefix) and any(v['truncated'] for v in prefix)
        common_tokens=sum(v['generated_tokens'] for v in prefix)
        extension=simulate_policy(prefix,lambda i:pairs[i]['long'],'extend')
        restart=simulate_policy(prefix,lambda i:pairs[i]['short'],'restart')
        questions.append(dict(prompt_id=prompt['prompt_id'],level=prompt['level'],
            eligible_uniform_truncated=eligible,initial_correct=sum(v['reward'] for v in prefix),
            common_probe_tokens=common_tokens,extension=extension,restart=restart,
            actual_extra_token_gap=extension['extra_tokens']-restart['extra_tokens'],
            spend_comparable=abs(extension['extra_tokens']-restart['extra_tokens'])<=SHORT_CAP))
    eligible=[q for q in questions if q['eligible_uniform_truncated']]
    def summary(items):
        output=dict(questions=len(items),spend_comparable=sum(q['spend_comparable'] for q in items))
        for arm,key in [('extend','extension'),('restart','restart')]:
            common=sum(q['common_probe_tokens'] for q in items)
            extra=sum(q[key]['extra_tokens'] for q in items)
            groups=sum(q[key]['mixed'] for q in items)
            new_mixed=sum(q['initial_correct'] in [0,4] and q[key]['mixed'] for q in items)
            recovered=sum(q['initial_correct']==0 and q[key]['verified_correct']>0 for q in items)
            output[arm]=dict(common_probe_tokens=common,extra_tokens=extra,total_tokens=common+extra,
                mixed_groups=groups,mixed_groups_per_1000_tokens=1000*groups/(common+extra) if common+extra else None,
                new_mixed_groups=new_mixed,
                new_mixed_groups_per_1000_extra_tokens=1000*new_mixed/extra if extra else None,
                correct_answer_recovery_groups=recovered,
                correct_answer_recovery_groups_per_1000_extra_tokens=1000*recovered/extra if extra else None,
                all_correct_groups_became_mixed=sum(q['initial_correct']==4 and q[key]['mixed'] for q in items),
                correct_to_incorrect_extension_actions=sum(a['before_reward']==1 and a['after_reward']==0
                    for q in items for a in q[key]['actions']),
                parsed_contrast_groups=sum(q[key].get('parsed_contrast',False) for q in items),
                actions=sum(len(q[key]['actions']) for q in items),
                unused_extra_ceiling=sum(q[key]['unused_tokens'] for q in items))
        return output
    eligible_summary=summary(eligible)
    comparable_summary=summary([q for q in eligible if q['spend_comparable']])
    strata={}
    for label,initial in [('all_fail',0),('all_correct',4)]:
        subset=[q for q in eligible if q['initial_correct']==initial]
        strata[label]=dict(eligible=summary(subset),
            comparable_eligible=summary([q for q in subset if q['spend_comparable']]))
    gate=efficacy_gate(strata['all_fail']['eligible'],strata['all_fail']['comparable_eligible'],plan)
    result=dict(version=VERSION,scope='paired_fixed_policy_development_diagnostic',
        config_sha256=sha256(directory/'config.json'),cache_sha256=collection['cache_sha256'],
        actual_collection_tokens=collection['generated_tokens'],optimizer_updates=0,
        paired_outcomes=dict(counters),overall=summary(questions),eligible=eligible_summary,
        comparable_eligible=comparable_summary,questions=questions,strata=strata,gate=gate,
        support_status=('sufficient_for_descriptive_measurement' if gate['checks']['all_fail_eligible_support']
                        and gate['checks']['all_fail_comparable_support'] else gate['decision']),
        caveats=plan['caveats']+['Same additional ceiling does not imply equal actual spend.',
            'Eligibility and action order use only the common observed short prefix.',
            'Full-suffix outcomes are not used to choose extension indices.',
            'The current scorer has known failures; audit paired answer changes before choosing a new rule.'])
    write_new(directory/'analysis.json',result)
    print(json.dumps({k:result[k] for k in ['paired_outcomes','overall','eligible','comparable_eligible','strata','support_status','gate']},indent=2))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','collect','analyze','_worker'])
    parser.add_argument('--source',type=Path,help='Pinned Algebra training parquet, preparation only')
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='prepare':
        if args.source is None: parser.error('prepare requires --source')
        prepare(args.source,args.output_dir)
    elif args.command=='analyze': analyze(args.output_dir)
    else:
        path=args.plan or args.output_dir/'config.json'
        if args.command=='collect': collect_supervised(path,args.output_dir)
        else: _collect_worker(path,args.output_dir)


if __name__=='__main__':
    main()
