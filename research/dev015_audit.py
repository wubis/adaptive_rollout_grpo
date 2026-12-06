"""Produce the locked, stratified random evaluation audit from reconciled local archives."""
import argparse
import json
from pathlib import Path
from random import Random
import zipfile

from research import audit_learning_scores as review
from research.run_dev015 import read,SPEC


def prepare(downloads, verified, population, output):
    output=review.artifact(output);output.mkdir(parents=True,exist_ok=False)
    spec=read(SPEC);questions={r['prompt_id']:r for r in read(population)['evaluation']}
    views={};cell_counts={};total=0
    for seed in spec['seeds']:
        for arm in spec['arms']:
            for target in [0,*spec['targets']]:
                name=f'{seed}-{arm}-{target}'
                archive=downloads/(name+'.zip')
                if not archive.exists():continue
                receipt=read(verified/(name+'.json'))
                if review.digest(archive)!=receipt['archive_sha256']:raise ValueError('Unverified selected archive')
                step=receipt['evaluations'][str(target)]['step']
                with zipfile.ZipFile(archive) as z:
                    rows=[r for r in map(json.loads,z.read('draws.jsonl').splitlines())
                          if r['phase']=='evaluation' and r['step']==step]
                if [r['prompt_id'] for r in rows]!=list(questions):raise ValueError('Evaluation order differs')
                sample=Random(f"{spec['audit_seed']}:{name}").sample(rows,spec['audit_responses_per_seed_arm_checkpoint'])
                cell_counts[name]=len(sample);total+=len(rows)
                for row in sample:
                    key=(row['prompt_id'],row['completion'],row['truncated'])
                    view=views.setdefault(key,dict(reward=row['reward'],status=row['status'],mappings=[]))
                    if (view['reward'],view['status'])!=(row['reward'],row['status']):
                        raise ValueError('Inconsistent labels for identical review view')
                    view['mappings'].append(name)
    order=list(views); Random(spec['audit_seed']).shuffle(order)
    cases=[];keys={}
    for i,key in enumerate(order,1):
        pid,completion,truncated=key;q=questions[pid];cid=f'case-{i:03d}'
        cases.append(dict(case_id=cid,problem=q['problem'],completion=completion,truncated=truncated))
        keys[cid]=dict(prompt_id=pid,gold_answer=q['gold_answer'],recorded_reward=views[key]['reward'],
                       status=views[key]['status'],mappings=views[key]['mappings'])
    public=output/'review';sealed=output/'sealed';public.mkdir();sealed.mkdir()
    packet=public/'extraction-packet.json';form=public/'extraction-template.json';keyfile=sealed/'key.json'
    review.write_new(packet,dict(stage='extraction',cases=cases))
    review.write_new(form,review.template('extraction',review.digest(packet),cases))
    readable=public/'extraction-packet.md';readable.write_text(review.readable_packet(cases))
    instructions=public/'review-instructions.md'
    instructions.write_text(
        "# Independent extraction review\n\n"
        "Read each problem and response in extraction-packet.md. Record the last complete answer the "
        "response gives to the original problem, including its units and form. Distinguish answers to "
        "an intermediate calculation or a later question. Mark unfinished, ambiguous or missing answers "
        "using the extraction states below. Do not complete a derivation or look up a reference.\n\n"
        "Complete every row of extraction-template.json. Use complete_answer, unfinished_reasoning, "
        "no_answer or ambiguous. Use null for unfinished or missing answers and mark ambiguity uncertain. "
        "Give a brief rationale. Use a reviewer identifier, status locked and annotation origin "
        "independent_human only if the stated blinding and independence conditions hold. Return the "
        "form to the coordinator to lock it before receiving references or any scored judgments.\n"
    )
    review.bundle(output/'blind-review.zip',[packet,form,readable,instructions]);review.write_new(keyfile,keys)
    summary=dict(extraction_packet_sha256=review.digest(packet),key_sha256=review.digest(keyfile),
                 design='two uniform source views per observed seed/arm/token-checkpoint cell',
                 source_population=total, sampled_source_views=sum(cell_counts.values()),unique_cases=len(cases),
                 sampled_cells=cell_counts,independent_reviews=0)
    review.write_new(output/'summary.json',summary)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('downloads',type=Path);p.add_argument('verified',type=Path)
    p.add_argument('population',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    print(json.dumps(prepare(a.downloads,a.verified,a.population,a.output),indent=2))
