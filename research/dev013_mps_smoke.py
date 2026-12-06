"""One local fixed-eight systems smoke, separate from the zero-generation DEV-013 endpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import time

os.environ.setdefault('USE_TF', '0')
ROOT = Path(__file__).resolve().parents[1]
PROFILE = dict(model='Qwen/Qwen2.5-0.5B', revision='060db6499f32faf8b98477b0a26969ef7d8b9987',
               weights_sha256='88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342',
               weight_dtype='float16', adapter_dtype='float32', attention='eager', seed=7103,
               questions=['math-algebra-train-3','math-algebra-train-5'], group_size=8,
               cap=128, microbatch=2, token_limit=2048, max_updates=1, worker_seconds=600)


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run(model_dir, output, precision):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    from fixed8 import group_advantages
    from learning_controls import collected, identity, init_metrics, save
    from memory_checkpointing import enable, update
    from smoke_fixed8 import load_fixture, make_optimizer
    from training_checkpoint import load_checkpoint, save_checkpoint
    from verifier import parse_answer
    from verifier_v2 import grade_answer

    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    logs = output/'rollouts.jsonl'
    ledger = dict(path=str(output/'ledger.json'),limit=PROFILE['token_limit'],generated_tokens=0,input_tokens=0,pending=None)
    profile = dict(PROFILE, weight_dtype=precision)
    report = dict(status='failed', profile=profile, torch=str(torch.__version__), evaluation_tokens=0,
                  group_successes=[], metrics=init_metrics(), estimator_seconds=0, finished_updates=0)
    samples = []
    stop = threading.Event()
    def monitor():
        while not stop.wait(.1):
            samples.append((torch.mps.current_allocated_memory(), torch.mps.driver_allocated_memory()))
    watcher = threading.Thread(target=monitor,daemon=True)
    try:
        if not torch.backends.mps.is_available():
            raise RuntimeError('Apple Metal device unavailable')
        if file_hash(model_dir/'model.safetensors') != PROFILE['weights_sha256']:
            raise ValueError('Pinned checkpoint weights differ')
        source_paths = ['research/dev013_mps_smoke.py','fixed8.py','learning_controls.py','smoke_fixed8.py',
                        'memory_checkpointing.py','training_checkpoint.py','verifier.py','verifier_v2.py',
                        'validation_smoke.jsonl']
        report['source_sha256'] = {name:file_hash(ROOT/name) for name in source_paths}
        report['config_sha256'] = {p.name:file_hash(p) for p in sorted(model_dir.glob('*.json'))}
        save(output/'summary.json', report)
        random.seed(PROFILE['seed']); torch.manual_seed(PROFILE['seed']); torch.mps.manual_seed(PROFILE['seed'])
        tokenizer = AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
        base = AutoModelForCausalLM.from_pretrained(model_dir,dtype=getattr(torch,precision),device_map={'':'mps'},
                                                    attn_implementation='eager',local_files_only=True)
        model = get_peft_model(base,LoraConfig(task_type='CAUSAL_LM',r=8,lora_alpha=16,lora_dropout=0,
                                              target_modules=['q_proj','v_proj'],bias='none')).eval()
        if any(p.dtype != torch.float32 for p in model.parameters() if p.requires_grad):
            raise ValueError('FP32 trainable adapters required')
        enable(model)
        optimizer = make_optimizer(model)
        before = identity(model)
        watcher.start()
        groups = []
        fixture = {p['prompt_id']:p for p in load_fixture(ROOT/'validation_smoke.jsonl')}
        gpu_start = time.monotonic()
        with logs.open('x',buffering=1) as log:
            for pid in PROFILE['questions']:
                row = fixture[pid]
                prompt, answers, _ = collected(model,tokenizer,row['problem'],8,PROFILE['cap'],ledger,
                                                phase='training',microbatch=PROFILE['microbatch'])
                rewards = []
                for i, ans in enumerate(answers):
                    grade = grade_answer(ans.text,row['problem'],parse_answer(row['gold_answer']),truncated=ans.truncated)
                    rewards.append(grade.reward)
                    log.write(json.dumps(dict(prompt_id=pid,completion_index=i,completion=ans.text,
                              token_ids=ans.ids.tolist(),reward=grade.reward,status=grade.status,
                              old_logps=ans.old_logps.tolist(),truncated=ans.truncated))+'\n')
                groups.append((prompt,answers,group_advantages(rewards)))
                report['group_successes'].append(sum(rewards))
                report['metrics']['mixed_groups'] += len(set(rewards)) == 2
                save(output/'summary.json',report)
        torch.mps.synchronize()
        report['collection_wall_seconds'] = time.monotonic()-gpu_start
        report['metrics'].update(generated_tokens=ledger['generated_tokens'], input_tokens=ledger['input_tokens'])
        update(model,groups,report['metrics'],optimizer)
        torch.mps.synchronize()
        report['finished_updates'] = 1
        report['adapter_changed'] = before != identity(model)
        state = dict(step=1,ledger={k:v for k,v in ledger.items() if k!='path'})
        torch.save(torch.mps.get_rng_state(),output/'mps-rng.pt')
        identities = dict(source=report['source_sha256'],profile=profile,mps_rng=file_hash(output/'mps-rng.pt'))
        report['checkpoint_sha256'] = save_checkpoint(output/'checkpoint',model,optimizer,state,identities,logs)
        after = identity(model)
        restored, _ = load_checkpoint(output/'checkpoint',model,optimizer,identities,restore_rng=False)
        if state != restored or identity(model) != after:
            raise ValueError('Terminal checkpoint failed round-trip verification')
        report['checkpoint_verified'] = True
        report['status'] = 'passed'
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        stop.set()
        if watcher.is_alive():
            watcher.join()
        report.update(ledger={k:v for k,v in ledger.items() if k!='path'},
                      elapsed_seconds=time.monotonic()-started, sampled_peak_active_bytes=max((s[0] for s in samples),default=0),
                      sampled_peak_driver_bytes=max((s[1] for s in samples),default=0))
        save(output/'summary.json',report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model_dir',type=Path); parser.add_argument('output',type=Path)
    parser.add_argument('--precision', choices=['float16','float32'],default='float16')
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run(args.model_dir,args.output,args.precision)
    else:
        subprocess.run([sys.executable,'-m','research.dev013_mps_smoke',str(args.model_dir),str(args.output),'--precision',args.precision,'--worker'],
                       check=True,timeout=PROFILE['worker_seconds'])
