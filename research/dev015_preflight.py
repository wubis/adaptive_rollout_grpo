"""One bounded CUDA systems measurement on old fixtures only."""
import json
from pathlib import Path
from time import monotonic
import torch
from learning_controls import identity, save, sha
from research.dev015_runtime import evaluate, policy, train
from smoke_fixed8 import load_fixture
from training_checkpoint import load_checkpoint, save_checkpoint


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    started = monotonic()
    rows = [r for r in load_fixture(Path('validation_smoke.jsonl')) if r['prompt_id'] in
            ('math-algebra-train-3', 'math-algebra-train-5')]
    assert len(rows) == 2
    ledger = dict(path=str(out/'ledger.json'), limit=12288, generated_tokens=0, input_tokens=0, pending=None)
    result = dict(gpu=torch.cuda.get_device_name(), memory=torch.cuda.get_device_properties(0).total_memory,
                  torch=str(torch.__version__), status='running')
    try:
        context = policy(151)
        _, model, _, optimizer = context
        init = identity(model)
        torch.cuda.reset_peak_memory_stats()
        path = out/'draws.jsonl'
        with path.open('x', buffering=1) as log:
            result['update'] = train(context, rows, 'adaptive', 1501, 1, 384, ledger, log, out/'decision.json')
            result['eval'] = evaluate(context, rows*8, 1, 384, 16, ledger, log)
        state = dict(step=1, ledger={k:v for k,v in ledger.items() if k!='path'})
        ids = dict(protocol=sha('research/dev015_preflight.md'))
        result['checkpoint'] = save_checkpoint(out/'step-1',model,optimizer,state,ids,path)
        updated = identity(model)
        if updated == init: raise ValueError('No genuine update')
        # Perturb the adapter before exercising the checkpoint restoration path.
        with torch.no_grad(): next(p for p in model.parameters() if p.requires_grad).zero_()
        load_checkpoint(out/'step-1',model,optimizer,ids)
        if identity(model) != updated: raise ValueError('Restoration failed')
        result.update(status='complete', restored=True)
    finally:
        result.update(tokens=ledger['generated_tokens'], inputs=ledger['input_tokens'],
                      seconds=monotonic()-started, peak=torch.cuda.max_memory_allocated())
        save(out/'summary.json',result)


if __name__ == '__main__':
    run(Path('artifacts/dev015-preflight'))
