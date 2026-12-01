"""Atomic trainable-weight, optimizer, RNG and logical-state checkpoints."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import shutil
import tempfile
import zipfile

import torch


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cpu_copy(value):
    if isinstance(value,torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value,dict):
        return {k:cpu_copy(v) for k,v in value.items()}
    if isinstance(value,list):
        return [cpu_copy(v) for v in value]
    if isinstance(value,tuple):
        return tuple(cpu_copy(v) for v in value)
    return deepcopy(value)


def layout(model):
    return [(name,list(p.shape),str(p.dtype),p.requires_grad) for name,p in model.named_parameters()]


def save_checkpoint(destination, model, optimizer, state, identities, rollout_path):
    destination=Path(destination)
    if destination.exists():
        raise FileExistsError('A checkpoint cannot overwrite an earlier checkpoint')
    if state['ledger']['pending'] is not None:
        raise ValueError('Cannot checkpoint an outstanding generation reservation')
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=Path(tempfile.mkdtemp(prefix=destination.name+'.pending-',dir=destination.parent))
    try:
        weights={n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
        rng=dict(torch_cpu=torch.get_rng_state(),python=random.getstate(),
                 torch_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
        torch.save(weights,temporary/'weights.pt')
        torch.save(cpu_copy(optimizer.state_dict()),temporary/'optimizer.pt')
        torch.save(cpu_copy(rng),temporary/'rng.pt')
        (temporary/'state.json').write_text(json.dumps(state,indent=2,allow_nan=False)+'\n')
        manifest=dict(format='trainable-checkpoint-v1',step=state['step'],identities=identities,
            parameter_layout=layout(model),torch_version=str(torch.__version__),
            rollout_sha256=digest(rollout_path),
            files={name:digest(temporary/name) for name in ('weights.pt','optimizer.pt','rng.pt','state.json')})
        (temporary/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        temporary.rename(destination)
    except BaseException:
        # Only the incomplete temporary checkpoint created by this call is removed.
        shutil.rmtree(temporary)
        raise
    return digest(destination/'manifest.json')


def load_checkpoint(source, model, optimizer, identities, *, restore_rng=True):
    source=Path(source)
    manifest=json.loads((source/'manifest.json').read_text())
    if manifest.get('format')!='trainable-checkpoint-v1' or manifest['identities']!=identities:
        raise ValueError('Checkpoint configuration/source identity mismatch')
    if restore_rng and manifest['torch_version']!=str(torch.__version__):
        raise ValueError('Exact continuation requires the same PyTorch version')
    if manifest['parameter_layout']!=json.loads(json.dumps(layout(model))):
        raise ValueError('Checkpoint parameter layout differs from the loaded model')
    expected={'weights.pt','optimizer.pt','rng.pt','state.json'}
    if set(manifest['files'])!=expected or any(digest(source/name)!=h for name,h in manifest['files'].items()):
        raise ValueError('Checkpoint file identity mismatch')
    weights=torch.load(source/'weights.pt',map_location='cpu',weights_only=True)
    trainable={n:p for n,p in model.named_parameters() if p.requires_grad}
    if set(weights)!=set(trainable):
        raise ValueError('Checkpoint trainable parameter set mismatch')
    with torch.no_grad():
        for name,p in trainable.items():
            if list(weights[name].shape)!=list(p.shape) or weights[name].dtype!=p.dtype:
                raise ValueError('Checkpoint tensor metadata mismatch')
            p.copy_(weights[name])
    optimizer.load_state_dict(torch.load(source/'optimizer.pt',map_location='cpu',weights_only=True))
    rng=torch.load(source/'rng.pt',map_location='cpu',weights_only=True)
    if restore_rng:
        if rng['torch_cuda'] and (not torch.cuda.is_available() or len(rng['torch_cuda'])!=torch.cuda.device_count()):
            raise ValueError('Checkpoint CUDA RNG topology differs')
        torch.set_rng_state(rng['torch_cpu'])
        random.setstate(rng['python'])
        if rng['torch_cuda']:
            torch.cuda.set_rng_state_all(rng['torch_cuda'])
    return json.loads((source/'state.json').read_text()),manifest


def require_clean_resume(checkpoint_state, live_state, ledger, rollout_path, manifest):
    if live_state.get('status')!='paused':
        raise ValueError('Only an explicitly paused checkpoint boundary can resume')
    keys=('step','cursor','updates','evaluations')
    if any(checkpoint_state[k]!=live_state[k] for k in keys):
        raise ValueError('Run progress advanced beyond the checkpoint')
    if ledger!=checkpoint_state['ledger'] or ledger['pending'] is not None:
        raise ValueError('Token ledger advanced or has an unresolved reservation; no refund/resume')
    if digest(rollout_path)!=manifest['rollout_sha256']:
        raise ValueError('Response log changed since the checkpoint')
    return max(checkpoint_state['elapsed_seconds'],live_state['elapsed_seconds'])


def export_snapshot(checkpoint,run_output,destination):
    """Publish one atomic, independently hashable checkpoint and response prefix."""
    checkpoint=Path(checkpoint);run_output=Path(run_output);destination=Path(destination)
    if destination.exists():raise FileExistsError('A recovery snapshot cannot be overwritten')
    manifest=json.loads((checkpoint/'manifest.json').read_text())
    if digest(run_output/'rollouts.jsonl')!=manifest['rollout_sha256']:
        raise ValueError('Response prefix advanced before snapshot publication')
    temporary=destination.with_suffix(destination.suffix+'.pending')
    with zipfile.ZipFile(temporary,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for name in ('manifest.json','weights.pt','optimizer.pt','rng.pt','state.json'):
            archive.write(checkpoint/name,Path('checkpoints')/checkpoint.name/name)
        for name in ('state.json','ledger.json','rollouts.jsonl'):
            archive.write(run_output/name,name)
    temporary.rename(destination)
    receipt=destination.with_suffix(destination.suffix+'.sha256')
    receipt.write_text(digest(destination)+'\n')
    return digest(destination)
