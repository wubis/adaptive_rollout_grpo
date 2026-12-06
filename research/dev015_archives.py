"""Write private, self-contained checkpoint archives at evaluation boundaries."""
from pathlib import Path
import zipfile
from learning_controls import sha, save


def archive_boundary(output, directory, name):
    import json
    output, directory=Path(output), Path(directory)
    directory.mkdir(exist_ok=True,parents=True)
    destination=directory/(name+'.zip')
    progress=json.loads((output/'progress.json').read_text())
    checkpoint=output/progress['checkpoint']
    if sha(checkpoint/'manifest.json')!=progress['sha256']:
        raise ValueError('Invalid latest checkpoint')
    members=[output/k for k in ('progress.json','summary.json','ledger.json','draws.jsonl')]
    members += list(checkpoint.iterdir())
    members += [p for p in output.glob('step-*/manifest.json') if p.parent!=checkpoint]
    tmp=destination.with_suffix('.partial')
    if destination.exists(): raise FileExistsError(destination)
    with zipfile.ZipFile(tmp,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in members:z.write(p,p.relative_to(output))
    tmp.replace(destination)
    save(directory/(name+'.receipt.json'),dict(name=destination.name,sha256=sha(destination),
         bytes=destination.stat().st_size,step=progress['step'],train_tokens=progress['train_tokens']))
