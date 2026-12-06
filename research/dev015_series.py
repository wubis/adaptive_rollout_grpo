"""Run the registered arm order with bounded subprocesses and checkpoint preservation."""
import argparse
import json
from pathlib import Path
import os
import subprocess
import sys
from time import time
from learning_controls import save
from research.run_dev015 import SPEC, read
from research.dev015_archives import archive_boundary


def run(data,root):
    spec=read(SPEC)
    root.mkdir(parents=True,exist_ok=True)
    deadline=root/'deadline.json'
    if not deadline.exists(): save(deadline,{'unix':time()+spec['max_series_seconds']})
    end=read(deadline)['unix']
    failures=[]
    for seed,arms in zip(spec['seeds'],spec['orders'],strict=True):
        for arm in arms:
            name=f'{seed}-{arm}';destination=root/name
            if (root/'archives'/f'{name}-{spec["targets"][-1]}.receipt.json').exists(): continue
            if (root/(name+'.failure.json')).exists(): failures.append(name);continue
            remaining=int(end-time())
            if remaining<=0: break
            args=[sys.executable,'-u','-B','-m','research.run_dev015',str(data),str(seed),arm,str(destination)]
            if destination.exists(): args.append('--resume')
            try:
                elapsed=read(destination/'summary.json')['seconds'] if (destination/'summary.json').exists() else 0
                with (root/(name+'.log')).open('a') as log:
                    subprocess.run(args,check=True,timeout=max(1,min(remaining,spec['max_seconds_per_arm']-elapsed)),
                                   stdout=log,stderr=subprocess.STDOUT)
            except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
                failures.append(name)
                msg=dict(error=str(exc),name=name,ended=time())
                save(root/(name+'.failure.json'),msg)
                if (destination/'progress.json').exists():
                    archive_boundary(destination,root/'archives',name+'-incomplete')
                # A systemic issue across two arms ends spending pending diagnosis.
                if len(failures)>=2: break
        if time() >= end or len(failures)>=2: break
    expected=len(spec['arms'])*len(spec['seeds'])
    complete=len(list((root/'archives').glob(f'*-{spec["targets"][-1]}.receipt.json')))
    save(root/'series.json',dict(complete=complete,expected=expected,failures=failures,finished=time()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('root',type=Path);a=p.parse_args()
    run(a.data,a.root)
