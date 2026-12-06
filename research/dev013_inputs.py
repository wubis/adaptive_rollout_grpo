"""Identity and split checks shared by the DEV-013 development instruments."""
import hashlib
import json
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'research/dev013_protocol.json'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(cache_path):
    spec = json.loads(PROTOCOL.read_text())
    config = ROOT / 'calibration_study.json'
    for path, expected in [(cache_path, spec['cache_sha256']), (config, spec['config_sha256']),
                           (ROOT / 'verifier_v2.py', spec['scorer_sha256'])]:
        if digest(path) != expected:
            raise ValueError(f'Unexpected input bytes for {path}')
    prompts = {p['prompt_id']: p for p in json.loads(config.read_text())['calibration']}
    groups = {pid: [] for pid in prompts}
    for line in Path(cache_path).read_text().splitlines():
        row = json.loads(line)
        group = groups[row['prompt_id']]
        if (row['completion_index'] != len(group) or row['reward'] not in (0, 1)
                or not 0 < len(row['token_ids']) == row['generated_tokens'] <= spec['max_answer_tokens']):
            raise ValueError('Invalid cached response or ordering')
        group.append(row)
    ids = sorted(groups)
    Random(spec['split_seed']).shuffle(ids)
    a = spec['fitting_prompts']
    b = a + spec['reference_prompts']
    if len(ids) != b + spec['decision_prompts'] or any(len(rows) != 16 for rows in groups.values()):
        raise ValueError('Incomplete 60 by 16 cache')
    return spec, prompts, groups, (ids[:a], ids[a:b], ids[b:])
