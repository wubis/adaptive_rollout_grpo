"""The replication may vary registered seeds, not support or the learner."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import replicate_fixed8 as r


class SeedReplicationTests(unittest.TestCase):
    def test_only_registered_seed_fields_change(self):
        base = dict(experiment='DEV-011',version='old',training=[{'prompt_id':'a'}],
                    validation=[{'prompt_id':'b'}],warmup=dict(initialization_seed=83,
                    rollout_seed=3109,group_size=8,optimizer_updates_target=20))
        prior = deepcopy(base)
        protocol = json.loads(r.PROTOCOL.read_text())
        for run in protocol['new_runs']:
            actual = r.configuration(base,run['run_id'],protocol)
            expected = deepcopy(base)
            expected.update(experiment='DEV-012',version=protocol['version'])
            expected['warmup'].update({k:run[k] for k in ('initialization_seed','rollout_seed')})
            self.assertEqual(actual,expected)
        self.assertEqual(base,prior)
        with self.assertRaises(ValueError):r.configuration(base,'best-seed',protocol)

    def test_package_includes_untracked_runner_and_rejects_drift(self):
        # Tiny sealed fixture tests the package boundary without private raw data.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'artifacts').mkdir();(root/'research').mkdir()
            base = root/'artifacts/base.json';base.write_text(json.dumps(dict(warmup={})))
            stress = root/'artifacts/stress.json';stress.write_text('{}')
            for name in ('runner.py','research/manifest.json','verifier_v2.py'):
                (root/name).write_text('{}')
            protocol = dict(new_runs=[dict(run_id='seed-97',initialization_seed=97,rollout_seed=3467)],
                version='v1',base_config_sha256=r.sha(base),
                base_manifest_sha256=r.sha(root/'research/manifest.json'),
                scorer_sha256=r.sha(root/'verifier_v2.py'))
            p = root/'research/protocol.json';p.write_text(json.dumps(protocol))
            with (patch.object(r,'ROOT',root),patch.object(r,'PROTOCOL',p),
                  patch.object(r,'SOURCES',('runner.py','research/protocol.json')),
                  patch.object(r.warmup,'output_path',lambda x:Path(x)),
                  patch.object(r.original,'MANIFEST',root/'research/manifest.json'),
                  patch.object(r.original,'validate_config',lambda x:r.warmup.read(x))):
                out = root/'artifacts/package';r.prepare(base,stress,out)
                with zipfile.ZipFile(out/'execution-package.zip') as z:
                    self.assertIn('runner.py',z.namelist())
                    self.assertIn('plan/seed-97.json',z.namelist())
                    manifest = json.loads(z.read('source-manifest.json'))
                    self.assertEqual(set(z.namelist()),set(manifest)|{'source-manifest.json'})
                r.checked(out,'seed-97')
                config = json.loads((out/'seed-97.json').read_text())
                config['warmup']['rollout_seed'] = 1
                (out/'seed-97.json').write_text(json.dumps(config))
                with self.assertRaises(ValueError):r.checked(out,'seed-97')


if __name__ == '__main__':unittest.main()
