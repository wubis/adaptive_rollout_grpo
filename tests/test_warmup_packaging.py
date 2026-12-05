import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from scripts.package_warmup_fixed8 import ROOT, SOURCES, RUNTIME_SOURCES, build


class WarmupPackagingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT/'artifacts').mkdir(exist_ok=True)

    def test_explicit_package_contains_new_modules_and_no_raw_outputs(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as d:
            path=Path(d)/'source.zip'
            manifest=build(path)
            self.assertEqual(set(manifest),set(SOURCES))
            self.assertTrue({'training_checkpoint.py','warmup_fixed8.py','tests/test_warmup_fixed8.py'}<=set(manifest))
            self.assertFalse(any(n.startswith(('artifacts/','.git/')) or n.endswith(('.jsonl','.log','.pt')) for n in manifest))
            with zipfile.ZipFile(path) as archive:
                self.assertEqual(set(archive.namelist()),set(SOURCES)|{'source-manifest.json'})
                self.assertEqual(json.loads(archive.read('source-manifest.json')),manifest)
                for name,expected in manifest.items():
                    self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(),expected)
            with self.assertRaises(FileExistsError):build(path)

    def test_optional_plan_checks_source_and_config_before_packaging(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as d:
            root=Path(d);plan=root/'plan';plan.mkdir()
            raw=b'{"synthetic":true}\n';(plan/'design-config.json').write_bytes(raw)
            settings=dict(source_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in RUNTIME_SOURCES},
                          config_sha256=hashlib.sha256(raw).hexdigest(),ready_for_gpu=False)
            (plan/'execution-plan.json').write_text(json.dumps(settings))
            result=build(root/'bound.zip',plan)
            self.assertIn('plan/design-config.json',result)
            with zipfile.ZipFile(root/'bound.zip') as archive:
                self.assertFalse(json.loads(archive.read('plan/execution-plan.json'))['ready_for_gpu'])
            (plan/'design-config.json').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'differs'):build(root/'bad.zip',plan)
            self.assertFalse((root/'bad.zip').exists())


if __name__=='__main__':unittest.main()
