import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from scripts.package_dev014 import FILES, build, write_launcher
from scripts.watch_dev014 import REMOTE


class GradientPackagingTests(unittest.TestCase):
    def test_reproduction_sends_only_study_source_and_generates_valid_launcher(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);archive=root/'study.zip';launcher=root/'launch.py'
            expected=build(archive);write_launcher(launcher,expected)
            self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(),expected)
            self.assertIn(expected,launcher.read_text());compile(launcher.read_text(),str(launcher),'exec')
            compile(REMOTE,'remote-preservation','exec')
            with zipfile.ZipFile(archive) as z:
                data=json.loads(z.read('source-manifest.json'))
                self.assertEqual(set(data),set(FILES));self.assertEqual(set(z.namelist()),set(FILES)|{'source-manifest.json'})
                self.assertTrue(all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in data.items()))
                self.assertFalse(any('artifacts/' in k or k.endswith('.jsonl') for k in z.namelist()))
            with self.assertRaises(FileExistsError):build(archive)
