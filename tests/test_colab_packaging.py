"""Regression checks for portable, code-only notebook distribution."""
import ast
import base64
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts import build_batch_screen_notebook as batch
from scripts import build_colab_notebook as full


class NotebookPackagingTests(unittest.TestCase):
    def report(self, root, **extra):
        path = root / 'reference.json'
        path.write_text(json.dumps(dict(config={}, comparisons=[], summary=[], folds=[],
            input_sha256='a' * 64, **extra)))
        return path

    def test_code_only_custom_input_and_dependency_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = self.report(root, private_payload='CACHE_DATA_MUST_NOT_BE_EMBEDDED')
            destination = root / 'notebook.ipynb'
            code = batch.build(report, destination, rollouts=Path('artifacts/custom/rollouts.jsonl'),
                               runtime_root='/content/collaborator-project')
            compile(code, '<generated-cell>', 'exec')
            self.assertNotIn('CACHE_DATA_MUST_NOT_BE_EMBEDDED', destination.read_text())
            tree = ast.parse(code)
            constants = {node.targets[0].id: node.value for node in tree.body
                         if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
            payload = base64.b64decode(constants['BATCH_SOURCE'].args[0].value)
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                names = set(archive.namelist())
                self.assertTrue({'replay_feasibility.py', 'replay_strategies.py',
                    'analyze_replay_strategies.py', 'calibration_study.json'} <= names)
                self.assertFalse(any(name.endswith('rollouts.jsonl') for name in names))
                snapshot = root / 'snapshot'
                archive.extractall(snapshot)
            # Validate the real plan with only distributed files available.
            checked = subprocess.run([sys.executable, '-I', '-B', '-c',
                "import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
                "from replay_feasibility import load_plan; "
                "assert len(load_plan(Path(sys.argv[1])/'calibration_study.json')['calibration']) == 60",
                str(snapshot)], text=True, capture_output=True)
            self.assertEqual(checked.returncode, 0, checked.stderr)
            self.assertEqual(constants['BATCH_RAW'].args[0].value, 'artifacts/custom/rollouts.jsonl')
            self.assertEqual(constants['BATCH_WORKSPACE'].args[0].value, '/content/collaborator-project')

    def test_existing_outputs_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = self.report(root)
            destination = root / 'existing.ipynb'
            destination.write_text('KEEP')
            with self.assertRaises(FileExistsError):
                batch.build(report, destination, rollouts=Path('cache.jsonl'))
            self.assertEqual(destination.read_text(), 'KEEP')
            cell = root / 'existing.py'
            cell.write_text('KEEP CELL')
            with self.assertRaises(FileExistsError):
                batch.build(report, root / 'new.ipynb', cell, rollouts=Path('cache.jsonl'))
            self.assertFalse((root / 'new.ipynb').exists())
            self.assertEqual(cell.read_text(), 'KEEP CELL')

    def test_missing_input_identity_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = root / 'bad.json'
            report.write_text('{}')
            with self.assertRaises(ValueError):
                batch.build(report, root / 'out.ipynb', rollouts=Path('cache.jsonl'))
            self.assertFalse((root / 'out.ipynb').exists())

    def test_full_snapshot_handles_unstaged_deletions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'source.py').write_text('VALUE = 1\n')
            with patch.object(full, 'ROOT', root), patch.object(full.subprocess, 'check_output',
                    side_effect=[b'source.py\0deleted.py\0', b'0123456789abcdef\n']):
                full.build(root / 'notebook.ipynb')
            notebook = json.loads((root / 'notebook.ipynb').read_text())
            setup = ''.join(notebook['cells'][1]['source'])
            compile(setup, '<setup>', 'exec')
            self.assertIn('including uncommitted edits', setup)
            self.assertNotIn("'deleted.py':", setup)
            with self.assertRaises(FileExistsError):
                full.build(root / 'notebook.ipynb')

    def test_full_notebook_backups_preserve_distinct_run_identifiers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'source.py').write_text('VALUE = 1\n')
            with patch.object(full, 'ROOT', root), patch.object(full.subprocess, 'check_output',
                    side_effect=[b'source.py\0', b'0123456789abcdef\n']):
                full.build(root / 'notebook.ipynb')
            notebook = json.loads((root / 'notebook.ipynb').read_text())
            tree = ast.parse(''.join(notebook['cells'][2]['source']))
            backup = next(node.value for node in ast.walk(tree)
                          if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                          and node.targets[0].id == 'backup')
            expression = compile(ast.Expression(backup), '<backup-path>', 'eval')
            runs = [Path('/content/project/artifacts/replay.colab-20261119T172930Z'),
                    Path('/content/project/artifacts/replay.colab-20261129T172930Z')]
            paths = [eval(expression, {'RUN': run}) for run in runs]
            self.assertEqual(len(set(paths)), 2)
            for run, path in zip(runs, paths):
                self.assertEqual(path.parent, run.parent)
                self.assertEqual(path.name, run.name + '.zip')


if __name__ == '__main__':
    unittest.main()
