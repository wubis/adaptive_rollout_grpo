import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts import build_suffix_notebook as packaging


class SuffixPackagingTests(unittest.TestCase):
    def test_explicit_snapshot_includes_new_modules_and_matches_each_source_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'new.ipynb'
            provenance=packaging.build(target)
            notebook=json.loads(target.read_text())
            sources=[''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code']
            for source in sources:
                compile(source,'notebook-cell','exec')
            tree=ast.parse(sources[0])
            payload=next(node.value.args[0].value for node in tree.body
                         if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='payload' for t in node.targets))
            archive_bytes=base64.b64decode(payload)
            self.assertEqual(hashlib.sha256(archive_bytes).hexdigest(),provenance['archive_sha256'])
            with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
                self.assertEqual(set(archive.namelist()),set(packaging.SOURCES))
                for name in archive.namelist():
                    self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(),provenance['sources'][name])
                    self.assertEqual(archive.read(name),(packaging.ROOT/name).read_bytes())
                self.assertIn('suffix_recovery.py',archive.namelist())
                self.assertIn('research/audit_suffix_scoring.py',archive.namelist())
                self.assertIn('research/dev004_suffix_manifest.json',archive.namelist())
                self.assertFalse(any(p.startswith(('artifacts/','.git/')) for p in archive.namelist()))
            self.assertTrue(all(c.get('outputs',[])==[] for c in notebook['cells']))
            self.assertNotIn('collect_replay.py',''.join(sources))
            self.assertNotIn('--replay-held-out',''.join(sources))

    def test_existing_notebook_and_missing_sources_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'existing.ipynb'; target.write_text('original')
            with self.assertRaises(FileExistsError): packaging.build(target)
            self.assertEqual(target.read_text(),'original')
            missing=Path(tmp)/'absent.ipynb'
            with patch.object(packaging,'SOURCES',('missing-required-source.py',)):
                with self.assertRaises(FileNotFoundError): packaging.build(missing)
            self.assertFalse(missing.exists())

    def test_later_cells_do_not_depend_on_the_previous_process_working_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'study.ipynb'
            packaging.build(target)
            notebook=json.loads(target.read_text())
            calls=[]
            for cell in notebook['cells'][2:5]:
                tree=ast.parse(''.join(cell['source']))
                calls.extend(n for n in ast.walk(tree) if isinstance(n,ast.Call)
                    and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name)
                    and n.func.value.id=='subprocess' and n.func.attr=='run')
            self.assertEqual(len(calls),4)
            source=Path(tmp)/'source'; (source/'research').mkdir(parents=True)
            run=Path(tmp)/'run'; run.mkdir()
            program=("from pathlib import Path\nimport sys\n"
                "target=Path(sys.argv[sys.argv.index('--output-dir')+1])/'executed.txt'\n"
                "with target.open('a') as file: file.write(Path(__file__).name+':'+sys.argv[1]+'\\n')\n")
            (source/'suffix_recovery.py').write_text(program)
            (source/'research/audit_suffix_scoring.py').write_text(program)
            (run/'scorer-audit').mkdir()
            harness=('import subprocess,sys\nfrom pathlib import Path\n'
                +f'SOURCE=Path({str(source)!r}); RUN=Path({str(run)!r}); INPUT=RUN/"input"\n'
                +'\n'.join(ast.unparse(call) for call in calls))
            subprocess.run([sys.executable,'-c',harness],cwd=tmp,check=True)
            self.assertEqual((run/'executed.txt').read_text().splitlines(),[
                'suffix_recovery.py:prepare','suffix_recovery.py:collect','suffix_recovery.py:analyze'])
            self.assertTrue((run/'scorer-audit/executed.txt').exists())

    def test_preparation_rejects_config_protocol_or_prompt_manifest_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            packaging.build(root/'study.ipynb')
            notebook=json.loads((root/'study.ipynb').read_text())
            tree=ast.parse(''.join(notebook['cells'][2]['source']))
            start=next(i for i,node in enumerate(tree.body)
                       if isinstance(node,ast.Assign) and any(
                           isinstance(t,ast.Name) and t.id=='manifest' for t in node.targets))
            guards=compile(ast.Module(body=tree.body[start:start+4],type_ignores=[]),
                           '<pre-generation-manifest-guards>','exec')
            source=root/'source'; (source/'research').mkdir(parents=True)
            run=root/'run'; run.mkdir()
            protocol=source/'research/dev004_suffix_recovery.json'
            protocol.write_text('{}\n')
            plan={'prompts':[{'prompt_id':'fresh-1','level':'Level 1'}]}
            config=run/'config.json'; config.write_text(json.dumps(plan))
            manifest={'protocol_sha256':hashlib.sha256(protocol.read_bytes()).hexdigest(),
                      'config_sha256':hashlib.sha256(config.read_bytes()).hexdigest(),
                      'prompts':plan['prompts']}
            manifest_path=source/'research/dev004_suffix_manifest.json'
            manifest_path.write_text(json.dumps(manifest))
            scope={'SOURCE':source,'RUN':run,'json':json,'hashlib':hashlib,'plan':plan}
            exec(guards,scope)
            for changed in ['config','protocol','prompts']:
                with self.subTest(changed=changed):
                    config.write_text(json.dumps(plan))
                    protocol.write_text('{}\n')
                    manifest_path.write_text(json.dumps(manifest))
                    if changed=='config': config.write_text('{"changed":true}')
                    elif changed=='protocol': protocol.write_text('{"changed":true}')
                    else:
                        manifest_path.write_text(json.dumps(dict(manifest,prompts=[])))
                    with self.assertRaises(AssertionError): exec(guards,scope)


if __name__=='__main__':
    unittest.main()
