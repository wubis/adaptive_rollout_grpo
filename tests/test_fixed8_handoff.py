"""Public handoff controls remain bounded and verify retained checkpoints."""
import ast
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from scripts.prepare_fixed8_replication import controls,name
from scripts.watch_fixed8_replication import verify_archive,verify_snapshot
from scripts import watch_fixed8_replication as observer


class Fixed8HandoffTests(unittest.TestCase):
    def test_generated_controls_are_individual_checked_steps(self):
        scripts=controls('replication-new','a'*64,[dict(run_id='seed-97'),dict(run_id='seed-113')])
        self.assertEqual(set(scripts),{'setup.py','launch-seed-97.py','launch-seed-113.py','status.py','verify.py'})
        for filename,code in scripts.items():ast.parse(code,filename=filename)
        self.assertNotIn('Popen',scripts['setup.py'])
        for rid in ('seed-97','seed-113'):
            code=scripts['launch-'+rid+'.py']
            self.assertIn("marker.open('x')",code)
            self.assertIn('start_new_session=True',code)
            self.assertIn('from replicate_fixed8 import checked;',code)
            self.assertIn('cwd=source,check=True,timeout=30',code)
        for value in ('../escape','/content/overwrite','name with spaces'):
            with self.assertRaises(ValueError):name(value)

    def test_snapshot_members_and_raw_prefix_are_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'step-000.snapshot.zip'
            raw=b'logged response\n';weights=b'fixture weights'
            files={n:weights for n in ('weights.pt','optimizer.pt','rng.pt','state.json')}
            identities={'run_id':'seed-97'}
            manifest=dict(step=0,files={n:hashlib.sha256(b).hexdigest() for n,b in files.items()},
                          identities=identities,rollout_sha256=hashlib.sha256(raw).hexdigest())
            with zipfile.ZipFile(p,'x') as z:
                z.writestr('checkpoints/step-000/manifest.json',json.dumps(manifest))
                for filename,b in files.items():z.writestr('checkpoints/step-000/'+filename,b)
                z.writestr('rollouts.jsonl',raw);z.writestr('plan.json',json.dumps(identities))
            h=hashlib.sha256(p.read_bytes()).hexdigest()
            verify_snapshot(p,h,0,identities)
            with self.assertRaises(ValueError):verify_snapshot(p,'f'*64,0)
            with self.assertRaises(ValueError):verify_snapshot(p,h,1)
            with self.assertRaises(ValueError):verify_snapshot(p,h,0,{'run_id':'seed-113'})
            receipt=dict(bytes=p.stat().st_size,sha256=h)
            verify_archive(p,receipt,identities)
            with self.assertRaises(ValueError):verify_archive(p,receipt,{'run_id':'seed-113'})
            receipt['bytes']+=1
            with self.assertRaises(ValueError):verify_archive(p,receipt)

    def test_launch_prevents_duplicates_and_waits_for_prior_archive(self):
        scripts=controls('replication-new','a'*64,[dict(run_id='seed-97'),dict(run_id='seed-113')])
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory);(source/'artifacts').mkdir()
            (source/'artifacts/setup.json').write_text('{}')
            (source/'source-manifest.json').write_text('{}')
            def launch(rid):
                code=scripts['launch-'+rid+'.py'].replace(repr('/content/replication-new'),repr(directory))
                namespace={}
                try:exec(compile(code,'launch-'+rid+'.py','exec'),namespace)
                finally:
                    if 'log' in namespace:namespace['log'].close()
            with (patch('subprocess.run',return_value=SimpleNamespace(returncode=0)),
                  patch('subprocess.Popen',return_value=SimpleNamespace(pid=777)) as spawn):
                launch('seed-97')
                with self.assertRaises(FileExistsError):launch('seed-97')
                with self.assertRaises(AssertionError):launch('seed-113')
                self.assertEqual(spawn.call_count,1)
                # A preserved first attempt permits the other registered seed;
                # it never permits replacing the first seed's immutable marker.
                result=source/'artifacts/seed-97.results.zip';result.write_bytes(b'preserved fixture')
                first=source/'artifacts/seed-97';first.mkdir()
                (first/'archive-receipt.json').write_text(json.dumps(dict(bytes=result.stat().st_size,
                    sha256=hashlib.sha256(result.read_bytes()).hexdigest())))
                launch('seed-113');self.assertEqual(spawn.call_count,2)
                self.assertFalse((source/'artifacts/launch.lock').exists())

    def test_local_watcher_resumes_downloads_without_rerunning_learning(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);plan=root/'plan';plan.mkdir()
            frozen={'experiment':'fixture'};(plan/'plan.json').write_text(json.dumps(frozen))
            output=root/'collection';output.mkdir()
            identities=dict(frozen,run_id='seed-97')
            binding=dict(session='fixture-session',remote_name='fixture-source',run_id='seed-97',
                         plan_sha256=hashlib.sha256((plan/'plan.json').read_bytes()).hexdigest())
            (output/'collection.json').write_text(json.dumps(binding))
            archive=output/'results.zip'
            with zipfile.ZipFile(archive,'x') as z:z.writestr('plan.json',json.dumps(identities))
            receipt=dict(bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
            (output/'archive-receipt.json').write_text(json.dumps(receipt))
            with (patch.object(observer,'artifact',lambda p:Path(p)),
                  patch.object(observer,'checked',return_value=(frozen,None,None)),
                  patch.object(observer.subprocess,'run') as subprocess):
                result=observer.watch('fixture-session','fixture-source','seed-97',output,plan=plan)
                self.assertEqual(result['status'],'already_downloaded_unreviewed')
                subprocess.assert_not_called()
                with self.assertRaises(ValueError):
                    observer.watch('fixture-session','fixture-source','seed-113',output,plan=plan)


if __name__=='__main__':unittest.main()
