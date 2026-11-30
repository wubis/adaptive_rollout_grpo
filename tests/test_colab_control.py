from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as Item
import unittest
from unittest.mock import Mock

from scripts.colab_control import attach_runtime, ensure_runtime, execute_checked, load_code


def assignment(endpoint='runtime', gpu='T4'):
    return Item(endpoint=endpoint, accelerator=Item(value=gpu),
        machine_shape=Item(name='STANDARD'), runtime_proxy_info=Item(
            token='private-test-token', url='https://runtime.example/',
            expires_at=lambda:datetime(2030, 1, 1, tzinfo=timezone.utc)))


class ColabControlTests(unittest.TestCase):
    def test_t4_allocation_is_confirmed_live_before_session_registration(self):
        current = assignment()
        client = Mock(); client.list_assignments.side_effect = [[], [current]]
        store = Mock(); store.get.return_value = None
        allocate = Mock(return_value=current)
        session = ensure_runtime('suffix-dev004', ['T4'], client, store, Item, allocate)
        allocate.assert_called_once_with('T4')
        self.assertEqual(session.endpoint, 'runtime')
        store.add.assert_called_once_with(session)

    def test_uncertain_success_is_recovered_before_another_gpu_is_requested(self):
        current = assignment(gpu='L4')
        client = Mock(); client.list_assignments.side_effect = [[], [current]]
        store = Mock(); store.get.return_value = None
        allocate = Mock(side_effect=TimeoutError('unknown allocation outcome'))
        result = ensure_runtime('study', ['L4', 'T4'], client, store, Item, allocate)
        self.assertEqual(result.accelerator, 'L4')
        allocate.assert_called_once_with('L4')

    def test_fallback_requires_an_empty_reconciled_assignment_list(self):
        current = assignment()
        client = Mock(); client.list_assignments.side_effect = [[], [], [current]]
        store = Mock(); store.get.return_value = None
        allocate = Mock(side_effect=[TimeoutError(), current])
        result = ensure_runtime('study', ['L4', 'T4'], client, store, Item, allocate)
        self.assertEqual(result.accelerator, 'T4')
        self.assertEqual([call.args[0] for call in allocate.call_args_list], ['L4', 'T4'])

    def test_reusing_a_live_session_preserves_its_existing_kernel(self):
        current = assignment()
        previous = Item(name='study', endpoint='runtime', kernel_id='keep-kernel',
                        session_id='keep-connection', token='old', url='old')
        client = Mock(); client.list_assignments.return_value = [current]
        store = Mock(); store.get.return_value = previous
        allocate = Mock()
        result = ensure_runtime('study', ['T4'], client, store, Item, allocate)
        self.assertEqual(result.kernel_id, 'keep-kernel')
        self.assertEqual(result.session_id, 'keep-connection')
        self.assertEqual(previous.token, 'old')
        allocate.assert_not_called()

    def test_other_live_or_wrong_hardware_assignments_cannot_trigger_silent_allocations(self):
        store = Mock(); store.get.return_value = None
        client = Mock(); client.list_assignments.return_value = [assignment('other')]
        allocate = Mock()
        with self.assertRaises(ValueError):
            ensure_runtime('study', ['T4'], client, store, Item, allocate)
        allocate.assert_not_called()
        client.list_assignments.side_effect = [[], [assignment(gpu='L4')]]
        with self.assertRaisesRegex(RuntimeError, 'hardware differs'):
            ensure_runtime('study', ['T4'], client, store, Item, allocate)
        store.add.assert_not_called()

    def test_invalid_gpu_is_rejected_before_contacting_the_backend(self):
        client, store, allocate = Mock(), Mock(), Mock()
        with self.assertRaises(ValueError):
            ensure_runtime('study', ['t44'], client, store, Item, allocate)
        client.list_assignments.assert_not_called()
        allocate.assert_not_called()

    def test_remote_python_error_is_failure_even_when_transport_returns_normally(self):
        runtime = Mock(); runtime.execute_code.return_value = [
            {'output_type':'stream', 'text':'started'},
            {'output_type':'error', 'ename':'CalledProcessError', 'evalue':'failed'}]
        with self.assertRaisesRegex(RuntimeError, 'CalledProcessError'):
            execute_checked(runtime, 'study()', Mock())

    def test_web_runtime_attachment_uses_the_existing_idle_kernel(self):
        current=assignment()
        client=Mock(); client.list_assignments.return_value=[current]
        store=Mock(); store.get.return_value=None
        fetch=Mock(return_value=[{'id':'existing-kernel','execution_state':'idle'}])
        result=attach_runtime('web-study','runtime',client,store,Item,fetch)
        self.assertEqual(result.kernel_id,'existing-kernel')
        fetch.assert_called_once_with(current)

    def test_attachment_rejects_busy_or_ambiguous_kernels_without_writing_state(self):
        client=Mock(); client.list_assignments.return_value=[assignment()]
        store=Mock(); store.get.return_value=None
        for kernels in [[{'id':'busy','execution_state':'busy'}],
                        [{'id':'one','execution_state':'idle'},{'id':'two','execution_state':'idle'}]]:
            with self.subTest(kernels=kernels), self.assertRaises(ValueError):
                attach_runtime('web-study','runtime',client,store,Item,lambda _:kernels)
        store.add.assert_not_called()

    def test_successful_execution_keeps_output_and_has_no_implicit_working_directory_change(self):
        runtime = Mock(); runtime.execute_code.return_value = [{'output_type':'stream', 'text':'done'}]
        display = Mock()
        result = execute_checked(runtime, 'study()', display, idle_timeout=60)
        runtime.execute_code.assert_called_once_with('study()', output_hook=display, timeout=60)
        self.assertEqual(result[0]['text'], 'done')

    def test_notebook_execution_requires_exactly_one_explicit_code_cell(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'study.ipynb'
            path.write_text(json.dumps({'cells':[
                {'cell_type':'markdown','source':['Instructions']},
                {'cell_type':'code','source':['prepare()\n']},
                {'cell_type':'code','source':'collect()\n'}]}))
            for index in [None,0,3]:
                with self.assertRaises(ValueError): load_code(path,index)
            self.assertEqual(load_code(path,1),'prepare()\n')
            self.assertEqual(load_code(path,2),'collect()\n')


if __name__ == '__main__':
    unittest.main()
