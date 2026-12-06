from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from research import dev016_control as shared
from research.dev017_data import populations, validate
from research.run_dev017 import Accounting, seed_for, train


def fixture():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    from memory_checkpointing import enable
    vocabulary = {str(i): i for i in range(10)}
    vocabulary.update({'[UNK]': 10, '[PAD]': 11})
    base = Tokenizer(WordLevel(vocabulary, unk_token='[UNK]'))
    base.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=base, unk_token='[UNK]', pad_token='[PAD]')
    tokenizer.padding_side = 'left'
    torch.manual_seed(17017)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=12, hidden_size=16, intermediate_size=32,
                                       num_hidden_layers=1, num_attention_heads=2,
                                       num_key_value_heads=1, pad_token_id=11)).eval()
    enable(model)
    return model, tokenizer


class RuntimeTests(unittest.TestCase):
    def test_fresh_population_excludes_all_old_tasks_and_is_sealed(self):
        data = populations()
        self.assertEqual(data, populations())
        self.assertEqual(len(data['exclusions']), 1634)
        validate(data)
        data['evaluation'][0] = data['train'][0]
        with self.assertRaises(ValueError):
            validate(data)

    def test_seed_stream_is_arm_independent_and_slot_phase_specific(self):
        values = {seed_for(331, step, slot, phase, block)
                  for step in (1, 2) for slot in range(8)
                  for phase in ('probe', 'extension') for block in (0, 1)}
        self.assertEqual(len(values), 64)

    def test_whole_update_admission_preserves_evaluation_obligation(self):
        with TemporaryDirectory() as tmp:
            ledger = shared.Ledger(Path(tmp), 100)
            accounting = Accounting(ledger, [3] * 8, 40)
            with self.assertRaises(RuntimeError):
                accounting.admit_update(64, 1)
            self.assertEqual(ledger.state['generated'], 0)
            self.assertIsNone(ledger.state['pending'])

    def test_all_five_arms_train_shared_objective_with_exact_token_and_input_counts(self):
        from methods.rollout_allocation import ARMS
        rows = populations()['preflight'][:8]
        for arm in ARMS:
            model, tokenizer = fixture()
            reference = deepcopy(model)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0, foreach=False)
            other = torch.optim.AdamW(reference.parameters(), lr=1e-4, weight_decay=0, foreach=False)
            with TemporaryDirectory() as tmp:
                ledger = shared.Ledger(Path(tmp), 64)
                log = io.StringIO()
                result = train(model, tokenizer, optimizer, rows, list(range(10)), 331, 1, arm,
                               (), ledger, log)
                events = [json.loads(line) for line in log.getvalue().splitlines()]
                decisions = [i for i, event in enumerate(events) if event['role'] == 'decision']
                self.assertEqual(decisions, [8])
                draws = [event for event in events if event['role'] == 'training']
                tokens, labels = [[] for _ in rows], [[] for _ in rows]
                for event in draws:
                    slot = event['slot']
                    self.assertEqual(event['row'], rows[slot])
                    self.assertEqual(event['seed'], seed_for(331, 1, slot, event['phase'], event['block']))
                    tokens[slot].extend(event['tokens']); labels[slot].extend(event['rewards'])
                self.assertEqual([len(t) for t in tokens], list(result['counts']))
                self.assertEqual(labels, result['rewards'])
                reference.eval()
                with torch.no_grad():
                    behavior, lengths = shared.batch_logits(reference, tokenizer, rows, 'product-tens-v1')
                self.assertEqual(ledger.state['shared_input'], sum(lengths))
                self.assertEqual(ledger.state['logical_input'], sum(len(t) * n for t, n in zip(tokens, lengths)))
                self.assertEqual((ledger.state['training'], ledger.state['generated']), (64, 64))
                self.assertIsNone(ledger.state['pending'])
                ids = [torch.tensor(t) for t in tokens]
                old = [lp[t] for lp, t in zip(behavior, ids)]
                reference.train(); other.zero_grad(set_to_none=True)
                current, _ = shared.batch_logits(reference, tokenizer, rows, 'product-tens-v1')
                loss, _, _ = shared.objective(current, ids, old, labels)
                loss.backward(); other.step()
                for a, b in zip(model.parameters(), reference.parameters()):
                    self.assertTrue(torch.equal(a, b))

    def test_clean_checkpoint_repeats_next_allocation_draws_and_optimizer_step(self):
        from memory_checkpointing import enable
        from training_checkpoint import save_checkpoint
        model, tokenizer = fixture()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0, foreach=False)
        rows = populations()['preflight'][:8]
        with TemporaryDirectory() as tmp:
            root = Path(tmp); ledger = shared.Ledger(root, 128)
            log_path = root / 'draws.jsonl'
            with log_path.open('w') as log:
                first = train(model, tokenizer, optimizer, rows, list(range(10)), 331, 1, 'coba', (), ledger, log)
            checkpoint = root / 'cp'
            history = (first['rewards'],)
            state = dict(step=1, ledger=ledger.state, history=history)
            identities = {'fixture': 'dev017'}
            save_checkpoint(checkpoint, model, optimizer, state, identities, log_path)
            recovered = deepcopy(model); enable(recovered)
            other = torch.optim.AdamW(recovered.parameters(), lr=1e-4, weight_decay=0, foreach=False)
            (root / 'other').mkdir()
            copied = shared.Ledger(root / 'other', 128)
            copied.path.write_bytes(ledger.path.read_bytes())
            restored, _ = shared.restore_boundary(checkpoint, recovered, other, identities, log_path, copied)
            a, b = io.StringIO(), io.StringIO()
            train(model, tokenizer, optimizer, rows, list(range(10)), 331, 2, 'coba', history, ledger, a)
            train(recovered, tokenizer, other, rows, list(range(10)), 331, 2, 'coba', restored['history'], copied, b)
            self.assertEqual(a.getvalue(), b.getvalue())
            for p, q in zip(model.parameters(), recovered.parameters()):
                self.assertTrue(torch.equal(p, q))
            self.assertEqual(ledger.state, copied.state)
            with log_path.open('a') as log: log.write('uncheckpointed spend')
            with self.assertRaises(ValueError):
                shared.restore_boundary(checkpoint, recovered, other, identities, log_path, copied)


if __name__ == '__main__':
    unittest.main()
