"""历史语义回归：正常预规划保持旧成本；legacy_v2另行测试完成计划绑定。"""
import copy
import ast
import hashlib
import json
from pathlib import Path
import random
import unittest

from failure_recovery import scheduling as s
from failure_recovery.main import parse_args


class LegacyAlgorithmTests(unittest.TestCase):
    def test_all_original_planning_functions_are_unchanged(self):
        root=Path(__file__).resolve().parents[1]
        expected=json.loads((root/'LEGACY_V2_PROVENANCE.json').read_text())['old_scheduling_functions']
        source=(root/'failure_recovery/scheduling.py').read_text()
        actual={n.name:hashlib.sha256(ast.get_source_segment(source,n).encode()).hexdigest()
                for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)}
        for name,digest in expected.items():
            self.assertEqual(actual[name],digest,name)

    def test_cpu_coverage_does_not_change_legacy_placement_or_queue(self):
        rng = random.Random(20261127)
        for trial in range(50):
            rows = [dict(request_id=f'R{i}', prompt_token_ids=[i % 3 + 1]*32+[10+i]*rng.randint(1, 80),
                         generated_token_ids=[99]*rng.randint(0, 10), source_arrival_s=float(i))
                    for i in range(rng.randint(1, 15))]
            backed = [dict(row, cpu_ready_prefix_tokens=16*rng.randint(0, 5)) for row in rows]
            for strategy in ('equal', 'prefill-balanced', 'kv-aware-no-balanced', 'kv-aware'):
                for order in ('source', 'prefix-shortest', 'group-ratio'):
                    def plan(items):
                        assigned = s.build_recovery_queues(items, [1, 2, 3], strategy,
                            'resume', 16, 1.2, order)
                        return {worker: [(r['request_id'], r['queue_rank'], r['estimated_prefill_tokens'])
                                         for r in queue] for worker, queue in assigned.items()}
                    with self.subTest(trial=trial, strategy=strategy, order=order):
                        expected = plan(rows)
                        self.assertEqual(plan(backed), expected)
                        ids = [r[0] for queue in expected.values() for r in queue]
                        self.assertEqual(sorted(ids), sorted(row['request_id'] for row in rows))
                        self.assertTrue(all(cost >= 0 for queue in expected.values() for _, _, cost in queue))

    def test_old_reuse_requires_exact_matching_input(self):
        rows = [dict(request_id='A', prompt_token_ids=[1]*32, generated_token_ids=[2], source_arrival_s=0)]
        config = s.recovery_plan_config([1, 2, 3], 'kv-aware', 'resume', 16, 1.2, 'group-ratio')
        queues = s.build_recovery_queues(rows, **config)
        plan = s.make_recovery_plan(rows, queues, **config)
        self.assertIsNotNone(s.reuse_recovery_plan(plan, rows, **config))
        changed = copy.deepcopy(rows)
        changed[0]['generated_token_ids'].append(3)
        self.assertIsNone(s.reuse_recovery_plan(plan, changed, **config))

    def test_legacy_v2_adds_completed_binding_but_keeps_no_retain_cli(self):
        args = parse_args(['--gpus', '0', '1', '2', '3', '--recovery-mode', 'resume'])
        self.assertFalse(hasattr(args, 'backup_pool_policy'))
        self.assertTrue(hasattr(s, 'restore_completed_recovery_plan'))


if __name__ == '__main__':
    unittest.main()
