import unittest

from deployment.remote_recovery_placement import estimate_work, place_remote_additions


def request(rid, prompt):
    return dict(request_id=rid, prompt_token_ids=prompt)


class RemoteRecoveryPlacementTests(unittest.TestCase):
    def setUp(self):
        self.config = dict(mode='resume', survivors=[1, 2], min_shared_tokens=16, split_factor=1.2)

    def test_long_shared_prefix_stays_together_without_reordering_the_old_queue(self):
        a, b = request('old-a', [1] * 32), request('old-b', [2] * 32)
        shared = [3] * 8032
        new = [request(f'new-{i}', shared + [10 + i] * 16) for i in range(4)]
        checkpoints = [a, b, *new]
        plan = dict(config=self.config, request_ids=['old-a', 'old-b'])
        legacy = {1: [b, a, new[0], new[2]], 2: [new[1], new[3]]}
        ready = {worker: dict.fromkeys((r['request_id'] for r in checkpoints), 0) for worker in (1, 2)}

        queues, decisions = place_remote_additions(legacy, plan, checkpoints, ready)

        self.assertEqual(queues[1][:2], [b, a])
        self.assertEqual([r['request_id'] for r in queues[2]], [r['request_id'] for r in new])
        self.assertFalse(decisions[0]['split'])
        old_work = estimate_work(legacy, self.config, ready)
        new_work = estimate_work(queues, self.config, ready)
        self.assertEqual(old_work['total_tokens'] - new_work['total_tokens'], 8032)

    def test_fast_placement_skips_a_split_that_cannot_beat_fixed_load(self):
        old = request('fixed', [5] * 9000)
        new = [request(f'late-{i}', [3] * 8000 + [10 + i]) for i in range(3)]
        checkpoints = [old, *new]
        plan = dict(config=self.config, request_ids=['fixed'])
        ready = {worker: dict.fromkeys((r['request_id'] for r in checkpoints), 0) for worker in (1, 2)}
        legacy = {1: [old, *new], 2: []}
        expected, _ = place_remote_additions(legacy, plan, checkpoints, ready)

        queues, decisions = place_remote_additions(legacy, plan, checkpoints, ready, fast=True)

        self.assertEqual(queues, expected)
        self.assertFalse(decisions[0]['split'])
        self.assertIsNone(decisions[0]['split_peak_tokens'])

    def test_short_head_with_long_independent_tails_is_split(self):
        shared = [3] * 128
        new = [request(f'new-{i}', shared + [10 + i] * 4000) for i in range(4)]
        plan = dict(config=self.config, request_ids=[])
        ready = {worker: dict.fromkeys((r['request_id'] for r in new), 0) for worker in (1, 2)}

        queues, decisions = place_remote_additions({1: new, 2: []}, plan, new, ready)

        self.assertTrue(decisions[0]['split'])
        self.assertEqual(decisions[0]['whole_peak_tokens'], 16128)
        self.assertEqual(decisions[0]['split_peak_tokens'], 8128)
        self.assertEqual([len(queue) for queue in queues.values()], [2, 2])
        self.assertEqual(estimate_work(queues, self.config, ready)['total_tokens'], 16256)
        fast_queues, fast_decisions = place_remote_additions({1: new, 2: []}, plan, new, ready, fast=True)
        self.assertEqual((fast_queues, fast_decisions), (queues, decisions))

    def test_already_delivered_prefix_changes_the_group_destination(self):
        new = [request('first', [3] * 128 + [10]), request('second', [3] * 128 + [11])]
        plan = dict(config=self.config, request_ids=[])
        ready = {1: {'first': 0, 'second': 0}, 2: {'first': 128, 'second': 128}}

        queues, _ = place_remote_additions({1: new, 2: []}, plan, new, ready)

        self.assertEqual(estimate_work(queues, self.config, ready)['per_gpu'], {1: 0, 2: 2})
        self.assertEqual([row['target_worker'] for row in queues[2]], [2, 2])


if __name__ == '__main__':
    unittest.main()
