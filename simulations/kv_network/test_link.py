import random
import sys
import unittest
from pathlib import Path

from link import Link, MODES, replay

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from deployment.backup_network import schedule_round, received_prefix

A, B, C = (1, 'a'), (2, 'b'), (3, 'c')


def run(events, fault, mode='retained', delay=0):
    # 1 Gb/s and 125000000 bytes give exactly 1 second per copy.
    return replay(events, mode=mode, block_bytes=125000000, gbps=1,
                  delay_us=delay, failure_s=fault)


class TransferTests(unittest.TestCase):
    def test_one_egress_and_copy_dedup(self):
        # Same key to another destination costs another full block.
        events = [(0, 0, [A, A, (2, 'a'), C])]
        self.assertEqual(run(events, 1.5), ({A}, 1.5))
        self.assertEqual(run(events, 2), ({A, (2, 'a')}, 2))
        self.assertEqual(run(events, 5), ({A, (2, 'a'), C}, 3))

    def test_independent_delivery_and_serializer(self):
        events = [(0, 1, [A, B])]
        self.assertEqual(run(events, 1.25, delay=500000), (set(), 1.25))
        self.assertEqual(run(events, 1.5, delay=500000), ({A}, 1.5))
        self.assertEqual(run(events, 2.5, delay=500000), ({A, B}, 2))

    def test_modes(self):
        events = [(0, 0, [A, B]), (3, 0, [A, C])]
        self.assertEqual(run(events, 4, 'clear'), ({A}, 2))
        self.assertEqual(run(events, 4, 'incremental'), ({A, C}, 3))
        events.append((4, 1, [A, C]))
        self.assertEqual(run(events, 4.25, 'incremental'), (set(), 3.25))
        self.assertEqual(run(events, 4.25, 'retained'), ({A, C}, 3))

    def test_change_target_cannot_reuse_resident(self):
        self.assertEqual(run([(0, 0, [A]), (2, 1, [(2, 'a')])], 2.25), (set(), 1.25))

    def test_same_pair_retains_inflight_only_in_retained(self):
        events = [(0, 0, [A]), (0.5, 1, [A])]
        self.assertEqual(run(events, 1, 'retained'), ({A}, 1))
        self.assertEqual(run(events, 1, 'incremental'), (set(), 1))
        self.assertEqual(run(events, 2, 'incremental'), ({A}, 2))

    def test_cancel_does_not_return_link_time(self):
        events = [(0, 0, [A, C]), (0.1, 1, [B, C])]
        self.assertEqual(run(events, 1.2), (set(), 1.2))
        self.assertEqual(run(events, 2), ({B}, 2))

    def test_no_lookahead_or_stale_reappearance(self):
        events = [(5, 0, [A]), (7, 1, []), (7.5, 2, [A]), (10, 3, [B])]
        self.assertEqual(run(events, 2), (set(), 0))
        self.assertEqual(run(events, 8), (set(), 1.5))
        self.assertEqual(run(events, 8.5), ({A}, 2))

    def test_exact_boundary(self):
        for mode in MODES:
            self.assertEqual(run([(0, 1, [A])], .999999, mode)[0], set())
            self.assertEqual(run([(0, 1, [A])], 1, mode)[0], {A})

    def test_prefix_stops_at_gap(self):
        manifest = {'blocks': [{'block_key': key} for key in 'abc']}
        self.assertEqual(len(received_prefix(manifest, 1,
                             {A: .5, (2, 'b'): .7, (1, 'c'): .9}, 1)), 1)

    def test_matches_repository_single_round(self):
        rng = random.Random(407)
        for _ in range(60):
            targets = [(i % 3 + 1, i) for i in range(rng.randrange(1, 80))]
            cutoff = rng.uniform(.01, 5)
            start = rng.random() / 5
            gbps = rng.choice([25, 50, 100, 200])
            block = 2359296
            ref = schedule_round(dict(start=start, transfers=targets,
                                 ready={key: start for _, key in targets}), block, gbps*1e9/8)
            for stop in (cutoff, start + rng.uniform(0, .025)):
                expect = {k for k, end in ref.items() if end <= stop}
                for m in MODES:
                    got, _ = replay([(start, 0, targets)], mode=m, block_bytes=block,
                                    gbps=gbps, delay_us=0, failure_s=stop)
                    self.assertEqual(got, expect)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            Link('clear', 1, 0)
        with self.assertRaises(ValueError):
            run([(2, 1, [A]), (1, 2, [B])], 3)


if __name__ == '__main__':
    unittest.main()
