"""CPU回归：块选择、保留策略、增量目录与前后台引用交接（沿用现有测试）。"""
import argparse
import contextlib
import io
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import statistics
import shutil
import subprocess
import sys
import threading
import time
import traceback
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from failure_recovery.cpu_kv import (BackgroundKVBackup,SharedKVPool,CheckpointIndex,SourceKVBackup,select_blocks,WallProfile,
    apply_manifest_delta,choose_backup_blocks,extend_prefix_selection,materialize_manifest,predict_backup_queues,
    reuse_full_prefix_selection,select_group_candidate_rows,select_prefix_rows,GROUP_PLAN_REFRESH_STEPS,
    QUEUE_BACKUP_POLICIES)

ROOT=Path(__file__).resolve().parent


class SelectiveIndexTests(unittest.TestCase):
    def test_prefix_extension_agrees_with_full_selection(self):
        a = (('A', 0, 0, 'shared', 0), ('A', 1, 0, 'a1', 1))
        b = (('B', 0, 0, 'shared', 2),)
        selected, owners = select_prefix_rows([a, b], 7)
        a2 = a + (('A', 2, 0, 'a2', 3),)
        b2 = b + (('B', 1, 0, 'b1', 4),)
        c = (('C', 0, 0, 'shared', 5), ('C', 1, 0, 'c1', 6),
             ('C', 3, 0, 'gap', 7))
        additions, actual = extend_prefix_selection([c, b2, a2], [a, b], selected, owners, 7)
        expected, positions = select_prefix_rows([c, b2, a2], 7)
        self.assertEqual(actual, positions)
        self.assertEqual(selected | additions, expected)
        self.assertEqual(list(additions), [key for key in expected if key not in selected])
        self.assertIsNone(extend_prefix_selection([c, b2, a2], [a, b], selected, owners, 5))
        self.assertIsNone(extend_prefix_selection([c, b2], [a, b], selected, owners, 7))

    def test_prefix_depth_sweep_preserves_shared_keys_gaps_and_tie_order(self):
        a = [('A', 0, 4, 'shared', 0), ('A', 1, 4, 'a1', 1), ('A', 3, 4, 'a3', 3)]
        b = [('B', 0, 3, 'shared', 4), ('B', 1, 3, 'b1', 5), ('B', 2, 3, 'b2', 6)]
        c = [('C', 1, 2, 'c1', 7)]
        for capacity in range(7):
            selected, owners = select_prefix_rows([b, c, a], capacity)
            expected, expected_owners = select_blocks(b + c + a, capacity, 'prefix-first')
            self.assertEqual(list(selected.items()), list(expected.items()))
            self.assertEqual(owners, expected_owners)

    def test_prefix_frontier_reuse_preserves_order_owners_and_physical_blocks(self):
        rng = random.Random(27)
        reused = rebuilt = 0
        for _ in range(3000):
            rows = [
                tuple((rid, i, 0, rng.randrange(10), object()) for i in range(rng.randint(1, 10))
                      if rng.random() > .10) for rid in ('A', 'B', 'C', 'D')
            ]
            capacity = rng.randint(1, 6)
            selected, owners, frontier = select_prefix_rows(rows, capacity, record_frontier=True)
            if len(selected) != capacity:
                continue
            new = list(rows)
            i = rng.randrange(4)
            row = new[i]
            if row and rng.random() < .6:
                new[i] = row + ((row[0][0], row[-1][1]+1, 0, rng.randrange(10), object()),)
            elif row and rng.random() < .5:
                new[i] = row[:rng.randrange(len(row))]
            elif row:
                p = rng.randrange(len(row))
                row_update = (row[p][0], row[p][1], 0, row[p][3], object())
                new[i] = row[:p]+(row_update,)+row[p+1:]
            rng.shuffle(new)
            current = reuse_full_prefix_selection(new, rows, selected, owners, frontier)
            if current is None:
                rebuilt += 1
                continue
            reused += 1
            want_selected, want_owners = select_prefix_rows(new, capacity)
            self.assertEqual(list(selected.items()), list(want_selected.items()))
            self.assertEqual(current, want_owners)
        self.assertGreater(reused, 500)
        self.assertGreater(rebuilt, 400)

    def test_physical_profile_nested_phases_do_not_double_count(self):
        now=[0.]
        with patch('failure_recovery.cpu_kv.time.perf_counter',side_effect=lambda:now[0]):
            clock=WallProfile(True,0.)
            with clock.stage('outer'):
                now[0]=1.
                with clock.stage('inner'):
                    now[0]=3.
                now[0]=4.
            now[0]=5.;clock.stop();snapshot=clock.snapshot()
            self.assertEqual(snapshot['exclusive_ms'],dict(inner=2000.,outer=2000.))
            self.assertEqual(snapshot['inclusive_ms']['outer'],4000.)
            self.assertEqual(snapshot['unattributed_ms'],1000.)
            now[0]=6.
            with clock.stage('cleanup'):now[0]=9.
            self.assertEqual(clock.snapshot(),snapshot)

    def test_first_divergence_keeps_same_boundary_physical_profiles(self):
        from failure_recovery.engine import PrefailureReplay,ReplayContext
        import tempfile
        batches=[dict(scheduled_requests=[dict(request_id='R',scheduled_tokens=16,computed_tokens_before_step=0)])]
        output=[SimpleNamespace(request_id='R',finished=False,outputs=[SimpleNamespace(token_ids=[7])])]
        native=SimpleNamespace(running=[],waiting=[],skipped_waiting=[],requests={})
        with tempfile.TemporaryDirectory() as directory:
            context=ReplayContext('record',directory,inference_only=True)
            baseline=PrefailureReplay(context,0)
            baseline.step(1,.1,.2,batches,output,diagnostic=dict(before_forward={'wall_ms':100.}))
            baseline.finish(native,{},1,.3);baseline.close()
            Path(directory,'worker_0_steps.json').write_text(json.dumps(baseline.details))
            replay=PrefailureReplay(ReplayContext('replay',directory,inference_only=True,
                diagnostics_directory=directory),0)
            batches[0]['scheduled_requests'][0]['scheduled_tokens']=8
            with self.assertRaisesRegex(RuntimeError,'diverged at forward 0'):
                replay.step(1,.1,.2,batches,output,diagnostic=dict(before_forward={'wall_ms':150.}))
            self.assertEqual(replay.index,0)
            self.assertEqual(replay.divergence['reference_detail']['before_forward']['wall_ms'],100.)
            self.assertEqual(replay.divergence['actual_detail']['before_forward']['wall_ms'],150.)
            self.assertEqual(replay.divergence['actual_detail']['scheduled'][0][1],8)

    def test_async_replay_is_default_and_fence_is_explicit(self):
        from failure_recovery.main import parse_args
        self.assertEqual(parse_args([]).replay_backup_mode,'async')
        self.assertEqual(parse_args(['--replay-backup-mode','step-fenced']).replay_backup_mode,'step-fenced')

    def test_pending_budget_and_reused_generation(self):
        index=CheckpointIndex(1)
        self.assertEqual(index.reserve('old'),0)
        self.assertEqual(index.retain(set()),[])
        self.assertIsNone(index.reserve('new'))
        self.assertIsNone(index.ref('old'))
        index.complete(['old']);old=index.ref('old')
        index.retain(set());self.assertEqual(index.reserve('new'),0)
        index.complete(['new']);new=index.ref('new')
        self.assertGreater(new['generation'],old['generation'])
        self.assertNotEqual(index.directory()['0'],old)
        self.assertEqual(index.peak,1)

    def test_shared_physical_budget_and_contiguous_owner_ranges(self):
        candidates=[]
        for rid in ('R0','R1','R2'):
            for i in range(4):
                key='shared'+str(i) if i<2 else rid+str(i)
                candidates.append((rid,i,4,key,object()))
        for policy in ('prefix-first','suffix-first'):
            selected,owners=select_blocks(candidates,4,policy)
            self.assertLessEqual(len(selected),4)
            for positions in owners.values():
                if positions:self.assertEqual(sorted(positions),list(range(min(positions),max(positions)+1)))
            if policy=='prefix-first':
                self.assertEqual(set.intersection(*[set(v) for v in owners.values()]),{0,1})
            else:
                self.assertTrue(all(3 in positions for positions in owners.values()))

    def test_ready_tail_manifest_is_not_a_fake_prefix(self):
        transfer=SimpleNamespace(size=8,block_bytes=1,signature='layout',epoch='pool')
        backup=SourceKVBackup(transfer,'suffix-first')
        keys=[str(i) for i in range(7)]
        for key in keys:backup.index.reserve(key)
        backup.index.complete(['0','1','4','5','6'])
        backup.owners={'R':set(range(7))}
        with patch.object(SourceKVBackup,'request_keys',return_value=keys):
            manifest=backup.manifest(SimpleNamespace(request_id='R'))
        self.assertEqual(manifest['slots'],[])
        self.assertEqual([b['logical_block'] for b in manifest['blocks']],[4,5,6])
        self.assertEqual(manifest['unpublished_ready_blocks'],2)
        self.assertTrue(all(b['generation']==1 for b in manifest['blocks']))

    def test_fifo_finishes_the_earliest_request_before_the_next(self):
        candidates=[(rid,i,4,f'{rid}{i}',object()) for rid in ('A','Z') for i in range(4)]
        selected,owners=select_blocks(candidates,6,'request-fifo',['Z','A'])
        self.assertEqual(owners,{'Z':{0,1,2,3},'A':{0,1}})
        self.assertEqual(list(selected),['Z0','Z1','Z2','Z3','A0','A1'])

    def test_fifo_full_pool_still_exposes_shared_prefix_to_later_requests(self):
        candidates=[(rid,i,4,'shared'+str(i) if i<2 else rid+str(i),object())
                    for rid in ('A','B') for i in range(4)]
        selected,owners=select_blocks(candidates,4,'request-fifo',['A','B'])
        self.assertEqual(len(selected),4)
        self.assertEqual(owners,{'A':{0,1,2,3},'B':{0,1}})

    def test_fifo_never_jumps_over_a_missing_head_block(self):
        candidates=[('A',0,3,'a0',None),('A',2,3,'a2',None)]
        _,owners=select_blocks(candidates,5,'request-fifo',['A'])
        self.assertEqual(owners,{'A':{0}})

    def test_fifo_cli_enables_resume(self):
        from failure_recovery.main import parse_args
        args=parse_args(['--backup-policy','request-fifo','--cpu-kv-backup-bytes','1024'])
        self.assertEqual(args.backup_policy,'request-fifo')
        self.assertEqual(args.recovery_mode,'resume')

    def test_fifo_uses_arrival_order_instead_of_id_or_current_running_order(self):
        a=SimpleNamespace(request_id='A',arrival_time=9.)
        z=SimpleNamespace(request_id='Z',arrival_time=1.)
        scheduler=SimpleNamespace(requests={'A':a,'Z':z},running=[a,z])
        backup=SourceKVBackup(SimpleNamespace(size=1,block_bytes=1,scheduler=scheduler),'request-fifo')
        blocks,keys,slots=[],[],[]
        backup.select_candidates([('A',0,1,'a',object()),('Z',0,1,'z',object())],blocks,keys,slots)
        self.assertEqual(keys,['z'])
        self.assertEqual(backup.owners,{'Z':{0},'A':set()})

    def test_group_prefixes_precede_first_request_private_tail(self):
        candidates=[(rid,i,3,('ab' if rid in 'AB' else 'cd')+str(i) if i==0 else rid+str(i),None)
                    for rid in ('A','B','C','D') for i in range(3)]
        selected,owners=select_blocks(candidates,3,'group-prefix-queue',['A','B','C','D'],
                                     {'G0':['A','B'],'G1':['C','D']})
        self.assertEqual(list(selected),['ab0','cd0','A1'])
        self.assertEqual(owners,{'A':{0,1},'B':{0},'C':{0},'D':{0}})

    def test_retain_active_prefix_policy_accepts_scheduler_candidate_rows(self):
        rows = [[(rid, i, 2, f'{rid}{i}', None) for i in range(2)] for rid in ('A', 'B')]
        result = choose_backup_blocks(
            [item for row in rows for item in row], 3, 'prefix-first', [], [],
            candidate_rows=rows, selected={'A0': None}, owners={'A': {0}})
        self.assertEqual(list(result['selected']), ['A0', 'B0', 'A1'])
        self.assertEqual(result['owners'], {'A': {0, 1}, 'B': {0}})

    def test_recovery_fifo_uses_predicted_order_without_reserving_group_heads(self):
        candidates = [(rid, i, 2, ('shared' if rid in 'AB' and i == 0 else f'{rid}{i}'), None)
                      for rid in ('A', 'B', 'C') for i in range(2)]
        rows = [candidates[:2], candidates[2:4], (), candidates[4:]]
        order = ['C', 'A', 'B']
        groups = {'G': ['A', 'B']}
        for candidate_rows in (None, rows):
            with patch('failure_recovery.cpu_kv.predict_backup_queues', return_value=(order, groups, {})):
                result = choose_backup_blocks(candidates, 3, 'recovery-queue-fifo', [], [],
                                              {'survivors': [1, 2]}, plan_requests=[],
                                              candidate_rows=candidate_rows)
            self.assertEqual(list(result['selected']), ['C0', 'C1', 'shared'])
            self.assertEqual(result['owners'], {'C': {0, 1}, 'A': {0}, 'B': {0}})

    def test_group_head_overflow_is_breadth_first_and_never_exceeds_budget(self):
        candidates=[(rid,i,3,('ab' if rid in 'AB' else 'cd')+str(i),None)
                    for rid in ('A','B','C','D') for i in range(3)]
        selected,owners=select_blocks(candidates,3,'group-prefix-queue',['A','B','C','D'],
                                     {'G0':['A','B'],'G1':['C','D']})
        self.assertEqual(list(selected),['ab0','cd0','ab1'])
        self.assertEqual(owners,{'A':{0,1},'B':{0,1},'C':{0},'D':{0}})

    def test_group_prefix_common_to_all_members_and_singletons_use_second_phase(self):
        candidates=[(rid,i,3,'shared' if i==0 and rid!='D' else rid+str(i),None)
                    for rid in ('A','B','C','D') for i in range(3)]
        selected,owners=select_blocks(candidates,2,'group-prefix-queue',['D','A','B','C'],
                                     {'G0':['A','B','C'],'G1':['D']})
        self.assertEqual(list(selected),['shared','D0'])
        self.assertEqual(owners,{'A':{0},'B':{0},'C':{0},'D':{0}})

    def test_priority_finishes_front_group_head_before_next_head_or_tail(self):
        rows = [[(rid, i, 4, group+str(i) if i < 3 else rid+'tail', None)
                 for i in range(4)] for rid, group in [('A1','a'),('A2','a'),('B1','b'),('B2','b')]]
        order = ['B2', 'A1', 'B1', 'A2']
        groups = {'A':['A1','A2'], 'B':['B1','B2']}
        flat = [row for request in rows for row in request]
        for candidate_rows in (None, rows):
            for capacity, expected in [(4, ['b0','b1','b2','a0']),
                                       (7, ['b0','b1','b2','a0','a1','a2','B2tail'])]:
                with self.subTest(fast=candidate_rows is not None, capacity=capacity):
                    with patch('failure_recovery.cpu_kv.predict_backup_queues', return_value=(order,groups,{})):
                        result = choose_backup_blocks(flat,capacity,'group-prefix-priority',[],[],
                            {'survivors':[1,2]},plan_requests=[],candidate_rows=candidate_rows)
                    self.assertEqual(list(result['selected']), expected)
                    self.assertEqual(result['owners']['B1'], {0,1,2})
                    self.assertEqual(result['owners']['A1'], set(range(1 if capacity==4 else 3)))
        baseline,_ = select_blocks(flat,4,'recovery-queue-fifo',order)
        self.assertEqual(list(baseline), ['b0','b1','b2','B2tail'])

    def test_priority_retains_active_blocks_and_exposes_shared_heads_when_full(self):
        rows = [[(rid,i,3,'root' if i==0 else group+str(i),None)
                 for i in range(3)] for rid,group in [('A1','a'),('A2','a'),('B1','b'),('B2','b')]]
        groups={'A':['A1','A2'],'B':['B1','B2']}
        selected,owners=select_group_candidate_rows(rows,3,['B1','A1','B2','A2'],groups,
            {'root':None,'a1':None},{'A1':{0,1},'A2':{0,1}},sequential=True)
        self.assertEqual(set(selected),{'root','a1','b1'})
        self.assertEqual(owners,{'A1':{0,1},'A2':{0,1},'B1':{0,1},'B2':{0,1}})

    def test_priority_fast_path_matches_reference_across_budgets_hashes_and_gaps(self):
        rng=random.Random(20261129)
        for _ in range(250):
            groups={g:[f'{g}:{i}' for i in range(rng.randint(1,6))] for g in range(5)}
            order=[rid for members in groups.values() for rid in members]
            rng.shuffle(order)
            rows=[]
            for members in groups.values():
                head=[rng.randrange(3) for _ in range(rng.randrange(10))]
                for rid in members:
                    tokens=head+[rng.randrange(5) for _ in range(rng.randrange(10))]
                    rows.append(tuple((rid,i,0,tuple(tokens[:i+1]),None) for i in range(len(tokens))
                                      if rng.random()<.95))
            rng.shuffle(rows)
            budget=rng.randrange(100)
            reference,owners=select_blocks([r for request in rows for r in request],budget,
                                           'group-prefix-priority',order,groups)
            actual,actual_owners=select_group_candidate_rows(rows,budget,order,groups,sequential=True)
            self.assertEqual(list(reference),list(actual))
            self.assertEqual(owners,actual_owners)
            self.assertLessEqual(len(actual),budget)
            self.assertTrue(all(p==set(range(len(p))) for p in actual_owners.values()))

    def test_priority_cli_enables_resume_and_registers_queue_policy(self):
        from failure_recovery.main import parse_args
        args=parse_args(['--backup-policy','group-prefix-priority','--cpu-kv-backup-bytes','1024'])
        self.assertEqual(args.backup_policy,'group-prefix-priority')
        self.assertEqual(args.recovery_mode,'resume')
        self.assertIn(args.backup_policy,QUEUE_BACKUP_POLICIES)

    def test_group_row_selection_matches_original_with_shared_hashes_and_gaps(self):
        rng = random.Random(42)
        for _ in range(250):
            groups = {g: [f'{g}:{i}' for i in range(rng.randint(1, 7))] for g in range(5)}
            order = [rid for members in groups.values() for rid in members]
            rng.shuffle(order)
            rows = []
            for members in groups.values():
                head = [rng.randrange(2) for _ in range(rng.randrange(9))]
                for rid in members:
                    tokens = head + [rng.randrange(4) for _ in range(rng.randrange(8))]
                    rows.append(tuple((rid, i, 0, tuple(tokens[:i+1]), (rid, i))
                                      for i in range(len(tokens)) if rng.random() < .95))
            rng.shuffle(rows)
            budget = rng.randrange(90)
            original, original_owners = select_blocks([row for r in rows for row in r], budget,
                'group-prefix-queue', order, groups)
            fast, fast_owners = select_group_candidate_rows(rows, budget, order, groups)
            self.assertEqual(list(fast.items()), list(original.items()))
            self.assertEqual(fast_owners, original_owners)

    def test_group_backup_accepts_all_experiment2_recovery_configurations(self):
        from failure_recovery.main import parse_args
        flags=['--backup-policy','group-prefix-queue','--cpu-kv-backup-bytes','1024']
        for strategy, order in [('equal','source'),('prefill-balanced','source'),('kv-aware','group-ratio')]:
            args=parse_args(flags+['--recovery-scheduler',strategy,'--recovery-order',order])
            self.assertEqual(args.backup_policy,'group-prefix-queue')

    def test_predicted_order_round_robins_target_queue_positions(self):
        rows=[SimpleNamespace(request_id=rid,prompt_token_ids=[i]*48,output_token_ids=[99])
              for i,rid in enumerate(('A','B','C','D','E','F'))]
        assigned={1:[dict(request_id='A',recovery_group='G0'),dict(request_id='B',recovery_group='G0')],
                  2:[dict(request_id='C',recovery_group='G1')],
                  3:[dict(request_id='D',recovery_group='G2'),dict(request_id='E',recovery_group='G2'),
                     dict(request_id='F',recovery_group='G2')]}
        with patch('failure_recovery.scheduling.assign_recovery_requests',return_value=assigned) as place, \
             patch('failure_recovery.scheduling.order_recovery_requests',side_effect=lambda items,*args:items):
            order,groups=predict_backup_queues(rows,[1,2,3])
        self.assertEqual(order,['A','C','D','B','E','F'])
        self.assertEqual(groups,{'G0':['A','B'],'G1':['C'],'G2':['D','E','F']})
        self.assertEqual([r['request_id'] for r in place.call_args.args[0]],list('ABCDEF'))
        self.assertEqual(place.call_args.args[0][0]['generated_token_ids'],[99])

    def test_chunked_common_prefix_matches_token_scan_at_boundaries(self):
        from failure_recovery.scheduling import _common_length
        for kind in (list,tuple):
            for length in (0,1,15,16,255,256,257,511,512,513,1024):
                left=kind([7]*length+[1,2]);right=kind([7]*length+[3,4])
                self.assertEqual(_common_length(left,right),length)
                self.assertEqual(_common_length(left,left),len(left))
                self.assertEqual(_common_length(left,left[:-1]),len(left)-1)
        self.assertEqual(_common_length([7,8,9],(7,8,10)),2)

    def test_chunked_prefix_keeps_placement_and_queue_order_exact(self):
        import random
        from failure_recovery import scheduling
        rng=random.Random(7)
        checkpoints=[dict(request_id=f'R{i}',prompt_token_ids=[i//4]*1024+
                         [rng.randrange(9) for _ in range(30+i)],generated_token_ids=[i]*i)
                     for i in range(24)]
        def plan():
            groups=scheduling.assign_kv_aware(checkpoints,[1,2,3],'resume')
            return {w:scheduling.order_recovery_requests(rows,'group-ratio','resume')
                    for w,rows in groups.items()}
        actual=plan()
        def slow(left,right):
            return next((i for i,(a,b) in enumerate(zip(left,right)) if a!=b),min(len(left),len(right)))
        with patch.object(scheduling,'_common_length',side_effect=slow):expected=plan()
        self.assertEqual(actual,expected)

    def test_prediction_cache_is_local_and_releases_references_even_on_error(self):
        from failure_recovery import scheduling
        left=[7]*700+[1];right=[7]*700+[2]
        with patch.object(scheduling,'_scan_common_length',wraps=scheduling._scan_common_length) as scan:
            with self.assertRaisesRegex(RuntimeError,'abort'):
                with scheduling.cache_prefix_comparisons():
                    self.assertEqual(scheduling._common_length(left,right),700)
                    self.assertEqual(scheduling._common_length(right,left),700)
                    self.assertEqual(scan.call_count,1)
                    raise RuntimeError('abort')
            self.assertIsNone(scheduling._PREFIX_CACHE.get())
            with scheduling.cache_prefix_comparisons():scheduling._common_length(left,right)
            self.assertEqual(scan.call_count,2)

    def test_exact_budget_cli_and_legacy_defaults(self):
        from failure_recovery.main import parse_args
        args=parse_args(['--backup-policy','prefix-first','--cpu-kv-backup-bytes','123456789'])
        self.assertEqual(args.cpu_kv_backup_bytes,123456789)
        self.assertEqual(args.recovery_mode,'resume')
        self.assertEqual(parse_args([]).backup_policy,'none')
        self.assertEqual(parse_args(['--cpu-kv-backup-gb','1']).backup_policy,'full')

    def test_eviction_is_published_before_slot_overwrite(self):
        a=SimpleNamespace(block_id=1,is_null=False,block_hash=b'a')
        b=SimpleNamespace(block_id=2,is_null=False,block_hash=b'b')
        request=SimpleNamespace(request_id='R',num_computed_tokens=32,num_tokens=33,block_hashes=[b'a',b'b'])
        events=[]
        manager=SimpleNamespace(get_blocks=lambda rid:SimpleNamespace(blocks=[[a,b]]),
            block_pool=SimpleNamespace(touch=lambda blocks:events.append('touch')))
        transfer=SimpleNamespace(size=1,block_bytes=1,signature='layout',epoch='pool',
            scheduler=SimpleNamespace(running=[request],requests={'R':request},kv_cache_manager=manager))
        backup=SourceKVBackup(transfer,'suffix-first')
        backup.index.reserve('61');backup.index.complete(['61'])
        backup.selected={'61':a};backup.owners={'R':{0}}
        def publish():
            events.append('invalidate');backup.updates({'R':'R'})
            self.assertEqual(backup.published_manifest('R')['blocks'],[])
        def copy(blocks,slots,to_cpu):
            self.assertEqual(events[0],'invalidate')
            self.assertEqual(blocks,[2]);self.assertEqual(slots,[0])
            self.assertEqual(backup.index.generations[0],2)
            events.append('copy');return dict(bytes=1,begin=None,end=None)
        transfer.copy=copy;backup.publish_invalidations=publish
        fake=SimpleNamespace(make_block_hash_with_group_id=lambda value,group:value)
        with patch.object(SourceKVBackup,'request_keys',return_value=['61','62']), \
             patch.dict(sys.modules,{'vllm.v1.core.kv_cache_utils':fake}):
            backup.updates({'R':'R'})
            backup.submit()
        self.assertEqual(events,['invalidate','touch','copy'])
        self.assertEqual(len(backup.index.entries),1)

    def test_inference_replay_does_not_reuse_cpu_operations_or_snapshot(self):
        import tempfile
        from failure_recovery.engine import PrefailureReplay,ReplayContext
        batch=[dict(scheduled_requests=[dict(request_id='R',scheduled_tokens=16)])]
        outputs=[SimpleNamespace(request_id='R',finished=False,outputs=[SimpleNamespace(token_ids=[7])])]
        native=SimpleNamespace(running=[],waiting=[],skipped_waiting=[],requests={})
        with tempfile.TemporaryDirectory() as directory:
            record=PrefailureReplay(ReplayContext('record',directory,inference_only=True),0)
            record.step(1,.1,.2,batch,outputs,cpu_ops=[['touch',[99]]])
            record.finish(native,{},1,.3,cpu_snapshot={'epoch':'old','requests':{}})
            self.assertFalse((Path(directory)/'worker_0.json').exists())
            record.close()
            saved=json.loads((Path(directory)/'worker_0.json').read_text())
            self.assertNotIn('cpu_ops',saved['steps'][0])
            self.assertNotIn('cpu_kv_snapshot',saved)
            replay=PrefailureReplay(ReplayContext('replay',directory,inference_only=True),0)
            replay.step(1,.1,.2,batch,outputs,cpu_ops=[['free',[123]]])
            self.assertTrue(replay.finish(native,{},1,.3,cpu_snapshot={'epoch':'new'})['prefailure_verified'])
            with self.assertRaisesRegex(ValueError,'cannot be mixed'):
                PrefailureReplay(ReplayContext('replay',directory),0)

    def test_inference_replay_checks_survivor_apc_and_eviction_state(self):
        import tempfile
        from failure_recovery.engine import PrefailureReplay,ReplayContext
        block=SimpleNamespace(block_id=0,block_hash=b'actual',block_hash_num_tokens=16,ref_cnt=0)
        pool=SimpleNamespace(blocks=[block],free_block_queue=SimpleNamespace(get_all_free_blocks=lambda:[block]))
        native=SimpleNamespace(running=[],waiting=[],skipped_waiting=[],requests={},
            kv_cache_manager=SimpleNamespace(block_pool=pool))
        with tempfile.TemporaryDirectory() as directory:
            record=PrefailureReplay(ReplayContext('record',directory,inference_only=True),1)
            record.finish(native,{},0,1.);record.close()
            block.block_hash=b'different'
            with self.assertRaisesRegex(RuntimeError,'survivor GPU cache'):
                PrefailureReplay(ReplayContext('replay',directory,inference_only=True),1).finish(native,{},0,1.)

    def test_inference_replay_cli_requires_complete_explicit_configuration(self):
        from failure_recovery.main import parse_args
        with patch.dict(os.environ,{'VLLM_BATCH_INVARIANT':'1'}):
            args=parse_args(['--inference-replay','record','--inference-replay-dir','/tmp/test-reference',
                             '--recovery-mode','resume'])
            self.assertEqual(args.inference_replay,'record')
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                parse_args(['--inference-replay','record','--recovery-mode','resume'])

    def test_replayed_step_releases_completed_dma_refs_before_native_forward(self):
        calls=[];ready=[False]
        event=SimpleNamespace(synchronize=lambda:(calls.append('wait'),ready.__setitem__(0,True)),
                              query=lambda:ready[0])
        block=SimpleNamespace(block_id=7)
        pool=SimpleNamespace(free_blocks=lambda blocks:calls.append('release'))
        transfer=SimpleNamespace(size=1,block_bytes=1,
            scheduler=SimpleNamespace(kv_cache_manager=SimpleNamespace(block_pool=pool)))
        backup=SourceKVBackup(transfer);backup.index.reserve('key')
        backup.jobs.append(dict(keys=['key'],blocks=[block],bytes=1,end=event,
            begin=SimpleNamespace(elapsed_time=lambda end:1.)))
        backup.before_replayed_step()
        self.assertEqual(calls,['wait','release'])
        self.assertEqual(backup.index.ref('key')['cpu_slot'],0)
        self.assertFalse(backup.jobs)
        self.assertFalse(backup.operations)


class ManifestDeltaTests(unittest.TestCase):
    def make_backup(self, policy='suffix-first', capacity=128, mode='delta', oracle=True):
        scheduler=SimpleNamespace(requests={},running=[],kv_cache_manager=SimpleNamespace(
            block_pool=SimpleNamespace(touch=lambda blocks:None,free_blocks=lambda blocks:None),
            get_blocks=lambda rid:SimpleNamespace(blocks=[scheduler.requests[rid].gpu_blocks])))
        transfer=SimpleNamespace(size=capacity,block_bytes=1,signature='layout',epoch='epoch',
            registered=set(),REGISTER_CHUNK=64,scheduler=scheduler,events=[],profiler=WallProfile(True))
        def copy(block_ids,slots,to_cpu):
            event=SimpleNamespace(ready=False,queries=0)
            def query():event.queries+=1;return event.ready
            event.query=query;event.synchronize=lambda:None
            transfer.events.append(event)
            return dict(bytes=len(slots),begin=SimpleNamespace(elapsed_time=lambda end:1.),end=event)
        transfer.copy=copy
        backup=SourceKVBackup(transfer,policy,mode,oracle,
            queue_config=dict(survivors=[1,2,3]) if policy in QUEUE_BACKUP_POLICIES else None)
        wire={}
        def publish():
            for update in backup.updates({rid:rid for rid in scheduler.requests}):
                rid=update['request_id'];entry=wire.setdefault(rid,{})
                if 'manifest_delta' in update:apply_manifest_delta(entry,update['manifest_delta'])
                else:entry.update({k:v for k,v in update.items() if k!='request_id'})
            for rid in wire.keys()-scheduler.requests.keys():del wire[rid]
        backup.publish_invalidations=publish
        return backup,wire,publish

    @staticmethod
    def request(rid, count, shared=2):
        from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
        hashes=[(f'shared_{i}' if i<shared else f'{rid}_{i}').encode() for i in range(count)]
        return SimpleNamespace(request_id=rid,num_tokens=count*16+1,num_computed_tokens=count*16,
            prompt_token_ids=[(i if i<shared else 1000+sum(map(ord,rid))*100+i)
                              for i in range(count) for _ in range(16)],output_token_ids=[99],
            block_hashes=hashes,gpu_blocks=[SimpleNamespace(block_id=i,is_null=False,
                block_hash=make_block_hash_with_group_id(h,0)) for i,h in enumerate(hashes)])

    def test_suffix_slide_sends_one_add_one_remove_without_full_rebuild(self):
        backup,wire,publish=self.make_backup(oracle=False)
        request=self.request('R',101);backup.transfer.scheduler.requests={'R':request}
        keys=backup.request_keys(request)
        for key in keys:backup.index.reserve(key)
        backup.index.complete(keys);backup.owners={'R':set(range(100))};publish()
        new={'R':set(range(1,101))};backup.mark_owners(new);backup.owners=new;backup.dirty=True
        with patch.object(backup,'manifest',side_effect=AssertionError('full rebuild')):
            updates=backup.updates({'R':'R'})
        delta=updates[0]['manifest_delta']
        self.assertEqual(delta['remove'],[0]);self.assertEqual(len(delta['add']),1)
        self.assertEqual(delta['add'][0]['logical_block'],100)
        apply_manifest_delta(wire['R'],delta)
        self.assertEqual(materialize_manifest(wire['R']),backup.manifest(request))

    def test_forecast_deducts_ready_cpu_prefix_but_not_pending_copy(self):
        backup,_,_=self.make_backup('group-prefix-queue',capacity=8,oracle=False)
        request=self.request('A',2)
        backup.transfer.scheduler.requests={'A':request}
        backup.transfer.scheduler.running=[request]
        backup.queue_config=dict(survivors=[1,2,3],strategy='prefill-balanced',order='source')
        with patch('failure_recovery.cpu_kv.predict_backup_queues',wraps=predict_backup_queues) as predict:
            backup.submit()
            self.assertEqual(predict.call_args.kwargs['ready_prefix_tokens'],{'A':0})
            backup.step=16
            backup.submit()
            self.assertEqual(predict.call_args.kwargs['ready_prefix_tokens'],{'A':0})
            for event in backup.transfer.events:event.ready=True
            backup.poll()
            backup.step=32
            backup.submit()
            self.assertEqual(predict.call_args.kwargs['ready_prefix_tokens'],{'A':32})

    def test_delta_rejects_gap_epoch_and_duplicate_before_mutating_directory(self):
        backup,wire,publish=self.make_backup(oracle=False)
        request=self.request('R',3);backup.transfer.scheduler.requests={'R':request};publish()
        entry=wire['R'];before=dict(entry,blocks_by_position=dict(entry['blocks_by_position']))
        base=dict(base_version=1,version=2,epoch='epoch',signature='layout',remove=[],add=[],
            start_block=0,end_block=0,unpublished_ready_blocks=0)
        for change in [dict(version=3),dict(base_version=0),dict(epoch='foreign'),
                       dict(remove=[0]),dict(end_block=1),dict(start_block=-1)]:
            with self.subTest(change=change),self.assertRaises(RuntimeError):
                apply_manifest_delta(entry,dict(base,**change))
            self.assertEqual(entry,before)

    def test_ready_holes_and_shared_hash_notify_each_owner(self):
        for policy in ('full','prefix-first','suffix-first','request-fifo','group-prefix-queue',
                       'group-prefix-priority','recovery-queue-fifo'):
            backup,wire,publish=self.make_backup(policy)
            requests={rid:self.request(rid,5) for rid in ('A','B')}
            backup.transfer.scheduler.requests=requests
            backup.owners={rid:set(range(5)) for rid in requests};publish()
            all_keys=set(key for r in requests.values() for key in backup.request_keys(r))
            for key in sorted(all_keys):backup.index.reserve(key)
            for rid in requests:
                keys=backup.request_keys(requests[rid])
                backup.index.complete([keys[0],keys[3],keys[4]])
                backup.mark_keys([keys[0],keys[3],keys[4]])
            backup.dirty=True;publish()
            for rid,r in requests.items():self.assertEqual(materialize_manifest(wire[rid]),backup.manifest(r))
            self.assertEqual(len(backup.locations[backup.request_keys(requests['A'])[0]]),2)
            for r in requests.values():
                keys=backup.request_keys(r);backup.index.complete(keys[1:3]);backup.mark_keys(keys[1:3])
            backup.dirty=True;publish()
            for rid,r in requests.items():self.assertEqual(materialize_manifest(wire[rid]),backup.manifest(r))

    def test_fixed_event_replay_matches_legacy_slots_manifests_and_pending_fault(self):
        import random
        for policy in ('full','prefix-first','suffix-first','request-fifo','group-prefix-queue',
                       'group-prefix-priority','recovery-queue-fifo'):
            rng=random.Random(17)
            delta,wire,publish=self.make_backup(policy,capacity=19)
            legacy,old_wire,old_publish=self.make_backup(policy,capacity=19,mode='legacy')
            for step in range(160):
                requests={rid:self.request(rid,3+step//11+index) for index,rid in enumerate(('A','B','C'))}
                if step%13==0:requests.pop('B')
                for r in requests.values():r.num_computed_tokens=max(0,len(r.block_hashes)-rng.randrange(3))*16
                running=[r for r in requests.values() if rng.random()>.2]
                for backup,pub in ((legacy,old_publish),(delta,publish)):
                    backup.transfer.scheduler.requests=requests
                    backup.transfer.scheduler.running=running
                    for event in backup.transfer.events[:-1] if step%3 else backup.transfer.events:event.ready=True
                    backup.poll();pub();backup.submit()
                self.assertEqual(delta.index.entries,legacy.index.entries,(policy,step))
                self.assertEqual(delta.index.generations,legacy.index.generations)
                self.assertEqual(delta.index.free,legacy.index.free)
                self.assertEqual(delta.owners,legacy.owners)
                self.assertEqual(delta.operations,legacy.operations)
                self.assertEqual(delta.submitted_bytes,legacy.submitted_bytes)
                for rid in requests:self.assertEqual(materialize_manifest(wire[rid]),old_wire[rid],(policy,step,rid))
            publish();old_publish()
            queries=[event.queries for event in delta.transfer.events]
            checkpoint=delta.freeze(list(requests));old=legacy.freeze(list(requests))
            self.assertEqual(checkpoint['requests'],old['requests'])
            self.assertEqual(checkpoint['slot_directory'],old['slot_directory'])
            self.assertEqual(queries,[event.queries for event in delta.transfer.events])
            self.assertLessEqual(len(delta.index.entries),19)


class RetainActivePoolTests(unittest.TestCase):
    """容量满时必须跳过新备份，不能靠撤销活跃请求的 READY 内容腾空间。"""
    def make_backup(self, policy='request-fifo', capacity=4):
        backup,wire,publish=ManifestDeltaTests().make_backup(policy,capacity,oracle=True)
        backup.pool_policy='retain-active'
        return backup,wire,publish

    def step(self, backup, publish, requests, running=None, complete=True):
        scheduler=backup.transfer.scheduler
        scheduler.requests={r.request_id:r for r in requests}
        scheduler.running=list(requests if running is None else running)
        backup.submit()
        if complete:
            for event in backup.transfer.events:event.ready=True
            backup.poll()
        publish()
        self.assertEqual(backup.priority_evicted_blocks,0)
        self.assertLessEqual(len(backup.index.entries),backup.index.capacity)

    def test_reranking_does_not_replace_active_backups(self):
        for policy in ('request-fifo','prefix-first','group-prefix-queue',
                       'group-prefix-priority','recovery-queue-fifo'):
            with self.subTest(policy=policy):
                backup,wire,publish=self.make_backup(policy)
                a=ManifestDeltaTests.request('A',4,shared=0)
                b=ManifestDeltaTests.request('B',4,shared=0)
                self.step(backup,publish,[a,b])
                original={key:tuple(entry) for key,entry in backup.index.entries.items()}
                copied=backup.submitted_bytes
                for _ in range(4):
                    backup.prediction_cache=(None,['B','A'],{})
                    self.step(backup,publish,[b,a])
                    self.assertEqual(original,{key:tuple(entry) for key,entry in backup.index.entries.items()})
                    self.assertEqual(copied,backup.submitted_bytes)
                self.assertEqual(backup.retired_blocks,0)

    def test_waiting_request_keeps_its_checkpoint(self):
        backup,_,publish=self.make_backup()
        a=ManifestDeltaTests.request('A',4,shared=0)
        b=ManifestDeltaTests.request('B',4,shared=0)
        self.step(backup,publish,[a,b])
        self.step(backup,publish,[a,b],running=[b])
        self.assertEqual(len(backup.manifest(a)['blocks']),4)
        self.assertEqual(len(backup.manifest(b)['blocks']),0)
        self.assertEqual(backup.submitted_bytes,4)

    def test_shared_blocks_outlive_first_owner_and_slots_are_reused_after_finish(self):
        backup,wire,publish=self.make_backup()
        a=ManifestDeltaTests.request('A',4,shared=2)
        b=ManifestDeltaTests.request('B',4,shared=2)
        self.step(backup,publish,[a])
        self.step(backup,publish,[a,b])
        self.assertEqual(len(backup.manifest(b)['blocks']),2)
        self.assertEqual(backup.submitted_bytes,4)  # 新请求引用共享前缀不做 D2H。
        self.step(backup,publish,[b])
        self.assertEqual(len(backup.manifest(b)['blocks']),4)
        self.assertEqual(backup.retired_blocks,2)
        self.assertEqual(backup.submitted_bytes,6)
        self.step(backup,publish,[])
        self.assertFalse(backup.index.entries)
        self.assertEqual(backup.retired_blocks,6)

    def test_pending_orphan_is_not_reused_until_copy_completes(self):
        backup,_,publish=self.make_backup(capacity=2)
        a=ManifestDeltaTests.request('A',2,shared=0)
        b=ManifestDeltaTests.request('B',2,shared=0)
        self.step(backup,publish,[a],complete=False)
        keys=set(backup.index.entries)
        self.step(backup,publish,[b],complete=False)
        self.assertEqual(set(backup.index.entries),keys)
        self.assertEqual(backup.submitted_bytes,2)
        for event in backup.transfer.events:event.ready=True
        backup.poll()
        self.step(backup,publish,[b])
        self.assertFalse(keys & backup.index.entries.keys())
        self.assertEqual(backup.submitted_bytes,4)
        self.assertTrue(all(g==2 for g in backup.index.generations.values()))

    def test_normalized_prefix_reselects_when_finished_request_releases_capacity(self):
        backup,_,publish=self.make_backup('prefix-first',capacity=2)
        a=ManifestDeltaTests.request('A',2,shared=0)
        b=ManifestDeltaTests.request('B',2,shared=0)
        scheduler=backup.transfer.scheduler
        scheduler.normalized_backup_candidates=True
        for request in (a,b):
            keys=backup.request_keys(request)
            request.kv_backup_candidates=tuple((request.request_id,i,2,key,block)
                for i,(key,block) in enumerate(zip(keys,request.gpu_blocks)))
        self.step(backup,publish,[a])
        self.step(backup,publish,[a,b],running=[b])
        self.step(backup,publish,[b])
        self.assertEqual(len(backup.manifest(b)['blocks']),2)
        self.assertEqual(backup.retired_blocks,2)

    def test_shared_group_seed_preserves_private_backup_and_adds_zero_cost_aliases(self):
        a=ManifestDeltaTests.request('A',4,shared=2)
        b=ManifestDeltaTests.request('B',4,shared=2)
        keys=SourceKVBackup.request_keys(a)
        rows=tuple(tuple((r.request_id,i,4,key,block) for i,(key,block) in
            enumerate(zip(SourceKVBackup.request_keys(r),r.gpu_blocks))) for r in (a,b))
        selected=dict(zip(keys,a.gpu_blocks))
        owners={'A':set(range(4))}
        picked,covered=select_group_candidate_rows(rows,4,['B','A'],{'G':['A','B']},selected,owners)
        self.assertEqual(set(picked),set(keys))
        self.assertEqual(covered,{'A':set(range(4)),'B':{0,1}})


class BackgroundBackupTests(unittest.TestCase):
    """用可控 Event 验证并发协议，而非用 sleep 猜测 GPU 是否复制完成。"""
    @staticmethod
    def fixture(policy='prefix-first', capacity=4, mode='delta', model_executor=None):
        class Event:
            ready=False
            def record(self):pass
            def query(self):return self.ready
            def synchronize(self):self.ready=True
            def elapsed_time(self, end):return 1.
        request=ManifestDeltaTests.request('A',2)
        for block in request.gpu_blocks:block.ref_cnt=1
        requests={'A':request}
        scheduler=SimpleNamespace(requests=requests,running=[request])
        def touch(blocks):
            assert threading.current_thread() is threading.main_thread()
            for block in blocks:block.ref_cnt+=1
        def release(blocks):
            assert threading.current_thread() is threading.main_thread()
            for block in blocks:block.ref_cnt-=1
        scheduler.kv_cache_manager=SimpleNamespace(
            get_blocks=lambda rid:SimpleNamespace(blocks=[requests[rid].gpu_blocks]),
            block_pool=SimpleNamespace(touch=touch,free_blocks=release))
        transfer=SimpleNamespace(size=capacity,block_bytes=1,scheduler=scheduler,
            epoch='pool',signature='layout',registered=set(),REGISTER_CHUNK=64,
            profiler=WallProfile(True),views=[],torch=SimpleNamespace(cuda=SimpleNamespace(Event=Event)),
            copies=[],hook=None)
        def copy(blocks,slots,to_cpu,producer_event=None,commit_lock=None,cancelled=None):
            with commit_lock:
                if cancelled.is_set():
                    from concurrent.futures import CancelledError
                    raise CancelledError()
                if transfer.hook:transfer.hook(blocks,slots)
                job=dict(bytes=len(slots),begin=Event(),end=Event())
                transfer.copies.append(job)
                return job
        transfer.copy=copy
        wire={}
        def publish(updates,recovery_plan=None,profiler=None):
            for update in updates:
                entry=wire.setdefault(update['request_id'],{})
                if 'manifest_delta' in update:apply_manifest_delta(entry,update['manifest_delta'])
                else:entry.update(update)
        backup=BackgroundKVBackup(transfer,policy,manifest_mode=mode,ids={'A':'A'},publish=publish,
            model_executor=model_executor,
            queue_config=dict(survivors=[1,2,3]) if policy in QUEUE_BACKUP_POLICIES else None)
        return backup,transfer,request,wire

    def wait_for(self,predicate,timeout=3):
        limit=time.monotonic()+timeout
        while not predicate():
            if time.monotonic()>limit:self.fail('Background worker did not reach expected state')
            threading.Event().wait(.002)

    def test_forward_submission_wakes_backup_without_waiting_for_forward_result(self):
        for inject_failure in (False, True):
            with self.subTest(inject_failure=inject_failure):
                original = lambda: 'forward submitted'
                executor = SimpleNamespace(execute_model=original)
                backup, transfer, request, _ = self.fixture(model_executor=executor)
                try:
                    backup.submit()
                    self.wait_for(lambda: backup.background_profile.counters.get('forward_priority_waits') == 1)
                    self.assertFalse(transfer.copies)
                    if inject_failure:
                        frozen = backup.freeze(['A'])
                        self.assertFalse(frozen['requests']['A']['blocks'])
                    else:
                        self.assertEqual(executor.execute_model(), 'forward submitted')
                        self.wait_for(lambda: len(transfer.copies) == 1)
                finally:
                    backup.close()
                if inject_failure:
                    self.assertFalse(transfer.copies)
                self.assertIs(executor.execute_model, original)
                self.assertTrue(all(b.ref_cnt == 1 for b in request.gpu_blocks))

    def test_ready_plan_is_frozen_with_completed_step_and_not_resent_every_step(self):
        for policy in ('group-prefix-queue','request-fifo'):
            with self.subTest(policy=policy):
                backup,transfer,request,_=self.fixture(policy=policy)
                # FIFO 和共享组都必须在后台准备恢复计划。
                backup.core.queue_config=dict(survivors=[1,2,3],strategy='prefill-balanced',order='source')
                sent=[]
                publish=backup.publish
                def capture(updates,recovery_plan=None,profiler=None):
                    if recovery_plan is not None:
                        sent.append(recovery_plan)
                    publish(updates,recovery_plan,profiler)
                backup.publish=capture
                try:
                    backup.submit()
                    self.wait_for(lambda:len(transfer.copies)==1)
                    self.assertIsNone(backup.completed_recovery_plan)
                    self.assertFalse(sent)
                    transfer.copies[0]['end'].ready=True
                    self.wait_for(lambda:backup.completed_step==1)
                    self.assertEqual(sent[0]['request_ids'],['A'])
                    request.output_token_ids.append(100)
                    request.num_tokens+=1
                    request.num_computed_tokens+=1
                    backup.submit()
                    self.wait_for(lambda:backup.completed_step==2)
                    self.assertEqual(len(sent),1)
                    frozen=backup.freeze(['A'])
                    self.assertEqual(frozen['recovery_plan']['backup_step'],2)
                    self.assertEqual(frozen['recovery_plan']['forecast_step'],1)
                    self.assertEqual(frozen['recovery_plan']['version'],1)
                finally:
                    backup.close()

    def test_invalidation_during_selection_cannot_publish_future_plan(self):
        backup,_,_,_=self.fixture(policy='group-prefix-queue')
        try:
            backup.core.step=2
            backup.processed_step=1
            with patch.object(backup.core,'take_recovery_plan',side_effect=AssertionError('early plan')):
                backup._publish()
            self.assertIsNone(backup.completed_recovery_plan)
            self.assertEqual(backup.completed_step,0)
        finally:
            backup.close()

    def test_waiting_allocation_keeps_idle_leases_on_running_requests(self):
        backup, transfer, request, _ = self.fixture()
        request.status = SimpleNamespace(name='RUNNING')
        try:
            backup.submit()
            self.wait_for(lambda: transfer.copies)
            transfer.copies[0]['end'].ready = True
            self.wait_for(lambda: backup.completed_step == 1)
            backup.poll()
            lease = backup.request_states['A'].lease
            self.assertEqual(lease.users, 1)
            backup.poll(reclaim_idle=True, keep_running=True)
            self.assertEqual(lease.users, 1)
            request.status.name = 'PREEMPTED'
            backup.poll(reclaim_idle=True, keep_running=True)
            self.assertEqual(lease.users, 0)
        finally:
            backup.close()

    def test_native_v2_queues_sample_output_before_waking_backup(self):
        from vllm.v1.worker.gpu.async_utils import AsyncOutput

        for policy in ('prefix-first', 'request-fifo', 'group-prefix-queue',
                       'group-prefix-priority', 'recovery-queue-fifo'):
            with self.subTest(policy=policy):
                output = AsyncOutput.__new__(AsyncOutput)
                output.get_output = lambda: 'sampled'
                sample = lambda: output
                worker = SimpleNamespace(use_v2_model_runner=True, sample_tokens=sample)
                executor = SimpleNamespace(execute_model=lambda _: None,
                                           driver_worker=SimpleNamespace(worker=worker))
                backup, transfer, _, _ = self.fixture(policy=policy, model_executor=executor)
                try:
                    backup.submit()
                    self.wait_for(lambda: backup.background_profile.counters.get('forward_priority_waits') == 1)
                    executor.execute_model(SimpleNamespace(total_num_scheduled_tokens=1))
                    self.assertEqual(backup.submitted_forward_step, 0)
                    self.assertFalse(transfer.copies)
                    self.assertEqual(worker.sample_tokens().get_output(), 'sampled')
                    self.wait_for(lambda: transfer.copies)
                    self.assertEqual(backup.submitted_forward_step, 2)
                finally:
                    backup.close()
                self.assertIs(worker.sample_tokens, sample)

    def test_confirmed_idle_allows_backup_without_a_new_forward(self):
        executor = SimpleNamespace(execute_model=lambda: None)
        backup, transfer, _, _ = self.fixture(model_executor=executor)
        try:
            backup.submit()
            self.wait_for(lambda: backup.background_profile.counters.get('forward_priority_waits') == 1)
            self.assertFalse(transfer.copies)
            backup.set_foreground_idle(True)
            self.wait_for(lambda: len(transfer.copies) == 1)
            self.assertEqual(backup.submitted_forward_step, 0)
            backup.set_foreground_idle(False)
            transfer.copies[0]['end'].ready = True
            self.wait_for(lambda: backup.completed_step == 1)
        finally:
            backup.close()

    def test_page_append_reuses_idle_lease_but_keeps_an_inflight_snapshot_immutable(self):
        for finished in (False,True):
            with self.subTest(finished=finished):
                backup, transfer, req, wire = self.fixture()
                transfer.append_only_tables = {'A': req.gpu_blocks}
                try:
                    backup.submit()
                    self.wait_for(lambda: transfer.copies)
                    old = backup.request_states['A'].lease
                    if finished:
                        transfer.copies[0]['end'].ready = True
                        self.wait_for(lambda: backup.completed_step == 1)
                    full = ManifestDeltaTests.request('A',3)
                    page = full.gpu_blocks[-1]
                    page.ref_cnt = 1
                    req.gpu_blocks.append(page)
                    req.block_hashes.append(full.block_hashes[-1])
                    req.num_computed_tokens += 16
                    req.num_tokens += 16
                    backup.submit()
                    current = backup.request_states['A'].lease
                    if finished:
                        self.assertIs(current,old)
                        self.assertEqual(backup.profiler.counters['snapshot_appended_leases'],1)
                        self.assertEqual(backup.profiler.counters['snapshot_gpu_pages_scanned'],3)
                    else:
                        self.assertIsNot(current,old)
                        self.assertEqual(len(old.blocks),2)
                        transfer.copies[0]['end'].ready = True
                    self.wait_for(lambda: len(transfer.copies) == 2)
                    transfer.copies[1]['end'].ready = True
                    self.wait_for(lambda: backup.completed_step == 2)
                    self.assertEqual(len(wire['A']['blocks_by_position']),3)
                finally:
                    backup.close()
                self.assertTrue(all(b.ref_cnt==1 for b in req.gpu_blocks))

    def test_slow_planner_uses_fixed_snapshot_without_blocking_next_steps_or_freeze(self):
        entered,proceed=threading.Event(),threading.Event()
        observed=[]
        def predict(requests,*args,**kwargs):
            entered.set();proceed.wait(3)
            observed.append((tuple(requests[0].output_token_ids),threading.current_thread().name))
            return ['A'],{'G':['A']},{'version':1,'request_ids':['A']}
        with patch('failure_recovery.cpu_kv.predict_backup_queues',side_effect=predict):
            backup,transfer,request,wire=self.fixture('group-prefix-queue')
            try:
                backup.submit();self.assertTrue(entered.wait(2))
                request.output_token_ids.append(123);request.num_tokens+=1;request.num_computed_tokens+=1
                backup.submit();backup.submit()
                self.assertEqual(backup.coalesced,1)
                self.assertEqual(backup.pending.qsize(),1)
                self.assertTrue(all(b.ref_cnt==2 for b in request.gpu_blocks))
                frozen=backup.freeze(['A'])
                self.assertEqual(frozen['requests']['A']['blocks'],[])
                self.assertFalse(proceed.is_set())
            finally:
                proceed.set();backup.close()
            self.assertEqual(observed,[((99,),'kv-backup')])
            self.assertEqual(transfer.copies,[])
            self.assertTrue(all(b.ref_cnt==1 for b in request.gpu_blocks))

    def test_pending_dma_cannot_become_usable_during_fault_cleanup(self):
        backup,transfer,request,wire=self.fixture()
        try:
            backup.submit();self.wait_for(lambda:transfer.copies)
            frozen=backup.freeze(['A'])
            self.assertEqual(frozen['requests']['A']['blocks'],[])
            self.assertEqual(frozen['slot_directory'],{})
        finally:backup.close()
        self.assertEqual(materialize_manifest(wire['A'])['blocks'],[])
        self.assertEqual(frozen['requests']['A']['blocks'],[])
        self.assertTrue(all(b.ref_cnt==1 for b in request.gpu_blocks))

    def test_ready_backup_can_lag_and_missing_tail_is_reported_per_request(self):
        backup,transfer,request,wire=self.fixture()
        proceed=threading.Event()
        try:
            backup.submit();self.wait_for(lambda:transfer.copies)
            transfer.copies[0]['end'].ready=True
            self.wait_for(lambda:len(wire['A'].get('blocks_by_position',{}))==2)
            request.num_computed_tokens+=2;request.num_tokens+=2
            request.output_token_ids.extend([100,101])
            entered=threading.Event();original=backup._prepare
            def slow(snapshot):
                entered.set();proceed.wait(3);original(snapshot)
            backup._prepare=slow
            backup.submit();self.assertTrue(entered.wait(2));backup.submit()
            frozen=backup.freeze(['A']);value=frozen['requests']['A']
            self.assertEqual(len(value['blocks']),2)
            self.assertEqual(value['backup_snapshot_step'],1)
            self.assertEqual(value['backup_lag_steps'],2)
            self.assertEqual(value['missing_computed_tokens'],2)
            self.assertEqual(value['blocks'],materialize_manifest(wire['A'])['blocks'])
        finally:proceed.set();backup.close()
        self.assertTrue(all(b.ref_cnt==1 for b in request.gpu_blocks))

    def test_background_error_reaches_foreground_and_releases_all_snapshot_references(self):
        with patch('failure_recovery.cpu_kv.predict_backup_queues',side_effect=ValueError('bad plan')):
            backup,transfer,request,wire=self.fixture('group-prefix-queue')
            backup.submit();self.wait_for(lambda:backup.error is not None)
            with self.assertRaisesRegex(RuntimeError,'Background KV backup failed'):backup.poll()
            with self.assertRaisesRegex(RuntimeError,'Background KV backup failed'):backup.close()
            self.assertTrue(all(b.ref_cnt==1 for b in request.gpu_blocks))

    def test_slot_reuse_revokes_published_reference_before_background_write(self):
        backup,transfer,request,wire=self.fixture('request-fifo',capacity=1)
        new=ManifestDeltaTests.request('B',2,shared=0)
        new.arrival_time=-1
        for block in new.gpu_blocks:block.block_id+=10;block.ref_cnt=1
        try:
            backup.submit();self.wait_for(lambda:transfer.copies)
            transfer.copies[0]['end'].ready=True
            self.wait_for(lambda:len(wire['A'].get('blocks_by_position',{}))==1)
            old=wire['A']['blocks_by_position'][0]
            backup.ids['B']='B'
            transfer.scheduler.requests['B']=new;transfer.scheduler.running.append(new)
            seen=[]
            def before_copy(blocks,slots):
                self.assertEqual(wire['A']['blocks_by_position'],{})
                self.assertEqual(slots,[old['cpu_slot']]);seen.append(True)
            transfer.hook=before_copy
            backup.submit();self.wait_for(lambda:len(transfer.copies)==2)
            self.assertEqual(seen,[True])
            frozen=backup.freeze(['A','B'])
            self.assertEqual(frozen['slot_directory'],{})
        finally:backup.close()
        self.assertTrue(all(b.ref_cnt==1 for r in (request,new) for b in r.gpu_blocks))

    def test_unchanged_input_reuses_prediction_and_candidate_rows_across_steps(self):
        backup,transfer,request,wire=self.fixture('group-prefix-queue')
        try:
            backup.submit();self.wait_for(lambda:transfer.copies)
            transfer.copies[0]['end'].ready=True
            self.wait_for(lambda:backup.completed_step==1)
            backup.submit();self.wait_for(lambda:backup.processed_step==2)
            self.assertEqual(backup.core.prediction_calls,1)
            self.assertEqual(backup.background_profile.counters['group_selection_reused'],1)
            self.assertEqual(backup.background_profile.counters['backup_candidate_rows_built'],2)
            self.wait_for(lambda:backup.completed_step==2)
            value=backup.freeze(['A'])['requests']['A']
            self.assertEqual(value['backup_lag_steps'],0)
            self.assertEqual(value['last_kv_copy_snapshot_step'],1)
        finally:backup.close()

    def test_group_backup_keeps_priority_between_prediction_refreshes(self):
        backup, transfer, request, _ = self.fixture('group-prefix-queue')
        try:
            backup.submit()
            self.wait_for(lambda: transfer.copies)
            transfer.copies[0]['end'].ready = True
            self.wait_for(lambda: backup.completed_step == 1)
            request.output_token_ids.append(17)
            request.num_tokens += 1
            backup.submit()
            self.wait_for(lambda: backup.completed_step == 2)
            self.assertEqual(backup.core.prediction_calls, 1)
            self.assertEqual(len(transfer.copies), 1)
            for step in range(3, GROUP_PLAN_REFRESH_STEPS + 2):
                backup.submit()
                self.wait_for(lambda: backup.completed_step == step)
            self.assertEqual(backup.core.prediction_calls, 2)
            self.assertEqual(len(transfer.copies), 1)
        finally:
            backup.close()

    def test_retain_active_full_pool_does_not_block_lease_reclamation(self):
        backup,transfer,a,_=self.fixture('prefix-first',capacity=2)
        backup.core.pool_policy='retain-active'
        b=ManifestDeltaTests.request('B',2,shared=0)
        for block in b.gpu_blocks:
            block.ref_cnt=1
            block.block_id+=2
        try:
            backup.submit()
            self.wait_for(lambda:len(transfer.copies)==1)
            transfer.copies[0]['end'].ready=True
            self.wait_for(lambda:backup.completed_step==1)
            backup.poll()
            transfer.scheduler.requests['B']=b
            backup.ids['B']='B'
            transfer.scheduler.running=[b]
            backup.submit()
            self.wait_for(lambda:backup.completed_step==2)
            # 前台平时缓存页表引用；只有分配压力触发时才要求归还空闲引用。
            backup.poll(reclaim_idle=True)
            self.assertEqual(len(transfer.copies),1)
            self.assertEqual(backup.core.priority_evicted_blocks,0)
            self.assertTrue(all(block.ref_cnt==1 for r in (a,b) for block in r.gpu_blocks))
            self.assertFalse(backup.held_blocks)
        finally:
            backup.close()

    def test_group_backup_admits_new_requests_between_plan_refreshes(self):
        backup, transfer, _, wire = self.fixture('group-prefix-queue', capacity=3)
        new = ManifestDeltaTests.request('B', 1, shared=0)
        new.gpu_blocks[0].block_id = 10
        new.gpu_blocks[0].ref_cnt = 1
        try:
            backup.submit()
            self.wait_for(lambda: transfer.copies)
            transfer.copies[0]['end'].ready = True
            self.wait_for(lambda: backup.completed_step == 1)
            backup.ids['B'] = 'B'
            transfer.scheduler.requests['B'] = new
            transfer.scheduler.running.append(new)
            backup.submit()
            self.wait_for(lambda: len(transfer.copies) == 2)
            transfer.copies[1]['end'].ready = True
            self.wait_for(lambda: backup.completed_step == 2)
            self.assertEqual(backup.core.prediction_calls, 1)
            self.assertEqual(len(wire['A']['blocks_by_position']), 2)
            self.assertEqual(len(wire['B']['blocks_by_position']), 1)
        finally:
            backup.close()

    def test_legacy_manifest_still_publishes_ready_bytes_with_background_protection(self):
        backup,transfer,request,wire=self.fixture(mode='legacy')
        try:
            backup.submit();self.wait_for(lambda:transfer.copies)
            transfer.copies[0]['end'].ready=True
            self.wait_for(lambda:len(wire['A'].get('blocks',[]))==2)
            frozen=backup.freeze(['A'])
            self.assertEqual(frozen['requests']['A']['blocks'],wire['A']['blocks'])
            self.assertEqual(frozen['requests']['A']['version'],wire['A']['version'])
        finally:backup.close()

    def test_prefix_reuses_selection_for_progress_only_but_replans_on_page_change(self):
        backup, transfer, request, wire = self.fixture()
        try:
            backup.submit()
            self.wait_for(lambda: len(transfer.copies) == 1)
            transfer.copies[0]['end'].ready = True
            self.wait_for(lambda: backup.completed_step == 1)

            request.output_token_ids.append(100)
            request.num_tokens += 1
            request.num_computed_tokens += 1
            backup.submit()
            self.wait_for(lambda: backup.completed_step == 2)
            self.assertEqual(backup.core.selection_calls, 1)
            self.assertEqual(backup.last_profile['counters']['prefix_selection_reused'], 1)

            # 相同请求还在运行，但第二页已从原生页表移除。
            request.gpu_blocks.pop()
            backup.submit()
            self.wait_for(lambda: backup.completed_step == 3)
            self.assertEqual(backup.core.selection_calls, 2)
            self.assertEqual(list(wire['A']['blocks_by_position']), [0])
        finally:
            backup.close()

    def test_coalesced_changes_keep_new_request_and_release_retired_pages_after_dma(self):
        backup, transfer, request, wire = self.fixture()
        new = ManifestDeltaTests.request('B', 2, shared=0)
        for block in new.gpu_blocks:
            block.block_id += 10
            block.ref_cnt = 1
        try:
            backup.submit()
            self.wait_for(lambda: len(transfer.copies) == 1)
            backup.ids['B'] = 'B'
            scheduler = transfer.scheduler
            scheduler.requests['B'] = new
            scheduler.running = [new]
            del scheduler.requests['A']
            # 原生请求 A 已退出，仍在复制的旧页只能由备份引用保住。
            for block in request.gpu_blocks:
                block.ref_cnt -= 1
            backup.submit()
            backup.submit()
            backup.poll()
            self.assertEqual(backup.coalesced, 1)
            self.assertTrue(all(b.ref_cnt == 1 for b in request.gpu_blocks))
            transfer.copies[0]['end'].ready = True
            self.wait_for(lambda: len(transfer.copies) == 2)
            backup.poll()
            self.assertTrue(all(b.ref_cnt == 0 for b in request.gpu_blocks))
            self.assertEqual(set(backup.snapshot_scheduler.requests), {'B'})
            transfer.copies[1]['end'].ready = True
            self.wait_for(lambda: len(wire['B'].get('blocks_by_position', {})) == 2)
        finally:
            backup.close()
        self.assertTrue(all(b.ref_cnt == 1 for b in new.gpu_blocks))


    def test_reclaim_drops_idle_leases_but_leaves_pending_dma_pinned(self):
        backup, transfer, request, _ = self.fixture()
        try:
            backup.submit()
            self.wait_for(lambda: len(transfer.copies) == 1)
            backup.cancel_unsubmitted()
            backup.poll(reclaim_idle=True)
            self.assertTrue(all(b.ref_cnt == 2 for b in request.gpu_blocks))
            self.assertEqual(backup.cancelled_snapshots, 0)
            transfer.copies[0]['end'].ready = True
            self.wait_for(lambda: backup.completed_step == 1)
            backup.poll(reclaim_idle=True)
            self.assertTrue(all(b.ref_cnt == 1 for b in request.gpu_blocks))
            self.assertFalse(backup.held_blocks)
            backup.submit()
            self.wait_for(lambda: backup.completed_step == 2)
            self.assertEqual(len(transfer.copies), 1)
            self.assertTrue(all(b.ref_cnt == 2 for b in request.gpu_blocks))
        finally:
            backup.close()
        self.assertTrue(all(b.ref_cnt == 1 for b in request.gpu_blocks))

    def test_running_allocation_cancels_both_unsubmitted_snapshots_and_merges_new_requests(self):
        from failure_recovery import engine

        executor = SimpleNamespace(execute_model=lambda: None)
        backup, transfer, old, wire = self.fixture(model_executor=executor)
        new = ManifestDeltaTests.request('B', 2, shared=0)
        for b in new.gpu_blocks:
            b.block_id += 10
            b.ref_cnt = 1
        try:
            backup.submit()
            self.wait_for(lambda: backup.background_profile.counters.get('forward_priority_waits') == 1)
            backup.ids['B'] = 'B'
            scheduler = transfer.scheduler
            scheduler.requests['B'] = new
            del scheduler.requests['A']
            scheduler.running = [new]
            for b in old.gpu_blocks:
                b.ref_cnt -= 1  # 原生已抢占，旧页现在只剩备份引用。
            backup.submit()
            pool = scheduler.kv_cache_manager.block_pool
            pool.get_num_free_blocks = lambda: sum(b.ref_cnt == 0 for b in old.gpu_blocks)
            runner = engine.FailureRunner.__new__(engine.FailureRunner)
            runner.cpu_backup, runner.scheduler, runner.profiler = backup, scheduler, WallProfile()
            result = object()
            runner.original_allocate = lambda _: result if pool.get_num_free_blocks() else None
            new.status = SimpleNamespace(name='WAITING')
            self.assertIsNone(runner.allocate_slots(new))
            self.assertEqual(backup.cancelled_snapshots, 0)
            new.status.name = 'RUNNING'
            self.assertIs(runner.allocate_slots(new), result)
            self.assertEqual(backup.cancelled_snapshots, 2)
            self.assertEqual(backup.allocation_reclaim['freed_gpu_blocks'], 2)
            self.assertFalse(transfer.copies)
            # 被撤回页可以被原生回收；下一步只提交新请求的最新块。
            for b in old.gpu_blocks:
                b.block_hash = None
            backup.submit()
            executor.execute_model()
            self.wait_for(lambda: transfer.copies)
            transfer.copies[0]['end'].ready = True
            self.wait_for(lambda: backup.completed_step == 3)
            self.assertEqual(set(backup.snapshot_scheduler.requests), {'B'})
            self.assertEqual(len(wire['B']['blocks_by_position']), 2)
        finally:
            backup.close()
        self.assertTrue(all(b.ref_cnt == 1 for b in new.gpu_blocks))

    def test_cancel_keeps_ready_directory_and_never_interrupts_preparation(self):
        executor = SimpleNamespace(execute_model=lambda: None)
        backup, transfer, request, _ = self.fixture(model_executor=executor)
        entered, proceed = threading.Event(), threading.Event()
        try:
            backup.submit()
            executor.execute_model()
            self.wait_for(lambda: transfer.copies)
            transfer.copies[0]['end'].ready = True
            self.wait_for(lambda: backup.completed_step == 1)
            original = backup._prepare
            def slow(snapshot):
                entered.set()
                proceed.wait(3)
                original(snapshot)
            backup._prepare = slow
            backup.submit()
            executor.execute_model()
            self.assertTrue(entered.wait(2))
            backup.submit()
            backup.cancel_unsubmitted()
            backup.poll(reclaim_idle=True)
            self.assertEqual(backup.cancelled_snapshots, 1)  # 只取消排队的第 3 步。
            self.assertTrue(all(b.ref_cnt == 2 for b in request.gpu_blocks))
            frozen=backup.freeze(['A'])['requests']['A']
            self.assertEqual(len(frozen['blocks']), 2)
            self.assertEqual(frozen['backup_snapshot_step'], 1)
        finally:
            proceed.set()
            backup.close()
        self.assertTrue(all(b.ref_cnt == 1 for b in request.gpu_blocks))

