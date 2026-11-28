"""legacy_v2：用可控完成事件验证计划绑定、故障队尾分配及旧成本口径。"""
from collections import deque
import copy
import sys
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock,patch

from failure_recovery import scheduling as s
from failure_recovery.cpu_kv import BackgroundKVBackup,SourceKVBackup,WallProfile,apply_manifest_delta
from failure_recovery.experiment import FailureCoordinator


def request(rid,n,ready=0,arrival=0):
    return dict(request_id=rid,prompt_token_ids=[ord(rid[0])]*n,generated_token_ids=[],
                source_arrival_s=arrival,cpu_ready_prefix_tokens=ready)


def config(strategy='kv-aware',survivors=(1,2,3)):
    return s.recovery_plan_config(list(survivors),strategy,'resume',16,1.2,
                                  'group-ratio' if strategy=='kv-aware' else 'source',True)


def plan(rows,cfg):
    queues=s.build_recovery_queues(rows,**cfg)
    return dict(s.make_recovery_plan(rows,queues,**cfg),version=1,backup_step=16)


def targets(queues):
    return {r['request_id']:w for w,rows in queues.items() for r in rows}


class CompletedQueueTests(unittest.TestCase):
    def test_growth_ready_changes_and_running_reorder_do_not_move_old_requests(self):
        for strategy in ('equal','prefill-balanced','kv-aware'):
            cfg=config(strategy)
            old=[request('A',65,arrival=0),request('B',33,arrival=1),request('C',97,arrival=2)]
            saved=plan(old,cfg)
            expected={w:[saved['request_ids'][m['cohort_index']] for m in rows]
                      for w,rows in saved['queues'].items()}
            live=list(reversed(copy.deepcopy(old)))
            for r in live:
                r['generated_token_ids']=[99]*17
                r['cpu_ready_prefix_tokens']=64
            before=copy.deepcopy(live)
            actual=s.restore_completed_recovery_plan(saved,live,**cfg)
            self.assertEqual({w:[r['request_id'] for r in q] for w,q in actual.items()},expected)
            self.assertEqual(live,before)
            self.assertTrue(all(r['generated_token_ids']==[99]*17 for q in actual.values() for r in q))

    def test_dejavu_continues_original_round_robin_and_appends_after_old(self):
        cfg=config('equal')
        old=[request(r,33,arrival=i) for i,r in enumerate('ABCD')]
        saved=plan(old,cfg)
        live=[old[0],old[2],old[3],request('N',193,192,4),request('P',65,0,5),request('Q',33,0,6)]
        q=s.restore_completed_recovery_plan(saved,live,**cfg)
        self.assertEqual({w:[r['request_id'] for r in rows] for w,rows in q.items()},
                         {1:['A','D','Q'],2:['N'],3:['C','P']})

    def test_lumen_ours_append_by_cpu_missing_work_and_preserve_old_destinations(self):
        for strategy in ('prefill-balanced','kv-aware'):
            cfg=config(strategy)
            old=[request('A',33,arrival=0),request('B',65,arrival=1)]
            saved=plan(old,cfg)
            q=s.restore_completed_recovery_plan(saved,old+[request('C',193,192,2),request('D',65,0,3)],**cfg)
            self.assertEqual(targets(q),dict(B=1,A=2,C=2,D=3))
            self.assertEqual([r['request_id'] for r in q[2]],['A','C'])
            self.assertTrue(all([r['queue_rank'] for r in rows]==list(range(len(rows))) for rows in q.values()))

    def test_new_requests_keep_source_order_at_destination_tail(self):
        cfg=config('prefill-balanced',(1,))
        old=[request('A',33,arrival=0)]
        q=s.restore_completed_recovery_plan(plan(old,cfg),old+[request('B',17,arrival=1),
            request('C',193,arrival=2)],**cfg)
        self.assertEqual([r['request_id'] for r in q[1]],['A','B','C'])

    def test_no_completed_plan_treats_all_requests_as_new(self):
        for strategy in ('prefill-balanced','kv-aware'):
            cfg=config(strategy)
            q=s.restore_completed_recovery_plan(None,[request('A',193,192),request('B',65)],**cfg)
            self.assertEqual(targets(q),dict(B=1,A=2))

    def test_cpu_and_shared_prefix_are_not_double_counted(self):
        cfg=config('kv-aware',(1,))
        rows=[dict(request('A',64),prompt_token_ids=[1]*32+[2]*32),
              dict(request('B',64,32),prompt_token_ids=[1]*32+[3]*32)]
        q=s.restore_completed_recovery_plan(plan(rows,cfg),rows,**cfg)
        self.assertEqual([r['estimated_prefill_tokens'] for r in q[1]],[64,32])

    def test_only_contiguous_ready_blocks_reduce_missing_cost(self):
        row=request('A',65)
        row['cpu_kv']=dict(blocks=[dict(logical_block=0),dict(logical_block=2)],pending_tokens=32)
        self.assertEqual(s._completed_cpu_prefix_tokens(row,'resume'),16)
        self.assertEqual(s._completed_cpu_prefix_tokens(request('A',17,999),'resume'),16)

    def test_mismatched_completed_plan_is_rejected(self):
        rows=[request('A',33)]
        with self.assertRaisesRegex(ValueError,'different recovery settings'):
            s.restore_completed_recovery_plan(plan(rows,config('equal')),rows,**config('kv-aware'))


class Event:
    ready=False
    def record(self):pass
    def query(self):return self.ready
    def synchronize(self):self.ready=True
    def elapsed_time(self,end):return 1.


def live_request(rid='A'):
    hashes=[(rid+str(i)).encode() for i in range(2)]
    return NS(request_id=rid,num_tokens=33,num_computed_tokens=32,arrival_time=ord(rid),
        prompt_token_ids=[ord(rid)]*32,output_token_ids=[99],block_hashes=hashes,
        gpu_blocks=[NS(block_id=ord(rid)*10+i,is_null=False,block_hash=h,ref_cnt=1)
                    for i,h in enumerate(hashes)])


def fixture(strategy,policy,capacity=8):
    a=live_request()
    requests={'A':a}
    def touch(blocks):
        assert threading.current_thread() is threading.main_thread()
        for b in blocks:b.ref_cnt+=1
    def release(blocks):
        assert threading.current_thread() is threading.main_thread()
        for b in blocks:b.ref_cnt-=1
    scheduler=NS(requests=requests,running=[a],kv_cache_manager=NS(
        get_blocks=lambda rid:NS(blocks=[requests[rid].gpu_blocks]),
        block_pool=NS(touch=touch,free_blocks=release)))
    transfer=NS(size=capacity,block_bytes=1,scheduler=scheduler,epoch='pool',signature='layout',
        registered=set(),REGISTER_CHUNK=64,views=[],profiler=WallProfile(),
        torch=NS(cuda=NS(Event=Event)),copies=[])
    def copy_blocks(blocks,slots,to_cpu,producer_event=None,commit_lock=None,cancelled=None):
        with commit_lock:
            job=dict(bytes=len(slots),begin=Event(),end=Event())
            transfer.copies.append(job)
            return job
    transfer.copy=copy_blocks
    wire,plans={},[]
    def publish(updates,recovery_plan=None,profiler=None):
        for u in updates:
            apply_manifest_delta(wire.setdefault(u['request_id'],{}),u['manifest_delta'])
        if recovery_plan is not None:plans.append(recovery_plan)
    cfg=dict(survivors=[1,2,3],strategy=strategy,
        order='group-ratio' if strategy=='kv-aware' else 'source',mode='resume')
    backup=BackgroundKVBackup(transfer,policy,ids={'A':'A'},publish=publish,queue_config=cfg)
    return backup,transfer,a,plans


class BackupPublicationTests(unittest.TestCase):
    def wait_for(self,backup,predicate):
        deadline=time.monotonic()+3
        while not predicate():
            backup._check_error()
            if time.monotonic()>deadline:self.fail('Background protocol did not reach expected state')
            time.sleep(.001)

    def test_all_methods_publish_after_ready_and_forecast_once_per_16_steps(self):
        fake=NS(make_block_hash_with_group_id=lambda h,g:h)
        with patch.dict(sys.modules,{'vllm.v1.core.kv_cache_utils':fake}):
            for strategy,policy in [('equal','request-fifo'),('prefill-balanced','request-fifo'),
                                    ('kv-aware','group-prefix-queue')]:
                backup,transfer,a,plans=fixture(strategy,policy)
                try:
                    backup.submit();self.wait_for(backup,lambda:transfer.copies)
                    self.assertFalse(plans)
                    self.assertIsNone(backup.completed_recovery_plan)
                    transfer.copies[0]['end'].ready=True
                    self.wait_for(backup,lambda:backup.completed_step==1)
                    self.assertEqual(len(plans),1)
                    for step in range(2,18):
                        a.output_token_ids.append(99);a.num_tokens+=1;a.num_computed_tokens+=1
                        backup.submit();self.wait_for(backup,lambda:backup.processed_step==step)
                        self.wait_for(backup,lambda:backup.completed_step==step)
                    self.assertEqual(backup.core.prediction_calls,2)
                    self.assertEqual(len(plans),2)
                    frozen=backup.freeze(['A'])
                    self.assertEqual(frozen['recovery_plan']['version'],2)
                    self.assertEqual(frozen['recovery_plan']['backup_step'],17)
                finally:backup.close()
                self.assertTrue(all(b.ref_cnt==1 for b in a.gpu_blocks))

    def test_serial_publication_requires_all_selected_blocks_and_advances_completed_step(self):
        backup=SourceKVBackup.__new__(SourceKVBackup)
        backup.recovery_plan=dict(request_ids=['native'],version=1)
        backup.jobs=deque([object()]);backup.policy='request-fifo'
        backup.index=NS(entries={});backup.selected={'a':object()}
        backup.step=17;backup.forecast_step=1;backup.completed_step=0
        backup.published_plan_version=0;backup.completed_recovery_plan=None
        self.assertIsNone(backup.take_recovery_plan({'native':'TA1'}))
        backup.jobs.clear()
        self.assertIsNone(backup.take_recovery_plan({'native':'TA1'}))
        backup.index.entries={'a':object()}
        published=backup.take_recovery_plan({'native':'TA1'})
        self.assertEqual(published['request_ids'],['TA1'])
        self.assertEqual(published['backup_step'],17)
        self.assertEqual(backup.recovery_plan['request_ids'],['native'])
        backup.step=18
        self.assertIsNone(backup.take_recovery_plan({'native':'TA1'}))
        self.assertEqual(backup.completed_step,18)

    def test_pending_new_forecast_does_not_replace_completed_plan_at_freeze(self):
        fake=NS(make_block_hash_with_group_id=lambda h,g:h)
        with patch.dict(sys.modules,{'vllm.v1.core.kv_cache_utils':fake}):
            backup,transfer,a,plans=fixture('equal','request-fifo')
            try:
                backup.submit();self.wait_for(backup,lambda:transfer.copies)
                transfer.copies[0]['end'].ready=True
                self.wait_for(backup,lambda:backup.completed_step==1)
                b=live_request('B');backup.ids['B']='B'
                transfer.scheduler.requests['B']=b;transfer.scheduler.running.append(b)
                backup.step=16
                backup.submit();self.wait_for(backup,lambda:len(transfer.copies)==2)
                self.assertEqual(backup.core.recovery_plan['version'],2)
                self.assertEqual(len(plans),1)
                frozen=backup.freeze(['A','B'])
                self.assertEqual(frozen['recovery_plan']['request_ids'],['A'])
                self.assertEqual(frozen['recovery_plan']['version'],1)
                self.assertFalse(frozen['requests']['B']['blocks'])
            finally:backup.close()

    def test_invalidation_during_selection_cannot_publish_unprepared_plan(self):
        backup=BackgroundKVBackup.__new__(BackgroundKVBackup)
        backup.core=NS(step=2,jobs=deque(),selected={},index=NS(entries={}),policy='request-fifo',
            updates=lambda ids:[],take_recovery_plan=Mock(return_value=dict(version=2)),
            stats=lambda:dict(ready_unique_bytes=0,completed_store_bytes=0))
        backup.processed_step=1;backup.completed_step=1;backup.completed_recovery_plan=dict(version=1)
        backup.ids={};backup.snapshot_scheduler=NS(requests={});backup.completed_ids=set()
        backup.visible={};backup.protected_steps={};backup.background_profile=WallProfile()
        backup.gate=threading.Lock();backup.stopped=threading.Event();backup.publish=Mock()
        backup._publish()
        backup.core.take_recovery_plan.assert_not_called()
        self.assertEqual(backup.completed_recovery_plan,dict(version=1))
        backup.processed_step=2;backup._publish()
        self.assertEqual(backup.completed_recovery_plan,dict(version=2))

    def test_coordinator_uses_frozen_plan_instead_of_newer_stream_plan(self):
        from failure_recovery import experiment
        coordinator=FailureCoordinator.__new__(FailureCoordinator)
        coordinator.args=NS(instances=4,cpu_kv_backup_gb=1,recovery_scheduler='equal',
            recovery_mode='resume',kv_min_shared_tokens=16,kv_split_factor=1.2,recovery_order='source')
        saved=dict(version=1)
        coordinator.snapshots={0:dict(time_s=10,running_ids=[],checkpoints=[],cpu_recovery_plan=saved)}
        coordinator.context=NS(mode=None,inference_only=False)
        coordinator.recovery_plan=dict(version=2)
        class Selected(Exception):pass
        with patch.object(experiment,'restore_completed_recovery_plan',side_effect=Selected) as restore:
            with self.assertRaises(Selected):coordinator.dispatch()
        self.assertIs(restore.call_args.args[0],saved)


if __name__=='__main__':unittest.main()
