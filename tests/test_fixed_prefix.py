"""固定目标分配的CPU验证，覆盖前缀优先、负载并列和故障时的新请求。"""
import copy
from types import SimpleNamespace
import unittest

from failure_recovery import scheduling as s
from failure_recovery.cpu_kv import predict_backup_queues


def request(rid, tokens, ready=0):
    return dict(request_id=rid, prompt_token_ids=tokens, generated_token_ids=[],
                cpu_ready_prefix_tokens=ready)


def targets(queues):
    return {r['request_id']: w for w, rows in queues.items() for r in rows}


class FixedPrefixTests(unittest.TestCase):
    def test_old_destinations_survive_ready_changes_and_input_reordering(self):
        rows = [request('A', [1]*193, 192), request('B', [2]*33)]
        before = copy.deepcopy(rows)
        q = s.assign_fixed_prefix_requests(rows, [1, 2, 3], 'resume', {'A': 3, 'B': 1})
        self.assertEqual(targets(q), {'A': 3, 'B': 1})
        self.assertEqual(rows, before)
        rows.reverse(); rows[1]['cpu_ready_prefix_tokens'] = 0
        self.assertEqual(targets(s.assign_fixed_prefix_requests(rows, [1,2,3], 'resume',
                        {'A':3, 'B':1})), {'A':3, 'B':1})

    def test_prefix_has_priority_even_when_its_target_is_heavier(self):
        rows = [request('A', [1]*193), request('B', [2]*33),
                request('C', [1]*32+[3]*17)]
        q = s.assign_fixed_prefix_requests(rows, [1,2], 'resume', {'A':1, 'B':2})
        c = next(r for r in q[1] if r['request_id']=='C')
        self.assertEqual(c['placement_candidates'], [[1,32,193],[2,0,33]])
        self.assertEqual(c['placement_prefix_tokens'],32)

    def test_prefix_ties_use_load_after_cpu_credit(self):
        rows = [request('A', [0]*16+[1]*177,192), request('B',[0]*16+[2]*49),
                request('C',[0]*16+[3]*17)]
        q = s.assign_fixed_prefix_requests(rows,[1,2],'resume',{'A':1,'B':2})
        self.assertEqual(targets(q)['C'],1)
        c=next(r for r in q[1] if r['request_id']=='C')
        self.assertEqual(c['placement_candidates'],[[1,16,1],[2,16,65]])

    def test_each_new_request_updates_the_next_request_load(self):
        rows=[request('A',[0]*16+[1]*17), request('B',[0]*16+[2]*17),
              request('C',[0]*16+[3]*33), request('D',[0]*16+[4]*33)]
        q=s.assign_fixed_prefix_requests(rows,[1,2],'resume',{'A':1,'B':2})
        self.assertEqual(targets(q),{'A':1,'B':2,'C':1,'D':2})

    def test_literal_prefix_priority_can_concentrate_shared_requests(self):
        rows=[request('A',[0]*16+[1]*33),request('B',[0]*16+[2]*33)]
        q=s.assign_fixed_prefix_requests(rows,[1,2,3],'resume',{})
        self.assertEqual(targets(q),{'A':1,'B':1})

    def test_forecast_keeps_targets_and_uses_configured_queue_order(self):
        rows=[SimpleNamespace(request_id='A',prompt_token_ids=[1]*65,output_token_ids=[]),
              SimpleNamespace(request_id='B',prompt_token_ids=[2]*33,output_token_ids=[])]
        for strategy,order in [('equal','source'),('prefill-balanced','source'),('kv-aware','group-ratio')]:
            _,_,plan=predict_backup_queues(rows,[1,2],strategy=strategy,order=order,
                ready_prefix_tokens={'A':64,'B':0},fixed_targets={'A':2,'B':1},return_plan=True)
            self.assertEqual(plan['placement_policy'],'fixed-prefix')
            self.assertEqual({plan['request_ids'][r['cohort_index']]:w
                for w,items in plan['queues'].items() for r in items},{'A':2,'B':1})

    def test_fault_keeps_old_queue_and_appends_new_by_prefix(self):
        rows=[request('A',[1]*193),request('B',[2]*33)]
        for strategy in ('equal','prefill-balanced','kv-aware'):
            config=s.recovery_plan_config([1,2],strategy,'resume',16,1.2,'source')
            queues=s.build_recovery_queues(rows,**config,fixed_targets={'A':1,'B':2})
            plan=s.make_recovery_plan(rows,queues,**config)
            fresh=rows+[request('C',[1]*32+[3]*17)]
            q=s.restore_completed_recovery_plan(plan,fresh,placement_policy='fixed-prefix',**config)
            self.assertEqual(targets(q),{'A':1,'B':2,'C':1})
            self.assertEqual([r['request_id'] for r in q[1]],['A','C'])
            q=s.restore_completed_recovery_plan(None,fresh,placement_policy='fixed-prefix',**config)
            self.assertEqual(targets(q)['C'],targets(q)['A'])

    def test_live_backup_keeps_waiting_request_target_until_it_retires(self):
        from test_backup_runtime import ManifestDeltaTests
        backup,_,_=ManifestDeltaTests.make_backup('group-prefix-queue',capacity=8,oracle=False)
        backup.pool_policy='retain-active';backup.fixed_targets={}
        a=ManifestDeltaTests.request('A',2);b=ManifestDeltaTests.request('B',2)
        scheduler=backup.transfer.scheduler
        backup.queue_config=dict(survivors=[1,2,3],strategy='equal',order='source')
        scheduler.requests={'A':a};scheduler.running=[a];backup.submit()
        self.assertEqual(backup.fixed_targets,{'A':1})
        for event in backup.transfer.events:event.ready=True
        backup.poll();backup.step=16
        scheduler.requests={'A':a,'B':b};scheduler.running=[b];backup.submit()
        self.assertEqual(backup.fixed_targets['A'],1)
        for event in backup.transfer.events:event.ready=True
        backup.poll();backup.step=32
        scheduler.requests={'B':b};backup.submit()
        self.assertNotIn('A',backup.fixed_targets)

    def test_fault_recovers_a_previously_waiting_request_on_its_fixed_target(self):
        a=request('A',[0]*16+[1]*33)
        b=request('B',[0]*16+[2]*33)
        config=s.recovery_plan_config([1,2],'kv-aware','resume',16,1.2,'group-ratio')
        queues=s.build_recovery_queues([b],**config,fixed_targets={'B':1})
        plan=s.make_recovery_plan([b],queues,**config)
        plan.update(placement_policy='fixed-prefix',fixed_targets={'A':2,'B':1})
        result=s.restore_completed_recovery_plan(plan,[a,b],placement_policy='fixed-prefix',**config)
        self.assertEqual(targets(result),{'A':2,'B':1})


if __name__=='__main__':
    unittest.main()
