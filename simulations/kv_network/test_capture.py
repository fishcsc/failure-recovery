"""Check recording and fixed-placement replay without touching the worktree."""
import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from replay_capture import analyse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


class RecorderTest(unittest.TestCase):
    def test_record_reorder_and_supplement(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            src = folder/'deployment/backup_network.py'
            src.parent.mkdir()
            src.write_bytes((ROOT/'deployment/backup_network.py').read_bytes())
            subprocess.run(['git','apply','--include=deployment/backup_network.py',
                            str(HERE/'capture.patch')], cwd=folder, check=True)
            spec = importlib.util.spec_from_file_location('captured', src)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            rec = module.EventRecorder()
            plan = dict(version=1, request_ids=['X','Y'],
                        queues={1:[dict(cohort_index=0)], 2:[dict(cohort_index=1)], 3:[]})
            index = NS(entries={'a':[0,True],'b':[1,True],'c':[2,True]}, ref=lambda k: k)
            core = NS(recovery_plan=plan, index=index, owners={'X':{0},'Y':{0}},
                      request_keys=lambda r:r, step=1, forecast_step=1)
            b = NS(core=core, processed_step=1,
                   snapshot_scheduler=NS(requests={'X':['a','b'],'Y':['c']}))
            with patch.object(module.time, 'perf_counter', side_effect=[1.,4.,7.]):
                rec.observe(b)
                core.owners['X'].add(1)
                rec.observe(b)
                plan['version'] = 2
                rec.observe(b)
            source = dict(stopped_monotonic_s=8.1, cpu_backup=dict(block_bytes=125000000),
                          checkpoints=[dict(cpu_kv=dict(blocks=[dict(block_key=k) for k in keys]))
                                       for keys in ('ab','c')])
            stats, arrivals = rec.at_fault(source, 1)
            self.assertEqual(set(arrivals), {(1,'a')})
            rec.write_events(source, folder/'source.log')
            stats.update(source_prefix_tokens=48, assigned_remote_prefix_tokens=16)
            result = dict(original_running_ids=['X','Y'], network_backup=stats,
                          assignment=[dict(original_request_id='Y',target_worker=2),
                                      dict(original_request_id='X',target_worker=1)])
            rows = list(analyse(folder/'source.network.jsonl.gz', result, [1], 0))
            self.assertEqual([r['assigned_prefix_tokens'] for r in rows], [16,16,48])
            self.assertEqual([r['requests_with_prefix'] for r in rows], [1,1,2])
            self.assertEqual(rows[-1]['cross_round_ready_overlap_pct'], 100)
            stats['assigned_remote_prefix_tokens'] = 32
            with self.assertRaises(ValueError):
                list(analyse(folder/'source.network.jsonl.gz', result, [1], 0))


if __name__ == '__main__':
    unittest.main()
