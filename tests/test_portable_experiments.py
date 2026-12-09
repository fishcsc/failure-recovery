"""迁移入口的实际接口、矩阵预算和统计口径，均不启动GPU。"""
from argparse import Namespace
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import experiments as e
from deployment.backup_network import BackupNetwork, mask_assignments, remote_prefix_credits
from deployment.lmcache_mp import CONNECTOR_MODULE, cache_server, connector_settings, verify_connector
from scripts import prepare_data as data_setup
from scripts import reference_transfer
from failure_recovery import scheduling as s
from failure_recovery.cpu_kv import collect_actual_full
from failure_recovery.engine import FailureRunner, valid_completion


class PortableExperimentsTests(unittest.TestCase):
    def test_mp_server_lifecycle_and_lazy_connector_configuration(self):
        process = NS(poll=lambda: None, terminate=unittest.mock.Mock(), wait=unittest.mock.Mock())
        with tempfile.TemporaryDirectory() as directory, \
                patch('deployment.lmcache_mp.free_port', side_effect=[12678, 12679]), \
                patch('deployment.lmcache_mp.subprocess.Popen', return_value=process) as start, \
                patch('deployment.lmcache_mp.urlopen'), \
                patch('deployment.lmcache_mp.socket.create_connection'):
            with cache_server(Path(directory), 8*1024**3, 4) as port:
                self.assertEqual(port, 12678)
                command, = start.call_args.args
                self.assertEqual(command[command.index('--l1-size-gb')+1], '8.0')
                self.assertEqual(start.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], '4')
            process.terminate.assert_called_once()
            process.wait.assert_called_once_with(timeout=15)

        extra = connector_settings(12678)['kv_connector_extra_config']
        self.assertTrue(extra['lmcache.mp.lazy_offload'])
        self.assertEqual(extra['lmcache.mp.lazy_offload_policy'], 'EVICTION_AWARE')
        self.assertEqual(extra['lmcache.mp.lazy_offload_max_deferral_seconds'], 0)
        connector_type = type('LMCacheMPConnector', (), {'__module__': CONNECTOR_MODULE})
        connector = connector_type()
        connector._lazy_offload_manager = NS(_policy=type('EvictionAwarePolicy', (), {})())
        connector.lazy_offload = True
        verify_connector(connector)
        connector.lazy_offload = False
        with self.assertRaisesRegex(RuntimeError, 'did not take effect'):
            verify_connector(connector)

    def test_reference_import_rejects_v1_journals_for_mp_lazy(self):
        shared = dict.fromkeys(reference_transfer.TRACE_SETTINGS, None)
        reference = {'config': dict(shared, cli={}), 'references': {}}
        target = {'config': dict(shared, cli={'lmcache_backend': 'mp-lazy'}), 'references': {}}
        with patch.object(reference_transfer, 'reference_source', return_value=reference):
            with self.assertRaisesRegex(ValueError, 'backend differs'):
                reference_transfer.import_references(target, Path('v1_run'))

    def test_data_setup_uses_private_files_without_publishing_or_requiring_toolagent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/'repo'
            legacy = Path(directory)/'legacy'
            (root/'data').mkdir(parents=True)
            manifest = {}
            for name in ('squality', 'background', 'toolagent'):
                path = Path('data')/(name+'.jsonl')
                content = name.encode()
                manifest[name] = dict(path=str(path), sha256=__import__('hashlib').sha256(content).hexdigest(), rows=1)
                if name != 'toolagent':
                    (legacy/path).parent.mkdir(parents=True, exist_ok=True)
                    (legacy/path).write_bytes(content)
            (root/'data/manifest.json').write_text(json.dumps(manifest))
            with patch.object(data_setup, 'ROOT', root):
                data_setup.prepare(legacy, copy=True)
                self.assertTrue((root/'data/squality.jsonl').is_file())
                self.assertFalse((root/'data/toolagent.jsonl').exists())
                private = Path(directory)/'private_toolagent.jsonl'
                private.write_bytes(b'toolagent')
                data_setup.prepare(legacy, copy=True, toolagent=private)
                self.assertEqual((root/'data/toolagent.jsonl').read_bytes(), b'toolagent')
                self.assertFalse((root/'data/toolagent.jsonl').is_symlink())

    def test_matrices_and_no_duplicate_zero_budgets(self):
        self.assertEqual(len(e.case_matrix('experiment1', ['on'])), 12)
        rows = e.case_matrix('experiment2', ['off'])
        self.assertEqual(len(rows), 39)
        self.assertEqual(len(set(rows)), 39)
        self.assertEqual(sum(r[-1] == '0' for r in rows), 3)
        self.assertEqual(len(e.case_matrix('experiment2', ['off'], True)), 13)
        self.assertEqual(len(e.case_matrix('overview', ['off', 'on'])), 30)
        self.assertEqual(len(e.case_matrix('smoke', ['off'])), 2)

    def test_focused_backups_and_overview_use_queue_guided_policies(self):
        rows=e.case_matrix('experiment2',['off'],True)
        self.assertEqual({r[2:4] for r in rows},{('kv-aware','group-ratio')})
        self.assertEqual({r[4] for r in rows},set(e.PAPER_BACKUPS)|{'none'})
        policies=['group-prefix-priority','recovery-queue-fifo']
        smoke=e.case_matrix('smoke',['off'],backup_policies=policies)
        self.assertEqual([r[4] for r in smoke],['none',*policies])
        partial=e.case_matrix('smoke',['off'],backup_policies=policies,backup_scales=['0.5'])
        self.assertEqual([(r[4],r[5]) for r in partial],
                         [('none','0'),('group-prefix-priority','0.5'),('recovery-queue-fifo','0.5')])
        overview=e.case_matrix('overview',['off'])
        self.assertEqual({r[4] for r in overview},{'none','request-fifo','group-prefix-priority'})
        ours=[r for r in overview if r[1]=='Ours']
        self.assertEqual({r[2:4] for r in ours},{('kv-aware','group-ratio')})
        self.assertEqual([(r[4],r[5]) for r in ours],
                         [('none','0'),*[( 'group-prefix-priority',z)
                                        for z in ('0.2','0.5','0.8','1.0')]])

    def test_budget_is_unique_full_blocks_rounded_down(self):
        ref = dict(blocks=11789, block_bytes=1048576)
        self.assertEqual(e.budget_bytes(ref, '0.2'), 2357*1048576)
        self.assertEqual(e.budget_bytes(ref, '0.8'), 9431*1048576)
        self.assertEqual(e.budget_bytes(ref, '1.0'), 11789*1048576)
        self.assertEqual(e.budget_bytes(ref, '0'), 0)

    def test_eos_completion_uses_native_stop_and_preserves_fixed_length(self):
        stopped = [NS(finish_reason='stop')]
        limited = [NS(finish_reason='length')]
        self.assertTrue(valid_completion(stopped, 9, 1024, ignore_eos=False))
        self.assertFalse(valid_completion(stopped, 9, 1024))
        self.assertFalse(valid_completion(limited, 9, 1024, ignore_eos=False))
        self.assertTrue(valid_completion(limited, 1024, 1024))

    def test_network_refresh_and_shared_egress_gate_continuous_prefix_by_worker(self):
        network = BackupNetwork()
        network.rounds = [
            dict(step=1, start=0, transfers=[(2, 'head')], ready={'head': 0}),
            dict(step=17, start=1, transfers=[(1, 'head'), (2, 'tail'), (2, 'head')],
                 ready={'head': 1, 'tail': 1}),
        ]
        blocks = [dict(block_key=key, logical_block=i, cpu_slot=i, generation=1)
                  for i, key in enumerate(('head', 'tail'))]
        checkpoint = dict(request_id='A', prompt_token_ids=[1]*48, source_computed_tokens=48,
                          cpu_kv=dict(blocks=blocks, slots=[0, 1]))
        source = dict(stopped_monotonic_s=1.25, cpu_backup={'block_bytes': 100_000_000},
                      checkpoints=[checkpoint])
        stats, deliveries = network.at_fault(source, gbps=8)
        self.assertEqual(stats['round_step'], 17)
        self.assertEqual(stats['arrived_copies'], 2)
        config = dict(mode='resume', survivors=[1, 2])
        self.assertEqual(remote_prefix_credits([checkpoint], config, deliveries, 1.25),
                         {1: {'A': 16}, 2: {'A': 0}})
        masked = mask_assignments({2: [checkpoint]}, deliveries, 1.25)
        self.assertEqual(masked[2][0]['cpu_kv']['slots'], [])
        self.assertEqual(checkpoint['cpu_kv']['slots'], [0, 1])

    def test_full_deduplicates_physical_hash_not_request_coverage(self):
        block = lambda k: NS(block_hash=k, is_null=False)
        tables = {'a': [block('shared'), block('a')], 'b': [block('shared'), block('b')]}
        scheduler = NS(running=[NS(request_id=rid, num_computed_tokens=33, num_tokens=34)
                                for rid in tables], kv_cache_manager=NS(
                                    get_blocks=lambda rid: NS(blocks=[tables[rid]])))
        full = collect_actual_full(scheduler, {'a': 'TA1', 'b': 'TA2'}, 64)
        self.assertEqual(full['blocks'], 3)
        self.assertEqual(sum(r['complete_blocks'] for r in full['requests']), 4)

    def test_real_capture_failure_connects_to_reference_record(self):
        # 走真实快照函数，避免伪造测试字段掩盖 time_s/failure_s 接口错误。
        request = NS(request_id='native', num_computed_tokens=17, num_tokens=18, output_token_ids=[2])
        block = NS(block_hash='prefix', is_null=False)
        runner = FailureRunner.__new__(FailureRunner)
        runner.profiler = NS(stop=lambda: None)
        runner.args = NS(warmup=60, window=60, failure_time_s=180, recovery_scheduler='kv-aware',
                         trace='test', capture_actual_full=True, calibration_block_bytes=32)
        runner.worker, runner.gpu, runner.start, runner.cursor = 0, 0, 0, 1
        runner.scheduler = NS(running=[request], skipped_waiting=[], waiting=[],
                             kv_cache_manager=NS(get_blocks=lambda rid: NS(blocks=[[block]])))
        runner.internal_ids = {'native': 'TA1'}
        runner.manifest = {'TA1': dict(source_index=0, input_length=16, output_length=4, tokens=[1]*16)}
        runner.normal = {'TA1': dict(last_tokens=1, arrival_s=0, first_s=1, last_token_s=1)}
        runner.requests, runner.arrivals = [runner.manifest['TA1']], [0]
        runner.journal = NS(fault_only=False, mode=None, finish=lambda *a, **kw: {})
        runner.full_calibration_at_fault = False
        runner.cpu_transfer = runner.cpu_snapshot = runner.normal_step_samples = None
        runner.save_profile = lambda *a: None
        with patch('failure_recovery.engine.running_snapshot', return_value={
                'requests': [dict(request_id='TA1', phase='decode')]}), \
                patch('failure_recovery.engine.metric_summary', return_value={}):
            snapshot = runner.capture_failure(180)
        reference = e.reference_record(snapshot, Path('/tmp/reference'), [128]*4, 32)
        self.assertEqual(reference['failure_s'], 180)
        self.assertEqual(reference['blocks'], 1)
        self.assertEqual(reference['progress'], {'TA1': [17, 1]})

    def test_normal_throughput_uses_actual_window_and_per_gpu_gaps(self):
        rows = [dict(gpu=0, records=[], normal_step_samples=[[70, 71, 4], [72, 73, 6]]),
                dict(gpu=1, records=[], normal_step_samples=[[70, 71, 2], [74, 75, 3]])]
        metrics = e.online_metrics(rows, 80, 60, 60)
        self.assertEqual(metrics[0]['window_s'], 20)
        self.assertEqual(metrics[0]['tokens_per_s'], .5)
        self.assertEqual(metrics[-1]['tokens_per_s'], .75)
        self.assertEqual(metrics[-1]['step_ms'], 3000)

    def test_cpu_aware_placement_and_group_ratio_preserve_input(self):
        rows = [dict(request_id='A', prompt_token_ids=[1]*32, cpu_ready_prefix_tokens=16),
                dict(request_id='B', prompt_token_ids=[2]*48, cpu_ready_prefix_tokens=0)]
        original = copy.deepcopy(rows)
        placed = s.assign_prefill_balanced(rows, [1, 2, 3], mode='resume')
        costs = {r['request_id']: r['estimated_prefill_tokens'] for q in placed.values() for r in q}
        self.assertEqual(costs, {'A': 16, 'B': 48})
        for q in placed.values():
            s.order_recovery_requests(q, 'group-ratio', 'resume')
        self.assertEqual(rows, original)

    def test_cu129_preflight_rejects_cu13_lmcache_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'model').mkdir()
            (root/'model/config.json').write_text('{}')
            (root/'input').write_text('input')
            required = json.loads((e.ROOT/'environment/vllm-required.json').read_text())['files']
            by_name = {}
            for name, digest in required.items():
                path = root/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
                by_name[path.name] = digest
            cli = Namespace(model=root/'model', source_trace=root/'input', background_trace=root/'input',
                            skip_gpu_check=True, gpus=[0, 1, 2, 3])
            versions = dict(torch='2.13.0+cu129', vllm='test', transformers='5.17.0',
                            numpy='2.2.6', lmcache='0.5.6')
            with patch.dict(sys.modules, {'vllm': NS(__file__=str(root/'vllm/__init__.py')),
                                          'torch': NS(version=NS(cuda='12.9'))}), \
                    patch.object(e, 'sha256', side_effect=lambda p: by_name[p.name]), \
                    patch.object(e.importlib.metadata, 'version', side_effect=versions.__getitem__), \
                    patch.object(e.importlib.metadata, 'requires', return_value=['cupy-cuda13x']):
                with self.assertRaisesRegex(RuntimeError, 'targets CUDA13'):
                    e.preflight(cli, ['on'])
            with patch.dict(sys.modules, {'vllm': NS(__file__=str(root/'vllm/__init__.py')),
                                          'torch': NS(version=NS(cuda='12.9'))}), \
                    patch.object(e, 'sha256', side_effect=lambda p: by_name[p.name]), \
                    patch.object(e.importlib.metadata, 'version', side_effect=versions.__getitem__), \
                    patch.object(e.importlib.metadata, 'requires', return_value=['cupy-cuda12x']):
                self.assertEqual(e.preflight(cli, ['on'])['torch_cuda'], '12.9')

    def test_all_three_reports_render_before_and_after_results(self):
        state = dict(config=dict(dataset='squality', experiment='overview', gpus=[0, 1, 2, 3],
                     source_qps=1.5, background_qps=.5, modes=['off', 'on'], scenes=3),
                     status='准备中', planned=90, current='—',
                     results={}, normal={}, references={}, errors={})
        with tempfile.TemporaryDirectory() as directory:
            e.write_reports(Path(directory), state)
            self.assertEqual(set(p.name for p in Path(directory).iterdir()),
                             {'before_failure.md', 'failure_schedule.md', 'after_recovery.md'})

    def test_matrix_reaches_record_online_and_recovery_with_runtime_contract(self):
        """替换GPU执行，保留真实矩阵、参考转换、预算与报告，检查各阶段接口接线。"""
        stages = []

        def workers(args, requests, arrivals, directory, *, context, capture,
                    stop_at_prefailure, native_runner):
            stages.append((context.mode, bool(native_runner), args.cpu_kv_backup_bytes))
            source = dict(time_s=120, actual_full_kv=dict(blocks=4), checkpoints=[dict(
                request_id='TA1', source_computed_tokens=64, generated_token_ids=[1])],
                gpu=0, records=[], wall_latencies=[], normal_step_samples=[[100, 101, 3]])
            if native_runner:
                return dict(results=[source])
            if stop_at_prefailure:
                return dict(snapshots=[source], engines=[dict(worker=w, kv_blocks=128,
                    dtype='torch.bfloat16') for w in range(4)])
            capture.update(after=dict(recovery_requests=[dict(target_gpu=1, original_request_id='TA1',
                continuation_sha256='same', ttfo_ms=12, prefill_to_first_tokens=1)]), plan={})
            return dict(status='complete', completed=1, requests=1, traffic=dict(unfinished=0),
                forwarding=dict(status='complete'), avg_ttfo_ms=12, p95_ttfo_ms=12,
                avg_tpot_ms=2, cpu_kv=dict(loaded_tokens=16 if args.cpu_kv_backup_bytes else 0))

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root/'model'
            model.mkdir()
            (model/'config.json').write_text(json.dumps(dict(num_hidden_layers=2,
                num_key_value_heads=2, head_dim=4, hidden_size=8, num_attention_heads=2)))
            source, background = root/'source', root/'background'
            source.write_text('a'); background.write_text('b')
            output = root/'run'; output.mkdir()
            cli = Namespace(model=model, output=output, experiment='smoke', dataset='squality',
                gpus=[0, 1, 2, 3], source_trace=source, background_trace=background,
                kv_only=False, scenes=1, seed=1, pool_policy='retain-active', dry_run=False,
                no_wait=True)
            args = Namespace(warmup=60, window=60, source_qps=1.5, survivor_qps=.5,
                             failure_delay=[60, 60])
            with patch.object(e, 'run_workers', side_effect=workers), patch.object(e, 'wait_for_gpus'):
                e.run_matrix(cli, args, [], [], ['off'])
            state = json.loads((output/'private/status.json').read_text())
            self.assertEqual(state['status'], '全部完成')
            self.assertEqual(len(state['results']), 2)
            self.assertTrue(any(mode == 'record' for mode, _, _ in stages))
            self.assertEqual(sum(mode == 'replay' for mode, _, _ in stages), 2)
            self.assertTrue(any(native for _, native, _ in stages))
            self.assertTrue(any(budget > 0 for _, _, budget in stages))


if __name__ == '__main__':
    unittest.main()
