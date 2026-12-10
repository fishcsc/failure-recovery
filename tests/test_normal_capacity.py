"""Regressions for normal-capacity workloads and aligned measurement windows."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from deployment import run_normal_lazy_capacity as capacity


class NormalCapacityTests(unittest.TestCase):
    def test_workload_keeps_overview_file_order_and_loogle_eos(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root/'model'
            model.mkdir()
            (model/'config.json').write_text(json.dumps(dict(num_hidden_layers=2,
                num_key_value_heads=2, head_dim=4, hidden_size=8, num_attention_heads=2)))
            trace = root/'input.jsonl'
            rows = [dict(doc_id=f'doc-{doc}', subset='shortdep_qa',
                         prompt_token_ids=[doc+10]*512+[question+100]*16,
                         input_length=528, output_length=9)
                    for doc in range(5) for question in range(3)]
            trace.write_text(''.join(json.dumps(row)+'\n' for row in rows))
            args = NS(trace=trace, model=model, dataset='loogle', qps=1, duration=15,
                      gpus=[4,5,6,7], output=root/'run', workload='overview-source', working_set_gib=40)
            result = capacity.select_workload(args)
            self.assertEqual(len(result['requests']), len(rows))
            for index, scheduled in enumerate(result['requests']):
                row = result['templates'][scheduled['template_index']]
                self.assertEqual(row['source_index'], index)
                self.assertEqual(scheduled['arrival_s'], index)
                self.assertEqual(row['tokens'], rows[index]['prompt_token_ids'])
                self.assertEqual(row['output_length'], 40960-528)
                self.assertEqual(row['reference_output_length'], 9)
                self.assertFalse(row['ignore_eos'])
            args.dataset = 'squality'
            squ = capacity.select_workload(args)
            self.assertEqual(squ['templates'][0]['output_length'], 9)
            self.assertTrue(squ['templates'][0]['ignore_eos'])
            args.duration = 20
            full = capacity.select_workload(args)
            self.assertEqual([full['templates'][r['template_index']]['source_index']
                              for r in full['requests']], list(range(15))+list(range(5)))
            self.assertEqual(full['requests'][15]['trace_cycle'], 1)
            self.assertEqual(full['requests'][15]['arrival_s'], 15)
            self.assertEqual(len({r['request_id'] for r in full['requests']}), 20)
            args.workload = 'selected-cycle'
            cycle = capacity.select_workload(args)
            self.assertEqual(len(cycle['requests']), 20)
            self.assertEqual([cycle['templates'][r['template_index']]['source_index']
                              for r in cycle['requests'][:10]], [0,3,6,9,12,1,4,7,10,13])
            self.assertEqual([r['arrival_s'] for r in cycle['requests']], list(range(20)))
            self.assertEqual(len({r['request_id'] for r in cycle['requests']}), 20)
            self.assertEqual(cycle['templates'][0]['tokens'], rows[0]['prompt_token_ids'])

    def test_fractional_time_events_and_missing_first_are_retained(self):
        requests = [dict(arrival_s=600.6, first_s=602.1, completed_s=None),
                    dict(arrival_s=600.8, first_s=None, completed_s=None)]
        events = [(600.49, 100), (600.51, 3), (601.49, 5), (601.51, 200)]
        result = capacity.metrics_summary(requests, events, 600.5, 601.5)
        self.assertEqual(result['output_tokens_per_s'], 8)
        self.assertEqual(result['arrivals'], 2)
        self.assertEqual(result['first_missing'], 1)
        self.assertAlmostEqual(result['mean_ttft_s'], 1.5)
        self.assertEqual(result['unfinished'], 2)

    def test_window_statistics_start_after_warmup_and_stop_before_drain(self):
        class Clock:
            def __init__(self):
                self.now = 0
            def monotonic(self):
                return self.now
            def time(self):
                return self.now
            def sleep(self, seconds):
                self.now += max(.5, seconds)

        clock = Clock()
        scheduler = NS(connector=None, get_request_counts=lambda: (len(engine.pending), 0),
                       add_request=lambda: None, schedule=lambda: None, update_from_output=lambda: None)
        cache = NS(enable_prefix_caching=True, kv_cache_layout='LBNHC', num_gpu_blocks=10)
        engine = NS(pending={}, vllm_config=NS(cache_config=cache),
                    engine_core=NS(engine_core=NS(scheduler=scheduler), shutdown=lambda: None),
                    get_tokenizer=lambda: NS(vocab_size=8, all_special_ids=[]),
                    has_unfinished_requests=lambda: bool(engine.pending),
                    reset_prefix_cache=lambda: None, get_metrics=lambda: [])
        def add_request(rid, prompt, sampling):
            scheduler.add_request()
            engine.pending[rid] = sampling.max_tokens
        def step():
            scheduler.schedule()
            clock.now += 2
            done = []
            for rid, tokens in engine.pending.items():
                done.append(NS(request_id=rid, outputs=[NS(token_ids=[1]*tokens, finish_reason='length')],
                               finished=True))
            engine.pending.clear()
            scheduler.update_from_output()
            return done
        engine.add_request, engine.step = add_request, step
        modules = {'vllm': NS(EngineArgs=lambda **k: k, SamplingParams=lambda **k: NS(**k)),
                   'vllm.config.kv_transfer': NS(KVTransferConfig=lambda **k: k),
                   'vllm.v1.engine.llm_engine': NS(LLMEngine=NS(from_engine_args=lambda *a, **k: engine))}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workload = dict(requests=[dict(request_id=f'A{i}', tokens=[1]*16, source_index=i,
                                         arrival_s=i, output_length=3, ignore_eos=True) for i in range(10)])
            capacity.save(root/'config.json', dict(model='model', gpu_blocks=10, qps=1,
                                                   drain=10, dataset='squality', window=6))
            capacity.save(root/'workload.json', workload)
            for native in (True, False):
                clock.now = 0
                opts = NS(run=root, output=root, native=native, gpu=4, warmup=4, duration=10, capacity=0)
                counter = lambda port: {} if port is None else {'num_chunks_loaded': clock.now}
                with patch.dict('sys.modules', modules), patch.object(capacity, 'time', clock), \
                        patch('deployment.normal_capacity_support.time', clock), \
                        patch.object(capacity, 'synchronized_start', side_effect=lambda *a: clock.monotonic()), \
                        patch.object(capacity, 'verify_connector'), \
                        patch.object(capacity, 'mp_metrics', side_effect=counter):
                    result = capacity.run_worker(opts, port=None if native else 1,
                                                 metrics_port=None if native else 2)
                summary = result['summary']
                begin, end = summary['measurement_begin_s'], summary['measurement_end_s']
                measured = sum(n for t, n in result['output_events'] if begin<=t<end)/(end-begin)
                self.assertEqual(summary['output_tokens_per_s'], measured)
                self.assertEqual(summary['loaded_kv_tokens'], 0 if native else (end-begin)*256)
                self.assertGreaterEqual(begin, 4)
                self.assertGreaterEqual(end, 10)
                self.assertLess(end, 20)


if __name__ == '__main__':
    unittest.main()
