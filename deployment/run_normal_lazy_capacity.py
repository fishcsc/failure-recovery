"""Native vLLM versus LMCache MP lazy-offload capacity sweeps."""

import argparse
from argparse import Namespace
from collections import Counter, defaultdict
import csv
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deployment.lmcache_mp import connector_settings, verify_connector
from deployment.normal_capacity_support import CHUNK, QueueRecorder, cache_server, mp_metrics, queue_means
from experiments import save, sha256, wait_for_gpus
from failure_recovery.engine import valid_completion
from failure_recovery.report import percentile
from workload import SEED, load_trace

CAPACITIES = (5.43, 17.01, 28.60, 51.77)
TRACES = {'squality': 'data/SQuALITY/processed_all/squality_requests.jsonl',
          'loogle': 'data/loogle/loogle_tokens.jsonl'}
MODEL_LEN = 40960


def read(path):
    return json.loads(path.read_text())


def select_workload(opts):
    """Use the Overview source input loader, file order and constant arrivals."""
    if opts.workload == 'selected-cycle':
        return select_cycle(opts)
    args = Namespace(model=opts.model, trace=opts.trace, max_model_len=MODEL_LEN,
                     qps=[opts.qps], duration=opts.duration, trace_order='file', arrival='constant',
                     trace_shuffle_seed=None, trace_time_unit='auto', request_routing='replicate', instances=1)
    target = opts.output/'input_traces'
    target.mkdir(parents=True, exist_ok=True)
    rows, _ = load_trace(args, target, all_requests=True)
    templates = []
    for row in rows:
        tokens = row['prompt_token_ids']
        templates.append(dict(request_id=row['request_id'], source_index=row['source_index'],
                             tokens=tokens, input_length=row['input_length'],
                             reference_output_length=row['output_length'],
                             output_length=MODEL_LEN-row['input_length'] if opts.dataset=='loogle'
                             else row['output_length'], ignore_eos=opts.dataset!='loogle'))
    requests = []
    for index in range(math.ceil(opts.qps*opts.duration)):
        cycle, template = divmod(index, len(templates))
        rid = templates[template]['request_id']
        requests.append(dict(template_index=template, arrival_s=index/opts.qps,
                             trace_cycle=cycle, request_id=rid if cycle==0 else f'{rid}-cycle{cycle}'))
    return dict(trace_sha256=sha256(opts.trace), dataset=opts.dataset, templates=templates,
                requests=requests, source_order='file; repeat the complete eligible trace after EOF',
                complete_trace_requests=len(templates), arrival='constant-open-loop', qps=opts.qps,
                source_eos=opts.dataset=='loogle', excluded=read(target/'excluded.json'))


def select_cycle(opts):
    """Select original document groups and rotate three questions on repeated visits."""
    documents = defaultdict(list)
    excluded = Counter()
    with opts.trace.open() as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            tokens = row.get('prompt_token_ids')
            if not tokens or len(tokens) != row['input_length']:
                raise ValueError(f'Expected prepared tokens on line {index+1}')
            if row['input_length']+row['output_length'] > MODEL_LEN:
                excluded['context_limit'] += 1
                continue
            documents[row.get('subset'), row['doc_id']].append(dict(
                request_id=f'TA{index:05d}', source_index=index, tokens=tokens,
                input_length=row['input_length'], reference_output_length=row['output_length'],
                output_length=MODEL_LEN-row['input_length'] if opts.dataset=='loogle'
                else row['output_length'], ignore_eos=opts.dataset!='loogle'))
    model = read(opts.model/'config.json')
    model = model.get('text_config') or model
    block_bytes = 16*2*2*model['num_hidden_layers']*model['num_key_value_heads']*model.get(
        'head_dim', model['hidden_size']//model['num_attention_heads'])
    groups, prefixes, identities = [], [], []
    for key, rows in documents.items():
        if len(rows) < 3:
            excluded['fewer_than_three_questions'] += 1
            continue
        group = rows[:3]
        shared = min(len(row['tokens']) for row in group)
        for row in group[1:]:
            shared = next((i for i, (a,b) in enumerate(zip(group[0]['tokens'][:shared],
                                                          row['tokens'][:shared])) if a!=b), shared)
        shared = shared//CHUNK*CHUNK
        if not shared:
            excluded['no_shared_chunk'] += 1
            continue
        current_bytes = sum(prefixes)//16*block_bytes
        next_bytes = shared//16*block_bytes
        target_bytes = opts.working_set_gib*1024**3
        if len(groups)>=4 and abs(current_bytes-target_bytes)<abs(current_bytes+next_bytes-target_bytes):
            break
        groups.append(group)
        prefixes.append(shared)
        identities.append(list(key))
    if len(groups)<4:
        raise ValueError('Need four document groups with at least three questions and a shared chunk')
    templates = [row for group in groups for row in group]
    requests = []
    for index in range(math.ceil(opts.qps*opts.duration)):
        cycle, group = divmod(index, len(groups))
        template = group*3+cycle%3
        requests.append(dict(template_index=template, arrival_s=index/opts.qps,
                             request_id=f'{templates[template]["request_id"]}-{index}'))
    return dict(dataset=opts.dataset, trace_sha256=sha256(opts.trace), templates=templates,
                requests=requests, source_order='document round-robin, rotating three questions',
                arrival='constant-open-loop', qps=opts.qps, source_eos=opts.dataset=='loogle',
                document_ids=identities, shared_prefix_tokens=prefixes, excluded=dict(excluded),
                shared_prefix_working_set_gib=sum(prefixes)//16*block_bytes/1024**3)


def metrics_summary(records, events, begin, end):
    cohort = [r for r in records if begin <= r['arrival_s'] < end]
    ttft = [r['first_s']-r['arrival_s'] for r in cohort if r['first_s'] is not None]
    return dict(output_tokens_per_s=sum(n for t, n in events if begin <= t < end)/(end-begin),
                mean_ttft_s=statistics.mean(ttft) if ttft else None, p95_ttft_s=percentile(ttft, 95),
                arrivals=len(cohort), first_missing=len(cohort)-len(ttft),
                unfinished=sum(r['completed_s'] is None for r in cohort))


def synchronized_start(output, gpu):
    cohort = read(output.parent/'cohort.json')
    save(output/'ready.json', dict(gpu=gpu, cohort=cohort['id'], monotonic_s=time.monotonic()))
    deadline = time.monotonic()+900
    while time.monotonic() < deadline:
        ready = [read(p) for p in output.parent.glob('*/ready.json')]
        ready = [r for r in ready if r['cohort']==cohort['id'] and r['gpu'] in cohort['gpus']]
        if len(ready)==len(cohort['gpus']):
            start = max(row['monotonic_s'] for row in ready)+2
            time.sleep(max(0, start-time.monotonic()))
            return start
        time.sleep(.1)
    raise TimeoutError('Initialized workers did not reach the common start barrier')


def run_worker(opts, port=None, metrics_port=None):
    from vllm import EngineArgs, SamplingParams
    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.v1.engine.llm_engine import LLMEngine

    config = read(opts.run/'config.json')
    workload = read(opts.run/'workload.json')
    requests = workload['requests']
    if 'templates' in workload:
        requests = [dict(workload['templates'][row['template_index']], **row) for row in requests]
    transfer = KVTransferConfig(**connector_settings(port)) if port is not None else None
    args = EngineArgs(model=config['model'], dtype='bfloat16', tensor_parallel_size=1,
                      max_model_len=MODEL_LEN, max_num_seqs=256, max_num_batched_tokens=8192,
                      gpu_memory_utilization=.90, num_gpu_blocks_override=config['gpu_blocks'],
                      block_size=16, enable_prefix_caching=True, enable_chunked_prefill=True,
                      async_scheduling=False, seed=SEED, kv_transfer_config=transfer)
    engine = LLMEngine.from_engine_args(args, enable_multiprocessing=False)
    try:
        scheduler = engine.engine_core.engine_core.scheduler
        connector = scheduler.connector
        cache = engine.vllm_config.cache_config
        if opts.native:
            if connector is not None or not cache.enable_prefix_caching or cache.kv_cache_layout != 'LBNHC':
                raise RuntimeError('Native vLLM does not match APC/layout settings')
        else:
            verify_connector(connector)
        if cache.num_gpu_blocks != config['gpu_blocks']:
            raise RuntimeError('Unexpected GPU KV capacity')
        save(opts.output/'engine.json', dict(gpu=opts.gpu, gpu_blocks=cache.num_gpu_blocks,
             kv_layout=cache.kv_cache_layout, connector=type(connector).__name__ if connector else None,
             lazy_offload=bool(getattr(connector, 'lazy_offload', False)), recovery_enabled=False,
             engine_args=dict(max_model_len=MODEL_LEN, batch_tokens=8192, max_num_seqs=256,
                              dtype='bfloat16', apc=True, seed=SEED),
             lmcache_extra=connector_settings(port)['kv_connector_extra_config'] if port else None))
        tokenizer = engine.get_tokenizer()
        allowed = [i for i in range(tokenizer.vocab_size) if i not in set(tokenizer.all_special_ids)]
        engine.add_request('warmup', {'prompt_token_ids': [allowed[0]]*128},
                           SamplingParams(temperature=0, max_tokens=8, ignore_eos=True, detokenize=False))
        while engine.has_unfinished_requests():
            engine.step()
        engine.reset_prefix_cache()
        records, events, samples = {}, [], []
        cursor, next_sample = 0, 0.
        total = len(requests)
        measure_begin = max(opts.warmup, opts.duration-config['window'])
        start = synchronized_start(opts.output, opts.gpu)
        save(opts.output/'measurement_start.json', dict(monotonic_s=start, wall_time_s=time.time()))
        queues = QueueRecorder(scheduler, start)
        begin = end = None
        before = after = None
        with queues.record(), (opts.output/'cache_timeseries.jsonl').open('w') as log:
            while (now := time.monotonic()-start) < opts.duration+config['drain']:
                while cursor < total and requests[cursor]['arrival_s'] <= now:
                    row = requests[cursor]
                    rid = row['request_id']
                    engine.add_request(rid, {'prompt_token_ids': row['tokens']}, SamplingParams(
                        temperature=0, max_tokens=row['output_length'], ignore_eos=row['ignore_eos'],
                        detokenize=False))
                    records[rid] = dict(request_id=rid, arrival_s=row['arrival_s'],
                                        first_s=None, completed_s=None, output_tokens=0,
                                        output_limit=row['output_length'], ignore_eos=row['ignore_eos'],
                                        source_index=row['source_index'])
                    cursor += 1
                # Boundaries are taken between engine steps. All summary metrics
                # use these same observed times, including external CPU counters.
                if begin is None and now >= measure_begin:
                    before = mp_metrics(metrics_port)
                    begin = time.monotonic()-start
                if end is None and now >= opts.duration:
                    after = mp_metrics(metrics_port)
                    end = time.monotonic()-start
                if now >= next_sample:
                    vm = {m.name: m.value for m in engine.get_metrics() if hasattr(m, 'value')}
                    active, waiting = scheduler.get_request_counts()
                    sample = dict(time_s=now, running=active, waiting=waiting,
                                  gpu_hit_tokens=vm.get('vllm:prefix_cache_hits'),
                                  external_hit_tokens=vm.get('vllm:external_prefix_cache_hits'),
                                  **mp_metrics(metrics_port))
                    samples.append(sample)
                    log.write(json.dumps(sample)+'\n')
                    log.flush()
                    next_sample = now+10
                if not engine.has_unfinished_requests():
                    if end is not None:
                        break
                    time.sleep(.01)
                    continue
                outputs = engine.step()
                elapsed = time.monotonic()-start
                for output in outputs:
                    record = records[output.request_id]
                    tokens = len(output.outputs[0].token_ids) if output.outputs else 0
                    diff = tokens-record['output_tokens']
                    if diff > 0:
                        events.append((elapsed, diff))
                        record['output_tokens'] = tokens
                        if record['first_s'] is None:
                            record['first_s'] = elapsed
                    if output.finished:
                        if not valid_completion(output.outputs, tokens, record['output_limit'],
                                                record['ignore_eos']):
                            raise RuntimeError(f'Unexpected completion for {output.request_id}')
                        record['completed_s'] = elapsed
        if begin is None or end is None or end <= begin:
            raise RuntimeError('No complete measurement window was captured')
        if not opts.native and ('num_chunks_loaded' not in before or 'num_chunks_loaded' not in after):
            raise RuntimeError('The MP CPU retrieval counter was not exposed')
        running, waiting = queue_means(queues.events, begin, end)
        third = (end-begin)/3
        early = metrics_summary(list(records.values()), events, begin, begin+third)
        late = metrics_summary(list(records.values()), events, end-third, end)
        delta = {key: after.get(key, 0)-before.get(key, 0)
                 for key in ('num_chunks_loaded', 'num_finished_stores', 'l1_evicted')}
        summary = dict(gpu=opts.gpu, capacity_gib=opts.capacity, native=opts.native,
                       workload=config.get('workload', 'overview-source'),
                       measurement_begin_s=begin, measurement_end_s=end, measurement_seconds=end-begin,
                       planned_warmup_s=opts.warmup, planned_end_s=opts.duration,
                       submitted=cursor, scheduled=total, qps=config['qps'], dataset=config['dataset'],
                       mean_running=running, mean_waiting=waiting,
                       steady_waiting_start=queue_means(queues.events, begin, begin+third)[1],
                       steady_waiting_end=queue_means(queues.events, end-third, end)[1],
                       early_output_tokens_per_s=early['output_tokens_per_s'],
                       late_output_tokens_per_s=late['output_tokens_per_s'],
                       early_mean_ttft_s=early['mean_ttft_s'], late_mean_ttft_s=late['mean_ttft_s'],
                       loaded_chunks=delta['num_chunks_loaded'],
                       loaded_kv_tokens=CHUNK*delta['num_chunks_loaded'],
                       stores=delta['num_finished_stores'], cpu_evictions=delta['l1_evicted'],
                       peak_cpu_bytes=max((s.get('l1_memory_usage_bytes', 0) for s in samples), default=0),
                       peak_cpu_usage_ratio=max((s.get('l1_usage_ratio', 0) for s in samples), default=0),
                       **metrics_summary(list(records.values()), events, begin, end))
        timeline = [dict(time_s=t, **metrics_summary(list(records.values()), events, t-60, t))
                    for t in range(60, int(opts.duration)+1, 10)]
        queue_timeline = [dict(time_s=t, running=queue_means(queues.events, t-10, t)[0],
                              waiting=queue_means(queues.events, t-10, t)[1])
                          for t in range(10, int(opts.duration)+1, 10)]
        return dict(summary=summary, timeline=timeline, requests=list(records.values()),
                    queue_timeline=queue_timeline, queue_events=queues.events,
                    output_events=events, cache_timeseries=samples,
                    cpu_window=dict(begin=before, end=after))
    finally:
        engine.engine_core.shutdown()


def worker(opts):
    os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING='0', VLLM_USE_FLASHINFER_SAMPLER='0',
                      VLLM_KV_CACHE_LAYOUT='LBNHC', VLLM_BATCH_INVARIANT='1')
    opts.output.mkdir(parents=True, exist_ok=True)
    if opts.native:
        result = run_worker(opts)
    else:
        with cache_server(opts.output, opts.capacity) as ports:
            result = run_worker(opts, *ports)
    save(opts.output/'metrics.json', result)


def run_batch(opts, directory, capacities, native, warmup, duration):
    wait_for_gpus(opts.gpus, no_wait=True)
    directory.mkdir(parents=True, exist_ok=True)
    pending = [gpu for gpu, cap in zip(opts.gpus, capacities)
               if not (directory/(f'gpu_{gpu}' if native else f'{cap:.2f}GiB')/'metrics.json').exists()]
    save(directory/'cohort.json', dict(id=time.time_ns(), gpus=pending))
    processes, logs, outputs = [], [], []
    try:
        for gpu, cap in zip(opts.gpus, capacities):
            output = directory/(f'gpu_{gpu}' if native else f'{cap:.2f}GiB')
            output.mkdir(exist_ok=True)
            outputs.append(output)
            if (output/'metrics.json').exists():
                s = read(output/'metrics.json')['summary']
                expected = dict(gpu=gpu, capacity_gib=cap, native=native,
                                planned_warmup_s=warmup, planned_end_s=duration)
                if any(s.get(k) != v for k, v in expected.items()):
                    raise ValueError(f'Existing worker result differs: {output}')
                continue
            command = [sys.executable, __file__, 'worker', '--run', str(opts.output),
                       '--output', str(output), '--gpu', str(gpu), '--capacity', str(cap),
                       '--warmup', str(warmup), '--duration', str(duration)]
            if native:
                command.append('--native')
            log = (output/'vllm.log').open('a')
            logs.append(log)
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                       env=os.environ | {'CUDA_VISIBLE_DEVICES': str(gpu),
                                                         'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'},
                                       start_new_session=True)
            processes.append((process, output))
        while processes:
            for process, output in list(processes):
                code = process.poll()
                if code is None:
                    continue
                if code:
                    raise RuntimeError(f'Worker failed ({code}): {output}/vllm.log')
                processes.remove((process, output))
            if processes:
                time.sleep(1)
        return [read(output/'metrics.json') for output in outputs]
    finally:
        for process, _ in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        for process, _ in processes:
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        for log in logs:
            log.close()


def summarize(output, batches):
    records = [entry['summary'] for entries in batches.values() for entry in entries]
    fields = ('dataset', 'workload', 'gpu', 'capacity_gib', 'native', 'qps', 'measurement_begin_s',
              'measurement_end_s', 'measurement_seconds', 'output_tokens_per_s',
              'mean_ttft_s', 'p95_ttft_s', 'loaded_kv_tokens', 'mean_running', 'mean_waiting',
              'first_missing', 'steady_waiting_start', 'steady_waiting_end',
              'early_output_tokens_per_s', 'late_output_tokens_per_s',
              'early_mean_ttft_s', 'late_mean_ttft_s', 'stores', 'cpu_evictions')
    with (output/'measurements.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=('batch', *fields))
        writer.writeheader()
        for name, entries in batches.items():
            for entry in entries:
                writer.writerow(dict(batch=name, **{k:entry['summary'][k] for k in fields}))
    groups = defaultdict(list)
    for entry in records:
        groups['native' if entry['native'] else f'{entry["capacity_gib"]:.2f}GiB'].append(entry)
    means = {}
    for key, entries in groups.items():
        means[key] = {field: statistics.mean(r[field] for r in entries if r[field] is not None)
                      if any(r[field] is not None for r in entries) else None
                      for field in fields if field not in ('dataset', 'workload', 'gpu', 'native')}
        means[key]['replicates'] = len(entries)
    save(output/'means.json', means)
    baseline = {r['gpu']:r for r in records if r['native']}
    if baseline:
        with (output/'gpu_matched_comparison.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=('batch', 'gpu', 'capacity_gib',
                'native_output_tokens_per_s', 'lmcache_output_tokens_per_s', 'throughput_gain_percent',
                'cpu_loaded_kv_tokens', 'measurement_begin_s', 'measurement_end_s'))
            writer.writeheader()
            for batch, entries in batches.items():
                for entry in entries:
                    row = entry['summary']
                    if row['native']:
                        continue
                    native = baseline[row['gpu']]['output_tokens_per_s']
                    writer.writerow(dict(batch=batch, gpu=row['gpu'], capacity_gib=row['capacity_gib'],
                        native_output_tokens_per_s=native,
                        lmcache_output_tokens_per_s=row['output_tokens_per_s'],
                        throughput_gain_percent=100*(row['output_tokens_per_s']/native-1) if native else None,
                        cpu_loaded_kv_tokens=row['loaded_kv_tokens'],
                        measurement_begin_s=row['measurement_begin_s'], measurement_end_s=row['measurement_end_s']))
    return means


def plot(output, batches):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    curves = defaultdict(list)
    for batch in batches.values():
        for entry in batch:
            s = entry['summary']
            curves['Native vLLM' if s['native'] else f'LMCache {s["capacity_gib"]:.2f} GiB'].append(entry)
    figures = (
        ('normal_inference_timeseries', 'timeline',
         [('output_tokens_per_s', 'Output tokens/s'), ('mean_ttft_s', 'Mean TTFT (s)'),
          ('p95_ttft_s', 'P95 TTFT (s)')]),
        ('queue_timeseries', 'queue_timeline', [('running', 'Running requests'), ('waiting', 'Waiting requests')]),
        ('cpu_timeseries', 'cache_timeseries',
         [('l1_memory_usage_bytes', 'CPU KV bytes'), ('num_chunks_loaded', 'CPU retrieved chunks (cumulative)')]),
    )
    for filename, series, panels in figures:
        fig, axes = plt.subplots(len(panels), 1, sharex=True, figsize=(10, 2.8*len(panels)),
                                 layout='constrained', squeeze=False)
        for ax, (field, ylabel) in zip(axes[:, 0], panels):
            for label, entries in curves.items():
                points = defaultdict(list)
                for entry in entries:
                    for row in entry[series]:
                        value = row.get(field)
                        if value is not None:
                            points[round(row['time_s']/10)*10].append(value)
                times = sorted(points)
                if times:
                    ax.plot([t/60 for t in times],
                            [statistics.mean(points[t]) for t in times], label=label)
            ax.axvline(next(iter(curves.values()))[0]['summary']['planned_warmup_s']/60,
                       color='.5', linestyle='--', linewidth=1)
            ax.grid(alpha=.25)
            ax.set_ylabel(ylabel)
        axes[0, 0].legend(ncols=3)
        axes[0, 0].set_title(read(output/'config.json')['dataset']+' | MP lazy offload and native vLLM')
        axes[-1, 0].set_xlabel('Time since first arrival (min)')
        for ext in ('pdf', 'png'):
            fig.savefig(output/f'{filename}.{ext}', dpi=180)
        plt.close(fig)


def controller(opts):
    opts.output.mkdir(parents=True, exist_ok=True)
    manifest = opts.output/'workload.json'
    config_file = opts.output/'config.json'
    config = dict(dataset=opts.dataset, trace=str(opts.trace), trace_sha256=sha256(opts.trace),
                  model=str(opts.model), gpu_ids=opts.gpus, qps=opts.qps, gpu_blocks=opts.gpu_blocks,
                  workload=opts.workload,
                  working_set_gib=opts.working_set_gib if opts.workload=='selected-cycle' else None,
                  capacities_gib=list(CAPACITIES), window=opts.window,
                  planned_warmup_s=opts.warmup, planned_end_s=opts.duration, drain=opts.drain,
                  mode=opts.mode, rounds=opts.rounds, recovery_enabled=False,
                  model_metadata_hashes={name:sha256(opts.model/name) for name in
                    ('config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json')},
                  lazy_offload=True, policy='EVICTION_AWARE', max_deferral_seconds=0,
                  versions={k:importlib.metadata.version(k) for k in ('torch', 'vllm', 'lmcache', 'transformers')},
                  source_hashes={p:sha256(ROOT/p) for p in
                    ('deployment/run_normal_lazy_capacity.py', 'deployment/normal_capacity_support.py',
                     'deployment/lmcache_mp.py', 'workload.py')})
    if config_file.exists() and read(config_file) != config:
        raise ValueError('Existing settings, inputs or code differ. Use a new output directory.')
    if manifest.exists():
        selected = read(manifest)
        if selected['trace_sha256'] != config['trace_sha256']:
            raise ValueError('Saved workload input differs')
    else:
        selected = select_workload(opts)
        save(manifest, selected)
    save(config_file, config)
    print(json.dumps(dict(dataset=opts.dataset, requests=len(selected['requests']), qps=opts.qps,
                          source_order=selected['source_order'], source_eos=opts.dataset=='loogle',
                          workload=opts.workload,
                          selected_groups=len(selected.get('document_ids', [])),
                          shared_prefix_gib=selected.get('shared_prefix_working_set_gib'),
                          measure_begin=max(opts.warmup,opts.duration-opts.window), measure_end=opts.duration)), flush=True)
    if opts.prepare_only:
        return
    from argparse import Namespace
    from experiments import preflight

    preflight(Namespace(model=opts.model, source_trace=opts.trace, background_trace=opts.trace,
                        gpus=opts.gpus, lmcache_backend='mp-lazy', skip_gpu_check=False), ['on'])
    state = dict(status='running', current=None, batches={}, connector='LMCacheMPConnector',
                 recovery_enabled=False, qps=opts.qps, dataset=opts.dataset)
    batches = {}
    stages = [('native', (0.,)*4, True)] + [
        (f'round_{i+1}', CAPACITIES[i:]+CAPACITIES[:i], False) for i in range(opts.rounds)]
    try:
        for name, capacities, native in stages:
            state['current'] = name
            save(opts.output/'status.json', state)
            entries = run_batch(opts, opts.output/name, capacities, native, opts.warmup, opts.duration)
            batches[name] = entries
            state['batches'][name] = [e['summary'] for e in entries]
            summarize(opts.output, batches)
            if not opts.no_plot:
                plot(opts.output, batches)
            save(opts.output/'status.json', state)
        state.update(status='complete', current=None)
    except BaseException as exc:
        state.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=str(exc))
        raise
    finally:
        save(opts.output/'status.json', state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('run', 'worker', 'plot'))
    parser.add_argument('--dataset', choices=tuple(TRACES))
    parser.add_argument('--workload', choices=('overview-source', 'selected-cycle'), default='overview-source')
    parser.add_argument('--working-set-gib', type=float, default=40)
    parser.add_argument('--model', type=Path, default=Path(os.getenv('MODEL', ROOT/'models/Qwen3-8B')))
    parser.add_argument('--trace', type=Path)
    parser.add_argument('--gpus', nargs=4, type=int, default=[4, 5, 6, 7])
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--qps', type=float)
    parser.add_argument('--warmup', type=float)
    parser.add_argument('--duration', type=float)
    parser.add_argument('--drain', type=float, default=600)
    parser.add_argument('--gpu-blocks', type=int, default=11780)
    parser.add_argument('--window', type=float)
    parser.add_argument('--rounds', type=int, default=4, choices=(1, 2, 3, 4))
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--no-plot', action='store_true')
    parser.add_argument('--run', type=Path)
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--capacity', type=float)
    parser.add_argument('--native', action='store_true')
    opts = parser.parse_args()
    opts.output = opts.output.expanduser().resolve()
    if opts.mode == 'plot':
        batches = {}
        for folder in sorted(opts.output.iterdir()):
            if folder.name == 'native' or folder.name.startswith('round_'):
                files = sorted(folder.glob('*/metrics.json'))
                if files:
                    batches[folder.name] = [read(p) for p in files]
        if not batches:
            parser.error('No worker measurements found under --output')
        summarize(opts.output, batches)
        plot(opts.output, batches)
        return
    if opts.mode == 'worker':
        if opts.run is None or opts.gpu is None or opts.capacity is None:
            parser.error('Worker requires --run, --gpu and --capacity')
        opts.run = opts.run.resolve()
        worker(opts)
        return
    expected_qps = {'squality':1.5, 'loogle':1.0}
    if opts.dataset is None:
        parser.error('Specify --dataset')
    if opts.qps is None:
        opts.qps = expected_qps[opts.dataset]
    if opts.qps != expected_qps[opts.dataset]:
        parser.error('This run must use the current Overview source QPS')
    if opts.warmup is None:
        opts.warmup = 600
    if opts.duration is None:
        opts.duration = 2400
    if opts.window is None:
        opts.window = 1800
    if (not all(math.isfinite(v) for v in (opts.warmup, opts.duration, opts.drain, opts.window, opts.working_set_gib))
            or not 0 < opts.warmup < opts.duration or opts.drain <= 0 or opts.window <= 0
            or opts.working_set_gib <= 0):
        parser.error('Require 0 < warmup < duration, positive drain and measurement window')
    if len(set(opts.gpus)) != 4 or min(opts.gpus)<0 or opts.gpu_blocks <= 0:
        parser.error('Require four distinct nonnegative GPU indices and a positive GPU block count')
    opts.model = opts.model.expanduser().resolve()
    opts.trace = (opts.trace or ROOT/TRACES[opts.dataset]).expanduser().resolve()
    if os.environ.get('PYTHONHASHSEED') != '0':
        os.environ['PYTHONHASHSEED'] = '0'
        os.execv(sys.executable, [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]])
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    controller(opts)


if __name__ == '__main__':
    main()
