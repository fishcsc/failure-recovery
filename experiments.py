"""四卡迁移入口。只组织矩阵、参考现场和报告，算法直接调用 failure_recovery。

每个输出目录保存一份代码快照。恢复使用参考轨迹，正常性能另做在线测量。
"""
import argparse
from contextlib import nullcontext
from decimal import Decimal
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import traceback

from deployment.lmcache_mp import cache_server, server_entrypoint
from failure_recovery.engine import ReplayContext, valid_completion
from failure_recovery.experiment import run_workers
from failure_recovery.main import parse_args
from failure_recovery.report import metric_summary, percentile, update_latency
from scripts.reference_transfer import import_completed, import_references
from workload import load_probe_traces

ROOT = Path(__file__).resolve().parent
STRATEGIES = ('equal', 'prefill-balanced', 'kv-aware-no-balanced', 'kv-aware')
ORDERS = ('source', 'shortest', 'group-ratio')
PLACEMENTS = (('equal', 'source'), ('prefill-balanced', 'source'), ('kv-aware', 'group-ratio'))
BACKUPS = ('prefix-first', 'request-fifo', 'group-prefix-queue',
           'group-prefix-priority', 'recovery-queue-fifo')
PAPER_BACKUPS = ('prefix-first', 'request-fifo', 'group-prefix-priority')
PAPER_SCALES = ('0.2', '0.5', '0.8', '1.0')
METHODS = (('DejaVu', 'equal', 'source', 'request-fifo'),
           ('Lumen', 'prefill-balanced', 'source', 'request-fifo'),
           ('Ours', 'kv-aware', 'group-ratio', 'group-prefix-priority'))
SOURCE_FILES = ('experiments.py', 'workload.py', 'metrics.py',
                *(f'failure_recovery/{n}.py' for n in ('main', 'experiment', 'engine', 'cpu_kv', 'scheduling', 'report')),
                'deployment/backup_network.py', 'deployment/group_append_local.py',
                'deployment/remote_recovery_placement.py', 'deployment/lmcache_mp.py',
                'scripts/reference_transfer.py',
                'environment/vllm-required.json', 'data/manifest.json')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1024**2), b''):
            digest.update(part)
    return digest.hexdigest()


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def table(headers, rows):
    return '\n'.join('| ' + ' | '.join(str(x) if x is not None else '—' for x in row) + ' |'
                     for row in (headers, ['---'] * len(headers), *rows))


def number(value):
    return None if value is None else f'{value:.2f}'


def case_matrix(experiment, modes, kv_only=False, backup_policies=None, backup_scales=None):
    """零预算每种调度只跑一次，不重复三个完全相同的备份标签。"""
    cases = []
    for mode in modes:
        if experiment == 'experiment1':
            cases.extend((mode, s, s, o, 'none', '0') for s in STRATEGIES for o in ORDERS)
        elif experiment in ('experiment2', 'smoke'):
            placements = PLACEMENTS[-1:] if kv_only or experiment == 'smoke' else PLACEMENTS
            scales = backup_scales or (('1.0',) if experiment == 'smoke' else PAPER_SCALES)
            policies = backup_policies or (('prefix-first',) if experiment == 'smoke' else PAPER_BACKUPS)
            for s, o in placements:
                cases.append((mode, s, s, o, 'none', '0'))
                cases.extend((mode, s, s, o, p, z) for z in scales for p in policies)
        else:
            for label, s, o, p in METHODS:
                cases.extend((mode, label, s, o, p if z != '0' else 'none', z)
                             for z in ('0', '0.2', '0.5', '0.8', '1.0'))
    return cases


def budget_bytes(reference, scale):
    # 先按完整物理块向下取整，避免浮点误差改变实际槽位数。
    return int(Decimal(str(scale)) * reference['blocks']) * reference['block_bytes']


def reference_record(source, journal, gpu_blocks, block_bytes):
    """故障快照的 time_s 是回放边界；Full 来自实际源 running 的唯一完整块。"""
    full = source['actual_full_kv']
    if not full['blocks'] or not source['checkpoints']:
        raise RuntimeError('Reference has no interrupted requests or complete KV blocks')
    return dict(journal=str(journal), failure_s=source['time_s'], gpu_blocks=list(gpu_blocks),
                blocks=full['blocks'], block_bytes=block_bytes,
                progress={r['request_id']: [r['source_computed_tokens'], len(r['generated_token_ids'])]
                          for r in source['checkpoints']})


def online_metrics(workers, end, warmup, window):
    """以真实墙钟计量故障前窗口；逐请求 TTFT 和完成请求 TPOT 与原生基线同口径。"""
    begin = max(warmup, end-window)
    width = end-begin
    result, all_records, all_samples = [], [], []
    groups = [(r['gpu'], r.get('wall_latencies', r.get('records', [])), r['normal_step_samples'])
              for r in workers]
    for _, records, samples in groups:
        all_records.extend(records)
        all_samples.extend(samples)
    for gpu, records, samples in [*groups, ('合计', all_records, all_samples)]:
        if gpu == '合计':
            gaps = [v for r in result for v in r.pop('_gaps')]
        else:
            starts = [t for t, _, _ in samples if begin <= t < end]
            gaps = [(b-a)*1000 for a, b in zip(starts, starts[1:])]
        tokens = sum(n for _, done, n in samples if begin <= done < end)
        result.append(dict(gpu=gpu, **metric_summary(records, begin, end),
                           tokens_per_s=tokens/width, window_s=width,
                           step_ms=statistics.mean(gaps) if gaps else None,
                           p95_step_ms=percentile(gaps, 95), _gaps=gaps))
    for row in result:
        row.pop('_gaps', None)
    return result


def native_inference(engine, requests, arrivals, args, start):
    """原生 add_request/step，不安装故障调度或备份逻辑；复用相同采样和计时。"""
    from vllm import SamplingParams
    records, cursor = {}, 0
    while (elapsed := time.perf_counter()-start) < args.max_duration:
        while cursor < len(arrivals) and arrivals[cursor] <= elapsed < args.max_duration:
            row = requests[cursor]
            rid = row['request_id']
            engine.add_request(rid, {'prompt_token_ids': row['tokens']}, SamplingParams(
                temperature=0, max_tokens=row['output_length'],
                ignore_eos=row.get('ignore_eos', True), detokenize=False))
            records[rid] = dict(request_id=rid, arrival_s=arrivals[cursor], last_tokens=0,
                                first_s=None, completed_s=None, output_length=row['output_length'],
                                ignore_eos=row.get('ignore_eos', True))
            cursor += 1
            elapsed = time.perf_counter()-start
        if not engine.has_unfinished_requests():
            time.sleep(.01)
            continue
        outputs = engine.step()
        ended = time.perf_counter()-start
        for output in outputs:
            state = records[output.request_id]
            tokens = len(output.outputs[0].token_ids) if output.outputs else 0
            if output.finished and not valid_completion(output.outputs, tokens,
                    state['output_length'], state['ignore_eos']):
                raise RuntimeError(f'Unexpected native completion: {output.request_id}')
            update_latency(state, tokens, ended, output.finished)
    pending = [r for r, s in records.items() if s['completed_s'] is None]
    if pending:
        engine.abort_request(pending)
    return dict(records=list(records.values()))


def gpu_status(gpus):
    command = ['nvidia-smi', '--query-gpu=index,name,memory.total,memory.used', '--format=csv,noheader,nounits']
    rows = subprocess.check_output(command, text=True)
    devices = {int(parts[0]): (parts[1].strip(), int(parts[2]), int(parts[3]))
               for line in rows.splitlines() if (parts := line.split(','))}
    if any(g not in devices for g in gpus):
        raise RuntimeError(f'GPU indices unavailable: requested={gpus}, available={list(devices)}')
    return {g: devices[g] for g in gpus}


def wait_for_gpus(gpus, no_wait=False):
    while True:
        busy = {g: r for g, r in gpu_status(gpus).items() if r[2] > 1024}
        if not busy:
            return
        message = f'等待 GPU，尚未开始本项：{busy}（单位 MiB）'
        if no_wait:
            raise RuntimeError(message)
        print(message, flush=True)
        time.sleep(30)


def preflight(cli, modes):
    """检查旧迁移环境和本地路径，不升级 Torch/CUDA，也不猜测模型位置。"""
    if not (cli.model/'config.json').is_file():
        raise ValueError(f'Missing model config: {cli.model}/config.json; set MODEL or --model')
    for path in (cli.source_trace, cli.background_trace):
        if not path.is_file():
            raise ValueError(f'Missing {path}; run scripts/prepare_data.py first')
    import vllm
    source = Path(vllm.__file__).resolve().parent.parent
    required = json.loads((ROOT/'environment/vllm-required.json').read_text())
    wrong = [name for name, digest in required['files'].items()
             if not (source/name).is_file() or sha256(source/name) != digest]
    if wrong:
        raise RuntimeError(f'vLLM source differs from the migrated baseline: {wrong}; see docs/MIGRATION.md')
    versions = {name: importlib.metadata.version(name) for name in ('torch', 'vllm', 'transformers', 'numpy')}
    import torch
    versions['torch_cuda'] = torch.version.cuda
    if 'on' in modes:
        mp_lazy = getattr(cli, 'lmcache_backend', 'v1') == 'mp-lazy'
        versions['lmcache'] = importlib.metadata.version('lmcache')
        if versions['lmcache'] != '0.5.6':
            raise RuntimeError('The verified LMCache integration requires lmcache==0.5.6')
        requirements = importlib.metadata.requires('lmcache') or []
        if (torch.version.cuda or '').startswith('12.') and any(
                r.lower().startswith('cupy-cuda13x') for r in requirements):
            raise RuntimeError('This LMCache wheel targets CUDA13; use scripts/install_lmcache.sh '
                               'to build v0.5.6 for the existing CUDA12.9 Torch')
        if mp_lazy and not os.access(server_entrypoint(), os.X_OK):
            raise RuntimeError(f'Missing executable for LMCache MP: {server_entrypoint()}')
        if mp_lazy:
            versions['lmcache_backend'] = 'mp-lazy/eviction-aware/0s'
        if not cli.skip_gpu_check:
            # 在短命子进程检查CUDA扩展，避免协调进程长期持有一张卡的CUDA上下文。
            probe = ('from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector'
                     if mp_lazy else
                     'from lmcache.v1.gpu_connector.gpu_connectors import device_ops, lmcache_native; '
                     'assert callable(device_ops.multi_layer_kv_transfer)')
            subprocess.run([sys.executable, '-c', probe], check=True,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(cli.gpus[0])))
        else:
            versions['lmcache_extension_check'] = 'skipped (no GPU check requested)'
    if not cli.skip_gpu_check:
        versions['gpus'] = gpu_status(cli.gpus)
    print(json.dumps(versions, ensure_ascii=False), flush=True)
    return versions


def build_args(cli):
    source_qps = cli.source_qps or {'squality': 1.5, 'toolagent': .4, 'loogle': 1.0}[cli.dataset]
    args = parse_args(['--gpus', *map(str, cli.gpus), '--model', str(cli.model),
        '--trace', str(cli.source_trace), '--survivor-trace', str(cli.background_trace),
        '--source-qps', str(source_qps), '--survivor-qps', str(cli.background_qps),
        '--trace-order', 'file', '--arrival', 'constant', '--warmup', str(cli.warmup),
        '--window', str(cli.window), '--failure-delay', *map(str, cli.failure_delay),
        '--max-duration', str(cli.duration), '--recovery-drain', str(cli.recovery_drain),
        '--max-model-len', str(cli.max_model_len), '--batch-tokens', str(cli.batch_tokens),
        '--max-num-seqs', str(cli.max_num_seqs), '--gpu-memory-utilization', str(cli.gpu_util),
        '--seed', str(cli.seed), '--ingress-policy', 'bounded', '--recovery-mode', 'resume',
        '--backup-pool-policy', cli.pool_policy, '--kv-load-policy', 'demand',
        '--kv-restore-mode', 'serial', '--replay-backup-mode', 'async', '--manifest-mode', 'delta'])
    args.source_submission_order = True
    args.trace_shuffle_seed = getattr(cli, 'trace_shuffle_seed', None)
    args.source_eos = getattr(cli, 'source_eos', False)
    args.cpu_kv_backup_bytes = 0
    return args


def write_reports(out, state):
    config = state['config']
    network = config.get('cli', {}).get('network_gbps')
    topology = f'共享出口 {network:g} Gbps 仿真' if network else '源端 CPU 备份'
    if config.get('cli', {}).get('lmcache_backend') == 'mp-lazy':
        topology += '，LMCache MP lazy offloading（EVICTION_AWARE，0 s）'
    head = (f"{config['dataset']} / {config['experiment']}，GPU {config['gpus']}，"
            f"源 {config['source_qps']} QPS，背景每卡 {config['background_qps']} QPS，{topology}。\n\n"
            f"状态：**{state['status']}**；恢复完成 {len(state['results'])}/{state['planned']}；"
            f"异常 {len(state['errors'])}；当前 {state['current']}。\n\n")
    normal = []
    for key, rows in state['normal'].items():
        # key 含 scene/mode/scale，原生与框架行的前缀相同，便于逐档配对。
        baseline = {r['gpu']: r for r in state['normal'].get(key.rsplit('/', 1)[0]+'/native', [])}
        for row in rows:
            native = baseline.get(row['gpu'], {}).get('tokens_per_s', 0)
            normal.append([key, row['gpu'], number(row['tokens_per_s']),
                number(100*(1-row['tokens_per_s']/native)) if native else None,
                number(row.get('avg_ttft_ms')), number(row.get('p95_ttft_ms')),
                number(row.get('avg_tpot_ms')), number(row.get('step_ms'))])
    (out/'before_failure.md').write_text('# 故障前正常推理\n\n'+head+
        '全部为独立在线物理窗口，未采用恢复回放时钟；预热不保证系统稳定。'
        'LMCache 只在源开启，容量为 2×源 GPU KV 池减去备份预算；off 模式不启用。\n\n'+
        table(['现场/模式/档位/配置', 'GPU', '输出tokens/s', '相对原生下降%',
               '平均TTFT ms', 'P95 TTFT ms', '平均TPOT ms/token', '平均Step ms'], normal)+'\n')
    refs = [[k, number(r['failure_s']), len(r['progress']), r['blocks'],
             number(r['blocks']*r['block_bytes']/1e9)] for k, r in state['references'].items()]
    links = [[k, number(v['budget_bytes']/1e9), f'[请求/组/备份/分卡]({k}/failure_schedule.md)']
             for k, v in state['results'].items()]
    errors = '\n'.join(f'- {k}: {v.strip().splitlines()[-1]}' for k, v in state['errors'].items())
    (out/'failure_schedule.md').write_text('# 现场、备份与调度\n\n'+head+
        'Full 取本场景无 LMCache 参考的实际 running 唯一完整 KV 块，不取最大 GPU 池。'
        '同模式/档位的各方法使用同一参考。故障点校验源 running ID，Decode 允许 3 tokens 误差，'
        'Prefill 精确校验。LMCache 容量改变时独立录制参考，不宣称跨档位现场完全一致。\n\n'+
        table(['参考', '故障秒数', 'running数', '实际唯一完整块', '实际Full GB'], refs)+'\n\n'+
        table(['组合', '预算GB', '明细'], links)+'\n\n'+errors+'\n')
    recovery = []
    for key, row in state['results'].items():
        s = row['summary']
        recovery.append([key, s['requests'], number(s['avg_ttfo_ms']), number(s['p95_ttfo_ms']),
            number(s['avg_tpot_ms']), row['prefill_by_gpu'], f'[逐请求/批次]({key}/after_recovery.md)'])
    aggregate = ''
    if config['experiment'] == 'overview':
        cells = []
        for mode in config['modes']:
            for scale in ('0', '0.2', '0.5', '0.8', '1.0'):
                for method in ('全部重算', 'DejaVu', 'Lumen', 'Ours'):
                    target = 'DejaVu' if method == '全部重算' else method
                    z = '0' if method == '全部重算' else scale
                    selected = [r for k, r in state['results'].items()
                                if f'/lmcache_{mode}/{z}/' in k
                                and k.rsplit('/', 1)[-1].startswith(target+'_')]
                    values = [v for r in selected for v in r['ttfo_ms']]
                    cells.append([mode, scale, method, f"{len(selected)}/{config['scenes']}", len(values),
                                  number(statistics.mean(values)) if values else None,
                                  number(percentile(values, 95))])
        aggregate = '## 合并逐请求统计\n\n仅包含成功现场，先核对完成数，避免不同现场集直接比较。\n\n'+table(
            ['LMCache', '预算×Full', '方法', '成功现场', '请求数', '平均TTFO ms', 'P95 TTFO ms'], cells)+'\n\n'
    note = ('Overview 中“全部重算”复用同场景/模式 DejaVu 的 0 档，所有组均开启原生 APC；'
            '此名称指不恢复源 CPU KV，不禁止幸存实例 APC。\n\n' if config['experiment'] == 'overview' else '')
    (out/'after_recovery.md').write_text('# 故障后恢复\n\n'+head+note+aggregate+
        'TTFO 从源停止到各请求首个新续接 token，含协调、排队、H2D、补算。'
        '实际 Prefill 按各请求自己的首输出截断，非等待全体算完。各现场单独报告 P95，不平均各现场 P95。\n\n'+
        table(['组合', '完成请求', '平均TTFO ms', 'P95 TTFO ms', '平均TPOT ms/token',
               '各GPU首输出前实际Prefill tokens', '明细'], recovery)+'\n')


def run_matrix(cli, args, requests, arrivals, modes):
    out, private = cli.output, cli.output/'private'
    cases = case_matrix(cli.experiment, modes, cli.kv_only,
                        getattr(cli, 'backup_policies', None), getattr(cli, 'backup_scales', None))
    model = json.loads((cli.model/'config.json').read_text())
    text = model.get('text_config') or model
    block_bytes = 16*2*2*text['num_hidden_layers']*text['num_key_value_heads']*text.get(
        'head_dim', text['hidden_size']//text['num_attention_heads'])
    config = dict(dataset=cli.dataset, experiment=cli.experiment, gpus=cli.gpus, host=socket.gethostname(),
        model=str(cli.model), source_qps=args.source_qps, background_qps=args.survivor_qps,
        scenes=cli.scenes, modes=modes, pool_policy=cli.pool_policy, seed=cli.seed,
        cli={k: str(v) if isinstance(v, Path) else v for k, v in vars(cli).items() if k not in ('frozen', 'scene')},
        source_hashes={n: sha256(ROOT/n) for n in SOURCE_FILES},
        data_hashes={str(p): sha256(p) for p in (cli.source_trace, cli.background_trace)})
    status = private/'status.json'
    state = json.loads(status.read_text()) if status.exists() else dict(
        config=config, status='准备中', current='—', references={}, normal={}, results={}, errors={},
        planned=cli.scenes*len(cases))
    if state['config'] != config:
        raise RuntimeError('Output settings/code/input differ; use a new output directory')
    if not status.exists() and getattr(cli, 'reference_from', None) is not None:
        import_references(state, cli.reference_from)
    if not status.exists() and getattr(cli, 'reuse_from', None) is not None:
        aliases = {label: strategy for label, strategy, _, _ in METHODS}
        destination_keys = {}
        for scene in range(1, cli.scenes+1):
            for mode, label, strategy, order, policy, scale in cases:
                prefix = f'scene_{scene}/lmcache_{mode}/{scale}'
                destination_keys[prefix, f'{strategy}_{order}_{policy}'] = f'{prefix}/{label}_{order}_{policy}'
        import_completed(state, cli.reuse_from, out, destination_keys, aliases)

    def publish():
        save(status, state)
        write_reports(out, state)

    def attempt(section, key, function):
        error_key = section+'/'+key
        if key in state[section]:
            return state[section][key]
        if error_key in state['errors']:
            return None
        state.update(status='执行中（GPU 忙时等待）', current=error_key)
        publish()
        print('START', error_key, flush=True)
        try:
            state[section][key] = function()
            print('COMPLETE', error_key, flush=True)
        except KeyboardInterrupt:
            state.update(status='已停止')
            publish()
            raise
        except Exception:
            state['errors'][error_key] = traceback.format_exc()
            print('FAILED', error_key, state['errors'][error_key].strip().splitlines()[-1], flush=True)
        publish()
        return state[section].get(key)

    def run(directory, ref, s='kv-aware', order='group-ratio', policy='none', budget=0,
            lm_bytes=0, context=None, stop=False, native=False, online=False):
        directory.mkdir(parents=True, exist_ok=True)
        case = argparse.Namespace(**vars(args))
        case.failure_time_s = ref['failure_s']
        case.recovery_scheduler = s
        case.recovery_order = 'prefix-shortest' if order == 'shortest' else order
        case.cpu_kv_backup_gb, case.cpu_kv_backup_bytes = budget/1e9, budget
        case.backup_policy = policy if budget else 'none'
        case.lmcache_cpu_bytes = lm_bytes
        log = private/'lmcache_logs'/directory.relative_to(out)/'source.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        case.lmcache_source_log = str(log)
        case.capture_actual_full, case.calibration_block_bytes = True, block_bytes
        case.measure_prefailure_wall, case.measure_normal_steps = True, online
        case.network_gbps = getattr(cli, 'network_gbps', None) if context and context.fault_only else None
        if native:
            case.max_duration = ref['failure_s']
        capture = {}
        wait_for_gpus(cli.gpus, cli.no_wait)
        server = (cache_server(log.parent, lm_bytes, cli.gpus[0])
                  if lm_bytes and getattr(cli, 'lmcache_backend', 'v1') == 'mp-lazy' else nullcontext())
        with server as mp_port:
            case.lmcache_mp_port = mp_port
            result = run_workers(case, requests, arrivals, directory, context=context, capture=capture,
                                 stop_at_prefailure=stop, native_runner=native_inference if native else None)
        return result, capture

    publish()
    if cli.dry_run:
        state.update(status='矩阵与输入预检通过；未启动 GPU')
        publish()
        print(f'DRY RUN: {cli.scenes} scenes × {len(cases)} = {state["planned"]} recovery cases', flush=True)
        return
    rng = random.Random(cli.seed)
    targets = [args.warmup+rng.uniform(*args.failure_delay) for _ in range(cli.scenes)]
    for scene, target in enumerate(targets, 1):
        if getattr(cli, 'scene', None) and scene not in cli.scene:
            continue
        def record(key, base, lm_bytes=0):
            directory = private/'references'/key
            journal = directory/'journal'
            journal.mkdir(parents=True, exist_ok=True)
            context = ReplayContext('record', str(journal), inference_only=True,
                                    gpu_blocks=tuple(base['gpu_blocks']) if base.get('gpu_blocks') else None)
            result, _ = run(directory, base, lm_bytes=lm_bytes, context=context, stop=True)
            engines = sorted(result['engines'], key=lambda e: e['worker'])
            if any(e['dtype'] not in ('torch.bfloat16', 'torch.float16') for e in engines):
                raise RuntimeError('This Full byte calibration requires FP16/BF16 KV')
            return reference_record(result['snapshots'][0], journal, [e['kv_blocks'] for e in engines], block_bytes)

        first = next(iter(state['references'].values()), {})
        base = dict(failure_s=target, gpu_blocks=first.get('gpu_blocks'))
        canonical = attempt('references', f'{scene}/canonical', lambda: record(f'{scene}/canonical', base))
        if canonical is None:
            continue
        for mode, label, s, order, policy, scale in cases:
            budget = budget_bytes(canonical, scale)
            lm_bytes = 2*canonical['gpu_blocks'][0]*block_bytes-budget if mode == 'on' else 0
            if lm_bytes < 0:
                raise RuntimeError('Backup budget exceeds the common 2×GPU CPU limit')
            ref_key = f'{scene}/lmcache_{mode}/{scale}'
            ref = canonical if mode == 'off' else attempt(
                'references', ref_key, lambda: record(ref_key, canonical, lm_bytes))
            if ref is None:
                continue
            prefix = f'{scene}/lmcache_{mode}/{scale}'
            online_context = ReplayContext(gpu_blocks=tuple(ref['gpu_blocks']))

            def measure(name, strategy=s, queue_order=order, backup=policy, size=budget, native=False):
                result, _ = run(private/'normal'/prefix/name, ref, strategy, queue_order, backup, size,
                    lm_bytes=lm_bytes, context=online_context, stop=not native, native=native, online=True)
                workers = result['results'] if native else result['snapshots']
                measured = online_metrics(workers, ref['failure_s'], args.warmup, args.window)
                save(private/'normal'/prefix/name/'measurements.json', dict(metrics=measured,
                    backup=workers[0].get('cpu_backup', {})))
                return measured

            attempt('normal', prefix+'/native', lambda: measure('native', backup='none', size=0, native=True))
            normal_name = f'{s}_{order}_{policy}' if budget else 'framework-none'
            attempt('normal', prefix+'/'+normal_name, lambda: measure(normal_name))
            key = f'scene_{scene}/lmcache_{mode}/{scale}/{label}_{order}_{policy}'

            def recover():
                context = ReplayContext('replay', ref['journal'], inference_only=True, fault_only=True,
                    source_fault_progress=ref['progress'],
                    decode_progress_tolerance=0 if cli.experiment == 'smoke' else 3,
                    gpu_blocks=tuple(ref['gpu_blocks']))
                summary, capture = run(out/key, ref, s, order, policy, budget, lm_bytes, context=context)
                if (summary['status'] != 'complete' or summary['completed'] != summary['requests']
                        or summary['traffic']['unfinished'] or summary['forwarding']['status'] != 'complete'):
                    raise RuntimeError('Recovery or forwarded requests did not finish')
                rows = capture['after']['recovery_requests']
                loaded = summary.get('cpu_kv', {}).get('loaded_tokens', 0)
                network = capture['plan'].get('network_backup')
                if network and loaded > network.get('assigned_remote_prefix_tokens', 0):
                    raise RuntimeError('Loaded more tokens than the delivered remote prefixes')
                if cli.experiment == 'smoke' and budget and not loaded:
                    raise RuntimeError('Smoke test did not actually load any CPU KV')
                continuations = {r['original_request_id']: r['continuation_sha256'] for r in rows}
                if cli.experiment == 'smoke' and budget:
                    baseline = next(r for r in state['results'].values() if not r['budget_bytes'])
                    if continuations != baseline['continuations']:
                        raise RuntimeError('CPU KV restore changed resumed token sequences in the smoke pair')
                result = dict(summary=summary, budget_bytes=budget,
                    reference=ref_key if mode == 'on' else f'{scene}/canonical',
                    normal_key=prefix+'/'+normal_name, loaded_tokens=loaded,
                    continuations=continuations,
                    ttfo_ms=[r['ttfo_ms'] for r in rows],
                    prefill_by_gpu={gpu: sum(r.get('prefill_to_first_tokens', 0) or 0 for r in rows
                                            if r['target_gpu'] == gpu) for gpu in cli.gpus[1:]})
                save(private/key/'result.json', dict(result, requests=rows, plan=capture['plan']))
                return result

            attempt('results', key, recover)
    if getattr(cli, 'scene', None):
        complete = all(f'scene_{scene}/lmcache_{mode}/{scale}/{label}_{order}_{policy}' in state['results']
                       for scene in cli.scene for mode, label, _, order, policy, scale in cases)
        selected_errors = {str(scene) for scene in cli.scene} | {f'scene_{scene}' for scene in cli.scene}
        complete = complete and not any(key.split('/')[1] in selected_errors for key in state['errors'])
        state.update(status='指定场景执行结束' if complete else '指定场景存在失败或未完成项', current='—')
        publish()
        if not complete:
            raise SystemExit(1)
        return
    state.update(status='全部完成' if len(state['results']) == state['planned'] and not state['errors']
                 else '存在失败或未完成项', current='—')
    publish()
    if state['status'] != '全部完成':
        raise SystemExit(1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', choices=('preflight', 'overview', 'experiment1', 'experiment2', 'smoke'))
    parser.add_argument('--dataset', choices=('squality', 'toolagent', 'loogle'), default='squality')
    parser.add_argument('--gpus', nargs=4, type=int, default=list(map(int, os.getenv('GPUS', '0 1 2 3').split())))
    parser.add_argument('--model', type=Path, default=Path(os.getenv('MODEL', ROOT/'models/Qwen3-8B')))
    parser.add_argument('--source-trace', type=Path)
    parser.add_argument('--background-trace', type=Path, default=ROOT/'data/qwen_traceB_blksz_16.jsonl')
    parser.add_argument('--source-qps', type=float)
    parser.add_argument('--source-eos', action='store_true',
                        help='Use native EOS for the LooGLE source within the remaining context')
    parser.add_argument('--trace-shuffle-seed', type=int,
                        help='Shuffle eligible source requests before constant arrivals; background order stays fixed')
    parser.add_argument('--background-qps', type=float, default=.5)
    parser.add_argument('--lmcache', choices=('default', 'on', 'off', 'both'), default='default')
    parser.add_argument('--lmcache-backend', choices=('v1', 'mp-lazy'), default='v1',
                        help='LMCache on mode: in-process V1 or MP EVICTION_AWARE lazy offloading')
    parser.add_argument('--scenes', type=int, default=3)
    parser.add_argument('--scene', nargs='+', type=int, help='Run only the indicated scene IDs from the fixed matrix')
    parser.add_argument('--seed', type=int, default=20261022)
    parser.add_argument('--warmup', type=float, default=60)
    parser.add_argument('--window', type=float, default=60)
    parser.add_argument('--failure-delay', nargs=2, type=float, default=[10, 180])
    parser.add_argument('--duration', type=float, default=300)
    parser.add_argument('--recovery-drain', type=float, default=600)
    parser.add_argument('--max-model-len', type=int, default=40960)
    parser.add_argument('--batch-tokens', type=int, default=8192)
    parser.add_argument('--max-num-seqs', type=int, default=256)
    parser.add_argument('--gpu-util', type=float, default=.90)
    parser.add_argument('--pool-policy', choices=('retain-active', 'reselect'), default='retain-active')
    parser.add_argument('--kv-only', action='store_true', help='实验2仅跑 kv-aware/group-ratio')
    parser.add_argument('--backup-policies', nargs='+', choices=BACKUPS,
                        help='仅实验2/smoke：选择备份策略；零备份基线始终保留')
    parser.add_argument('--backup-scales', nargs='+', choices=PAPER_SCALES,
                        help='仅实验2/smoke：选择正预算档位；零备份基线始终保留')
    parser.add_argument('--network-gbps', type=float,
                        help='Emulate a shared source egress for destination KV delivery during fault replays')
    reuse = parser.add_mutually_exclusive_group()
    reuse.add_argument('--reference-from', type=Path, help='Read fault journals from a run or portable reference bundle')
    reuse.add_argument('--reuse-from', type=Path, help='Reuse compatible references and timings from a run on this host')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--skip-gpu-check', action='store_true', help='仅preflight/dry-run可用')
    parser.add_argument('--no-wait', action='store_true', help='GPU被占用时记录本项失败并继续，不等待')
    parser.add_argument('--frozen', action='store_true', help=argparse.SUPPRESS)
    cli = parser.parse_args(argv)
    if cli.backup_policies is not None or cli.backup_scales is not None:
        if cli.experiment not in ('experiment2', 'smoke'):
            parser.error('--backup-policies/--backup-scales only apply to experiment2/smoke')
        for name in ('backup_policies','backup_scales'):
            values=getattr(cli,name)
            if values is not None and len(set(values)) != len(values):
                parser.error('--'+name.replace('_','-')+' must not contain duplicates')
    if cli.scenes < 1 or len(cli.gpus) != 4 or len(set(cli.gpus)) != 4 or min(cli.gpus) < 0:
        parser.error('Require positive scenes and four distinct GPU indices')
    if cli.scene and (cli.experiment not in ('overview', 'experiment1', 'experiment2')
                      or not set(cli.scene) <= set(range(1, cli.scenes + 1))):
        parser.error('--scene must identify scenes in the selected formal matrix')
    if cli.network_gbps is not None and (not math.isfinite(cli.network_gbps) or cli.network_gbps <= 0):
        parser.error('--network-gbps must be positive and finite')
    if (cli.reference_from or cli.reuse_from) and cli.experiment not in ('overview', 'experiment1', 'experiment2'):
        parser.error('Reference import applies to formal experiments')
    for name in ('reference_from','reuse_from'):
        if (source := getattr(cli,name)) is not None:
            setattr(cli,name,source.expanduser().resolve())
    if cli.skip_gpu_check and not (cli.dry_run or cli.experiment == 'preflight'):
        parser.error('--skip-gpu-check only applies to preflight/dry-run')
    if cli.source_qps is not None and cli.source_qps <= 0:
        parser.error('--source-qps must be positive')
    if cli.source_eos and cli.dataset != 'loogle':
        parser.error('--source-eos applies to LooGLE')
    if cli.dataset == 'loogle' and cli.experiment not in ('preflight', 'smoke') and (
            not cli.source_eos and (cli.source_qps is None or cli.trace_shuffle_seed is None)):
        parser.error('Use --source-eos for document-order LooGLE, or set the QPS and shuffle seed for fixed output')
    cli.model = cli.model.expanduser().resolve()
    default_traces = {'squality':'data/SQuALITY/processed_all/squality_requests.jsonl',
                      'toolagent':'data/toolagent_trace.jsonl',
                      'loogle':'data/loogle/loogle_tokens.jsonl'}
    cli.source_trace = (cli.source_trace or ROOT/default_traces[cli.dataset]).expanduser().resolve()
    cli.background_trace = cli.background_trace.expanduser().resolve()
    selected = cli.lmcache
    if selected == 'default':
        selected = 'off' if cli.experiment == 'smoke' and cli.lmcache_backend == 'v1' else 'on'
    if cli.lmcache_backend == 'mp-lazy' and selected == 'off':
        parser.error('--lmcache-backend mp-lazy requires LMCache on')
    modes = ['off', 'on'] if selected == 'both' else [selected]
    os.environ.update(VLLM_BATCH_INVARIANT='1', TOKENIZERS_PARALLELISM='false')
    if os.getenv('PYTHONHASHSEED') != '0':
        os.environ['PYTHONHASHSEED'] = '0'
        os.execv(sys.executable, [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]])
    versions = preflight(cli, modes)
    if cli.experiment == 'preflight':
        return
    if cli.output is None:
        parser.error('--output is required for experiments (use a new directory for new code/settings)')
    cli.output = cli.output.expanduser().resolve()
    cli.output.mkdir(parents=True, exist_ok=True)
    if not cli.frozen:
        snapshot = cli.output/'private/source'
        if not snapshot.exists():
            for name in SOURCE_FILES:
                destination = snapshot/name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT/name, destination)
        os.execv(sys.executable, [sys.executable, str(snapshot/'experiments.py'), *sys.argv[1:], '--frozen',
            '--model', str(cli.model), '--source-trace', str(cli.source_trace),
            '--background-trace', str(cli.background_trace), '--output', str(cli.output)])
    save(cli.output/'private/environment.json', versions)
    if cli.experiment == 'smoke':
        # 微型真实模型故障恢复，验证加载与续接。不能代替正常吞吐或显存压力实验。
        for label in ('source', 'background'):
            trace = cli.output/f'private/smoke_{label}.jsonl'
            trace.write_text('\n'.join(json.dumps(dict(prompt_token_ids=(
                [10]*512+[20+i]*64 if label == 'source' else [30+i]*576),
                input_length=576, output_length=256)) for i in range(12))+'\n')
            setattr(cli, 'source_trace' if label == 'source' else 'background_trace', trace)
        cli.scenes, cli.source_qps, cli.background_qps = 1, 2., 1.
        cli.warmup, cli.window, cli.failure_delay, cli.duration = 0., 1., [1., 1.], 4.
        cli.max_model_len, cli.batch_tokens, cli.max_num_seqs = 2048, 512, 8
        cli.lmcache = selected
        cli.source_eos = False
    args = build_args(cli)
    with tempfile.TemporaryDirectory(prefix='failure_inputs_') as temporary:
        requests, arrivals = load_probe_traces(args, Path(temporary))
        destination = cli.output/'private/input_traces'
        if not destination.exists():
            shutil.copytree(Path(temporary)/'input_traces', destination)
    run_matrix(cli, args, requests, arrivals, modes)


if __name__ == '__main__':
    main()
