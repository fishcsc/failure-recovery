"""Export recorded fault references and reuse compatible runs."""

import argparse
import json
from pathlib import Path
import shutil


TRACE_SETTINGS = ('source_qps', 'background_qps', 'pool_policy', 'seed', 'dataset')
ENGINE_SETTINGS = ('source_eos', 'trace_shuffle_seed', 'warmup', 'window', 'failure_delay',
                   'duration', 'recovery_drain', 'max_model_len', 'batch_tokens', 'max_num_seqs', 'gpu_util')
TRACE_FIELDS = ('source_trace', 'background_trace')


def read(path):
    return json.loads(path.read_text())


def link(source, target):
    if not source.exists():
        raise ValueError(f'Missing run artifact: {source}')
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() and target.resolve() == source.resolve():
        return
    target.symlink_to(source, target_is_directory=source.is_dir())


def reference_source(directory):
    portable = directory / 'reference_bundle.json'
    if portable.is_file():
        source = read(portable)
        for ref in source['references'].values():
            ref['journal'] = str(directory / ref['journal'])
        return source
    return read(directory / 'private/status.json')


def import_references(state, directory):
    old = reference_source(directory)
    origin, target = old['config'], state['config']
    if any(origin[key] != target[key] for key in TRACE_SETTINGS):
        raise ValueError(f'Reference workload differs from this run: {directory}')
    origin_cli, target_cli = origin['cli'], target['cli']
    if origin_cli.get('lmcache_backend', 'v1') != target_cli.get('lmcache_backend', 'v1'):
        raise ValueError('The LMCache backend differs. Record new references for the selected backend.')
    if any(origin_cli.get(key) != target_cli.get(key) for key in ENGINE_SETTINGS if key != 'source_eos') or (
            bool(origin_cli.get('source_eos')) != bool(target_cli.get('source_eos'))):
        raise ValueError(f'Reference settings differ from this run: {directory}')
    for key in TRACE_FIELDS:
        if origin['data_hashes'][origin_cli[key]] != target['data_hashes'][target_cli[key]]:
            raise ValueError(f'Reference input hash differs for {key}: {directory}')
    for key, ref in old['references'].items():
        if int(key.split('/')[0]) > target['scenes']:
            continue
        journal = Path(ref['journal']).resolve()
        if not all((journal / f'worker_{i}.json').is_file() for i in range(4)):
            raise ValueError(f'Missing four-worker reference journal: {journal}')
        reference = dict(ref, journal=str(journal))
        if key in state['references'] and state['references'][key] != reference:
            raise ValueError(f'Conflicting reference for {key}')
        state['references'][key] = reference
    return old


def import_completed(state, source, out, cases, aliases):
    old = import_references(state, source)
    origin, target = old['config'], state['config']
    if (not origin.get('host') or origin['host'] != target['host'] or origin['gpus'] != target['gpus']
            or origin['model'] != target['model'] or origin['source_hashes'] != target['source_hashes']
            or origin['cli'].get('network_gbps') != target['cli'].get('network_gbps')):
        raise ValueError('Reuse of timings requires the same host, GPU IDs, model, code snapshot and network mode. '
                         'Use --reference-from for reference-only reuse.')
    for key, measurements in old['normal'].items():
        reference = key.rsplit('/',1)[0]
        scene = reference.split('/')[0]
        if reference not in state['references'] and f'{scene}/canonical' not in state['references']:
            continue
        relative = Path('private/normal') / key / 'measurements.json'
        if read(source / relative)['metrics'] != measurements:
            raise ValueError(f'Normal measurements differ from the state: {source / relative}')
        link(source / relative, out / relative)
        state['normal'][key] = measurements
    for key, result in old['results'].items():
        prefix, name = key.rsplit('/', 1)
        label, suffix = name.split('_',1)
        normalized = (prefix, f'{aliases.get(label, label)}_{suffix}')
        target = cases.get(normalized)
        if target is None or result['reference'] not in state['references']:
            continue
        detail_source = source/'private'/key/'result.json'
        detail = read(detail_source)
        summary = detail['summary']
        if (summary != result['summary'] or detail['reference'] != result['reference']
                or detail['budget_bytes'] != result['budget_bytes'] or summary['status'] != 'complete'
                or summary['completed'] != summary['requests'] or summary['traffic']['unfinished']
                or summary['forwarding']['status'] != 'complete'):
            continue
        link(detail_source, out/'private'/target/'result.json')
        link(source/key, out/target)
        state['results'][target] = result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = reference_source(args.from_run.resolve())
    if not source['references']:
        parser.error('No fault references have been saved in the source run')
    args.output.mkdir(parents=True, exist_ok=False)
    for name, ref in source['references'].items():
        journal = Path('references')/name/'journal'
        shutil.copytree(ref['journal'], args.output/journal)
        ref['journal'] = str(journal)
    (args.output/'reference_bundle.json').write_text(json.dumps(dict(config=source['config'],
        references=source['references']), ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
