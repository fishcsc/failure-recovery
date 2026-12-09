"""Check amax406 formal-validation run settings and effective LMCache logs against amax407."""

import argparse
import ast
import json
from pathlib import Path
import re

from prepare_data import digest


PROFILE = (Path(__file__).resolve().parents[1]
           / 'conversation/data/amax407-local-validation/runtime-407.json')
LOG_MARKER = 'Creating LMCacheEngine with config:'


def read(path):
    return json.loads(path.read_text())


def compare(entries, expected, label, errors):
    for key, value in expected.items():
        if entries.get(key) != value:
            errors.append(f'{label}.{key}: expected {value!r}, got {entries.get(key)!r}')


def effective_cache(log):
    with log.open(errors='replace') as lines:
        for line in lines:
            if LOG_MARKER in line:
                config = line[line.index('{'):line.rfind('}')+1]
                return ast.literal_eval(re.sub(r'(?<=[:, ])inf(?=[, }])', "'inf'", config))
    return None


def vllm_revision(version):
    return (version or '').removesuffix('.precompiled')


def connector(engine):
    tree = ast.parse(engine.read_text())
    call = next((node for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                 and node.func.id == 'KVTransferConfig'), None)
    if call is None:
        return {}
    return {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords
            if kw.arg in ('kv_connector','kv_role') and isinstance(kw.value, ast.Constant)}


def audit(run, dataset, profile, errors):
    private = run/dataset/'private'
    if not (private/'status.json').is_file():
        print(f'{dataset}: awaiting first run')
        return
    state = read(private/'status.json')
    config, dataset_profile = state['config'], profile['data'][dataset]
    cli = config['cli']
    compare(config, profile['shared'] | {'source_qps': dataset_profile['source_qps']}, dataset, errors)
    compare(cli | {'source_eos': bool(cli.get('source_eos'))}, profile['shared_cli']
            | {k:dataset_profile[k] for k in ('source_eos','trace_shuffle_seed')}, dataset, errors)
    compare({key:config['data_hashes'].get(cli[key]) for key in dataset_profile['trace_sha256']},
            dataset_profile['trace_sha256'], f'{dataset}.input_hashes', errors)
    env = read(private/'environment.json')
    # The formal preflight checks the two vLLM source files in either build.
    expected_env = {'lmcache': profile['environment']['lmcache'],
                    'vllm': vllm_revision(profile['environment']['vllm'])}
    actual_env = env | {'vllm': vllm_revision(env.get('vllm'))}
    compare(actual_env, expected_env, f'{dataset}.environment', errors)
    differences = [f'{k}={env.get(k)} (407 {v})' for k,v in profile['environment'].items()
                   if k != 'lmcache' and env.get(k) != v]
    if differences:
        print(f'{dataset}: environment differences: {", ".join(differences)}')
    engine = profile['engine']
    compare(connector(private/'source/failure_recovery/engine.py'),
            {'kv_connector':engine['connector'],'kv_role':engine['role']},
            f'{dataset}.connector', errors)
    references = dataset_profile['references']
    for key, reference in state['references'].items():
        if key in references:
            compare(reference, {k:v for k,v in references[key].items() if k != 'lmcache_cpu_bytes'},
                    f'{dataset}.reference.{key}', errors)
    checked = 0
    for log in (private/'lmcache_logs').rglob('source.log'):
        match = re.search(r'(?:scene_|/)(\d+)/lmcache_on/(0(?:\.[258])?|1\.0)/', log.as_posix())
        if match is None:
            continue
        actual = effective_cache(log)
        if actual is None:
            continue
        expected_size = references[f'{match[1]}/lmcache_on/{match[2]}']['lmcache_cpu_bytes']/(1024**3)
        compare(actual, {'max_local_cpu_size':expected_size}, str(log), errors)
        actual.pop('max_local_cpu_size', None)
        actual.pop('lmcache_instance_id', None)
        compare(actual, profile['lmcache_resolved'], str(log), errors)
        for key in sorted(actual.keys() ^ profile['lmcache_resolved'].keys()):
            errors.append(f'{log}: resolved LMCache setting missing on one host: {key!r}')
        checked += 1
    print(f'{dataset}: checked {checked} effective LMCache logs; '
          f'{len(state["results"])} recovery cases saved')
    if state['results'] and not checked:
        errors.append(f'{dataset}: completed cases have no comparable LMCache source log')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Root of the three dataset outputs')
    parser.add_argument('--model', required=True, type=Path, help='Local Qwen3-8B directory')
    parser.add_argument('--network-gbps', type=float, help='Expected mode, omit for local validation')
    args = parser.parse_args()
    profile = read(PROFILE)
    profile['shared_cli']['network_gbps'] = args.network_gbps
    errors = []
    compare({name:digest(args.model/name) for name in profile['model_files']},
            profile['model_files'], 'Qwen3-8B model and tokenizer metadata', errors)
    for dataset in profile['data']:
        audit(args.run, dataset, profile, errors)
    if errors:
        raise SystemExit('\n'.join(errors))
    print('Configuration and available LMCache logs match amax407.')


if __name__ == '__main__':
    main()
