"""Compute destination-specific usable prefixes on a captured, fixed placement."""
import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

from link import Link

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from deployment.backup_network import schedule_round


def prefix_count(worker, keys, delivered):
    for idx, key in enumerate(keys):
        if (worker, key) not in delivered:
            return idx
    return len(keys)


def fixed_delivery(header, rate, delay_us):
    # Original last-round release order. Use the repository's scheduler.
    copies = [(w, k) for w, k, _ in header['fixed']]
    ready = {k: t for _, k, t in header['fixed']}
    ends = schedule_round(dict(start=0, transfers=copies, ready=ready),
                          header['block_bytes'], rate*1e9/8)
    return {key for key, t in ends.items() if t + delay_us/1e6 <= header['cutoff']}


def analyse(log, plan, rates, delay_us):
    with gzip.open(log, 'rt') as src:
        h = json.loads(next(src))
        if h['schema'] != 1:
            raise ValueError('unknown capture schema')
        dest = {r['original_request_id']: r['target_worker'] for r in plan['assignment']}
        ids = plan['original_running_ids']
        if (len(ids) != len(set(ids)) or len(ids) != len(h['manifests']) or
                set(dest) != set(ids) or len(ids) != len(plan['assignment'])):
            raise ValueError('mismatched cohort')
        routes = [(dest[rid], keys) for rid, keys in zip(ids, h['manifests'])]
        total = sum(len(keys) for _, keys in routes)
        actual = plan['network_backup']
        if 16*total != actual['source_prefix_tokens']:
            raise ValueError('capture and plan differ in source token count')
        baseline = fixed_delivery(h, actual['gbps'], 0)
        if sum(16*prefix_count(w, ks, baseline) for w, ks in routes) != actual['assigned_remote_prefix_tokens']:
            raise ValueError('could not reproduce the original zero-delay prefix count')
        links = {(rate, mode): Link(mode, h['block_bytes'], rate, delay_us)
                 for rate in rates for mode in ('incremental', 'retained')}
        last_version = None
        last_pairs = set()
        common, requested, rounds = 0, 0, 0
        for line in src:
            t, version, packed = json.loads(line)
            pairs = [(item & 3, item >> 2) for item in packed]
            if version != last_version:
                if last_version is not None:
                    common += len(last_pairs.intersection(pairs))
                    requested += len(pairs)
                rounds += 1
            last_pairs, last_version = set(pairs), version
            for nic in links.values():
                nic.publish(t, version, pairs)
    for rate in rates:
        for mode in ('clear', 'incremental', 'retained'):
            copies = (fixed_delivery(h, rate, delay_us) if mode == 'clear'
                      else links[rate, mode].finish(h['cutoff'])[0])
            counts = [prefix_count(w, keys, copies) for w, keys in routes]
            yield dict(gbps=rate, delay_us=delay_us, mode=mode, rounds=rounds,
                       cross_round_ready_overlap_pct=round(100*common/requested, 4) if requested else '',
                       requests=len(routes), requests_with_prefix=sum(n>0 for n in counts),
                       source_prefix_tokens=16*total, assigned_prefix_tokens=16*sum(counts),
                       usable_pct=round(100*sum(counts)/total, 4) if total else '')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path, help='experiment2 --output directory')
    p.add_argument('--rates', nargs='+', type=float, default=[25, 50, 100, 200])
    p.add_argument('--delay-us', type=float, default=10)
    a = p.parse_args()
    base = a.run/'private'
    state = json.loads((base/'status.json').read_text())
    if state['errors']:
        raise ValueError('inspect errors in private/status.json before analysis')
    rows = []
    for case, item in sorted(state['results'].items()):
        if not item['budget_bytes']:
            continue
        result = json.loads((base/case/'result.json').read_text())
        if any(result[k] != v for k, v in item.items()) or item['summary']['status'] != 'complete':
            raise ValueError('invalid run: '+case)
        log = base/'lmcache_logs'/case/'source.network.jsonl.gz'
        for r in analyse(log, result['plan'], a.rates, a.delay_us):
            rows.append(dict(dataset=state['config']['dataset'], case=case, **r))
    if not rows:
        raise ValueError('no completed positive-budget captures')
    out = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator='\n')
    out.writeheader()
    out.writerows(rows)


if __name__ == '__main__':
    main()
