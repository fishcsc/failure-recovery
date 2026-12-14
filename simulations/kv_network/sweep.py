"""Reproduce the network-only sweep from the three public amax407 bundles."""
import argparse
import csv
import hashlib
import json
import random
import tarfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import isfinite
from pathlib import Path
from statistics import mean

from link import Link, MODES, TICKS, replay

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / 'conversation/data/amax407-local-validation'
SHA256 = {
    'squality': 'c31763d9dc5b4554743c32acb986151cbe35dd433c4c1a83011346e12cc699e5',
    'toolagent': '9d87db3b95190d38943e5c87968108df680876d6984bfaada1f3881ad1aa0f70',
    'loogle': 'f24a051c1d2ad71acdcf2fba3dac9ed1a1f491639a8df7b4502c7da69fe8ecaf',
}
STEP = 16
ROUNDS = 8
# Percentage replaced between plans and within a plan, extra remote copies (%).
BASE = (10, 5, 0)
CHECKS = [(0, 0, 0), (10, 0, 0), (50, 5, 0), (100, 5, 0), (10, 5, 25)]


def traces():
    for name, sha in SHA256.items():
        path = ARCHIVE / (name + '.tar.xz')
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f'Wrong reference bundle: {path}')
        with tarfile.open(path, 'r:xz') as tar:
            def read(p):
                return json.load(tar.extractfile(name + '/' + p))
            refs = read('reference_bundle.json')['references']
            for scene in (1, 2, 3):
                canonical = refs[f'{scene}/canonical']
                for budget in (20, 50, 80):
                    ref = refs[f'{scene}/lmcache_on/{budget/100}']
                    journal = read(ref['journal'] + '/worker_0.json')
                    stamps = [s['end_s'] for s in journal['steps'][-ROUNDS*STEP:]]
                    cutoff = ref['failure_s']
                    if (len(stamps) != ROUNDS*STEP or stamps != sorted(stamps)
                            or stamps[-1] > cutoff or canonical['block_bytes'] != ref['block_bytes']):
                        raise ValueError(f'Bad timeline or inconsistent KV block size: {name}, {scene}')
                    yield (name, scene, budget, canonical['blocks'] * budget // 100,
                           canonical['block_bytes'], stamps, cutoff, len(ref['progress']))


def snapshots(count, churn, mid, extra):
    """Controlled copy identity changes. No prompt or user token content."""
    keys = list(range(count))
    next_key = count
    for version in range(ROUNDS):
        for offset, percent in ((0, churn if version else 0), (STEP//2, mid)):
            if offset and not percent:
                continue
            # Pair the same mid-round replacements across churn scenarios.
            rng = random.Random(20261214 + 2*version + int(offset != 0))
            for i in rng.sample(range(count), count * percent // 100):
                keys[i] = next_key
                next_key += 1
            pairs = [(1 + i % 3, k) for i, k in enumerate(keys)]
            n_extra = count * extra // 100
            pairs += [(1 + (i+1) % 3, keys[i]) for i in range(n_extra)]
            yield version, offset, pairs


def trial(job):
    trace, profile, rates, delay = job
    name, scene, budget, n, size, stamps, cutoff, requests = trace
    churn, mid, extra = profile
    changes = list(snapshots(n, *profile))
    rows = []
    for age in range(STEP):
        # age 0 = publication at last step end. Other phases rotate the
        # publication grid while leaving the recorded interruption untouched.
        events = [(stamps[STEP-1-age+v*STEP+offset], v, pairs)
                  for v, offset, pairs in changes if v < ROUNDS-1 or offset <= age]
        start = stamps[-1-age]
        latest = events[-1][2]
        desired = len(latest)
        for rate in rates:
            nic = Link('clear', size, rate, delay)
            cold_capacity = max(0, (round(cutoff*TICKS)-round(start*TICKS)-nic.delay)//nic.service)
            for mode in MODES:
                copies, sent = replay(events, mode=mode, block_bytes=size, gbps=rate,
                                      delay_us=delay, failure_s=cutoff)
                counts = [0, 0, 0]
                for worker, key in copies:
                    counts[worker-1] += 1
                if len(copies) > desired or (mode != 'retained' and len(copies) > cold_capacity):
                    raise AssertionError('causality or link capacity violated')
                rows.append(dict(dataset=name, scene=scene, budget_pct=budget,
                    requests=requests, churn_pct=churn, mid_pct=mid, extra_pct=extra,
                    gbps=rate, delay_us=delay, mode=mode, phase_steps=age,
                    window_ms=round(1000*(cutoff-start), 6), block_bytes=size,
                    source_blocks=n, target_copies=desired, cold_limit=min(desired,cold_capacity),
                    delivered=len(copies), dst1=counts[0], dst2=counts[1], dst3=counts[2],
                    coverage_pct=100*len(copies)/desired, traffic_gib=sent*size/(2**30)))
    return rows


def summarize(rows, fields):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in fields)].append(r)
    for key, group in groups.items():
        yield dict(zip(fields, key), phase_cases=len(group),
            coverage_pct=mean(r['coverage_pct'] for r in group),
            full_pct=100*mean(r['delivered'] == r['target_copies'] for r in group),
            traffic_gib=mean(r['traffic_gib'] for r in group),
            mean_window_ms=mean(r['window_ms'] for r in group),
            cold_limit_pct=100*mean(r['cold_limit']/r['target_copies'] for r in group))


def write(path, rows):
    rows = list(rows)
    with path.open('w', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=HERE.parents[1]/'runs/kv_network')
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--rates', type=float, nargs='+', default=[25, 50, 100, 200])
    p.add_argument('--delay-us', type=float, default=10, help='one-way propagation and fixed processing delay')
    p.add_argument('--quick', action='store_true', help='SQuALITY, scene 1, 50%%, baseline profile')
    p.add_argument('--details', action='store_true', help='write all per-phase rows')
    a = p.parse_args()
    if (not all(isfinite(x) and x > 0 for x in a.rates) or len(set(a.rates)) != len(a.rates)
            or not isfinite(a.delay_us) or a.delay_us < 0 or a.jobs <= 0):
        p.error('need distinct positive rates, nonnegative delay and positive worker count')
    rates = [int(x) if int(x) == x else x for x in a.rates]
    todo = []
    for trace in traces():
        if a.quick and trace[:3] != ('squality', 1, 50):
            continue
        todo.append((trace, BASE, rates, a.delay_us))
        if not a.quick and trace[2] == 50 and 50 in rates:
            todo.extend((trace, pr, [50], a.delay_us) for pr in CHECKS)
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        data = [r for group in pool.map(trial, todo) for r in group]
    a.out.mkdir(exist_ok=True, parents=True)
    profile = ['churn_pct', 'mid_pct', 'extra_pct']
    main_rows = [r for r in data if tuple(r[k] for k in profile) == BASE]
    fields = ['budget_pct', 'gbps', 'delay_us', 'mode']
    write(a.out/'summary.csv', summarize(main_rows, fields))
    write(a.out/'scenes.csv', summarize(main_rows, ['dataset', 'scene'] + fields))
    sensitivity = [r for r in data if r['budget_pct'] == 50 and r['gbps'] == 50]
    if sensitivity:
        write(a.out/'sensitivity.csv', summarize(sensitivity, profile + fields))
    if a.details:
        write(a.out/'phases.csv', data)
    print(f'{len(todo)} scene/profile jobs, {len(data)} simulations -> {a.out}')


if __name__ == '__main__':
    main()
