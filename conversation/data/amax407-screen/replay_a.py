#!/usr/bin/env python3
"""Fast CPU sensitivity screen for the CoReKV_screen.patch worktree.
Run from the root of that tree. Default: source traces checked against the
frozen bundle; --fixture explicitly enables synthetic smoke tests only.
No GPU inference, measured latency, DMA timing or background contention.
"""
import os
import sys
import time
from functools import lru_cache
sys.path.insert(0, os.getcwd())
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import workload
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
import tarfile
from types import SimpleNamespace

import experiments
from failure_recovery import cpu_kv as kv, scheduling as sched
from deployment.group_append_local import append_ablation

BASE = "e8ecf877aad34829b512853de93019c496ec1f0d"
ROOT = Path(experiments.__file__).resolve().parent
ARCHIVES = {
    "squality": "c31763d9dc5b4554743c32acb986151cbe35dd433c4c1a83011346e12cc699e5",
    "toolagent": "9d87db3b95190d38943e5c87968108df680876d6984bfaada1f3881ad1aa0f70",
    "loogle": "f24a051c1d2ad71acdcf2fba3dac9ed1a1f491639a8df7b4502c7da69fe8ecaf",
}
POLICIES = ("request-fifo", "recovery-queue-fifo", "group-prefix-priority")
MODES = ("S0", "S1", "S2", "S3")
WORKERS = [1, 2, 3]
B = sched.KV_BLOCK_TOKENS
BATCH = 8192


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()[:20]


def inputs(root, datasets):
    for d, checksum in ARCHIVES.items():
        if d not in datasets:
            continue
        path = root / (d + ".tar.xz")
        if experiments.sha256(path) != checksum:
            raise ValueError(f"Archive does not match e8ecf87: {path}")
        with tarfile.open(path) as f:
            bundle = json.load(f.extractfile(d + "/reference_bundle.json"))
        cfg = bundle["config"]
        assert cfg["dataset"] == d and cfg["pool_policy"] == "retain-active"
        assert cfg["cli"].get("lmcache_backend", "v1") == "v1"
        assert cfg["cli"]["batch_tokens"] == BATCH
        for scene in (1, 2, 3):
            refs = bundle["references"]
            canonical = refs[f"{scene}/canonical"]
            for scale in ("0.2", "0.5", "0.8"):
                ref = refs[f"{scene}/lmcache_on/{scale}"]
                assert canonical["block_bytes"] == ref["block_bytes"]
                cap = experiments.budget_bytes(canonical, scale) // ref["block_bytes"]
                assert 0 < cap <= ref["blocks"]
                assert cfg["cli"]["trace_shuffle_seed"] is None
                trace = cfg["cli"]["source_trace"]
                ref["trace"] = trace
                ref["trace_sha"] = cfg["data_hashes"][trace]
                yield (d, scene, scale, canonical["blocks"], cap, ref)


def fixture(d, ref):
    # Explicit synthetic smoke test. Never used to fill missing trace rows.
    alt = False
    # Each recorded pair is (computed tokens, generated tokens). Assume
    # decode, no speculation, and one uncomputed last output token.
    progress = dict(sorted(ref["progress"].items()))
    prompt = {rid: n + 1 - g for rid, (n, g) in progress.items()}
    assert all(g > 0 and n >= g for n, g in progress.values())
    duplicates = sum(n // B for n, g in progress.values()) - ref["blocks"]
    groups = defaultdict(list)
    if d == "toolagent":
        # A sparse 512-token trunk. Alternative changes WHICH requests hit.
        k, remainder = divmod(duplicates, 512 // B)
        assert not remainder and k + 1 <= len(progress)
        for i, rid in enumerate(sorted(progress, reverse=alt)):
            groups[0 if i <= k else i].append(rid)
        depth = {rid: (512 // B if gid == 0 else 0)
                 for gid, members in groups.items() for rid in members}
        head = 0
    else:
        # Group hypotheses. No text, document IDs, real hash or exact LCP is available.
        prev = -1000
        gid = 0
        for rid, p in prompt.items():
            if d == "squality":
                gid = int(rid[2:]) // 5
            elif abs(p - prev) > 32:
                gid += 1
            prev = p
            groups[gid].append(rid)
        # A common block can change the scheduler's 16-token grouping.
        head = int(alt)
        depth = {rid: p // B for rid, p in prompt.items()}
        adjustable = []
        for members in groups.values():
            leader = max(members, key=depth.get)
            adjustable.extend(r for r in members if r != leader)
        excess = sum(depth[r] for r in adjustable) + head * (len(groups)-1) - duplicates
        assert 0 <= excess <= sum(depth[r] - head for r in adjustable)
        for i in range(excess):
            depth[adjustable[i % len(adjustable)]] -= 1

    group_of = {rid: j for j, members in enumerate(groups.values(), 1) for rid in members}
    index, reqs = {}, {}
    for i, (rid, (computed, generated)) in enumerate(progress.items()):
        n = computed + 1
        p = prompt[rid]
        assert head * B <= depth[rid] * B <= p <= n
        tok = ((1,) * (head * B) + (100 + group_of[rid],) * ((depth[rid] - head) * B)
               + (10000 + i,) * (n - depth[rid] * B))
        keys, parent = [], 0
        # Perfectly deduplicated physical block IDs, not real vLLM block hashes.
        for pos in range(0, computed - B + 1, B):
            parent = index.setdefault((parent, tok[pos:pos+B]), len(index)+1)
            keys.append(parent)
        assert len(keys) == computed // B
        reqs[rid] = SimpleNamespace(request_id=rid, prompt_token_ids=tok[:p], output_token_ids=tok[p:],
                                    n=n, g=generated, keys=keys, arrival_time=i, gid=group_of[rid],
                                    trunk_blocks=depth[rid])
    assert len(index) == ref["blocks"], (d, len(index), ref["blocks"])
    return reqs



@lru_cache(maxsize=1)
def tokenizer(model):
    if not model:
        raise ValueError("Set MODEL to the same local tokenizer directory used on the GPU")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model, local_files_only=True)


@lru_cache(maxsize=1)
def allowed_tokens(model):
    tok = tokenizer(model)
    cfg = json.loads((Path(model)/"config.json").read_text())
    limit = (cfg.get("text_config") or cfg).get("vocab_size") or tok.vocab_size
    exclude = set(tok.all_special_ids)
    return tuple(i for i in range(min(limit, tok.vocab_size)) if i not in exclude)


@lru_cache(maxsize=3)
def prompts(d, trace, expected, model, ids):
    # Source numbering in workload.load_trace uses the unfiltered input line.
    # Only materialize rows needed by the reference bundles on this worker.
    if experiments.sha256(trace) != expected:
        raise ValueError(f"{d}: trace checksum mismatch")
    needed = set(ids)
    result = {}
    with open(trace, encoding="utf-8") as f:
        for i, line in enumerate(f):
            rid = f"TA{i:05d}"
            if rid not in needed:
                continue
            row = json.loads(line)
            if "input_length" not in row and "context" in row:
                row = workload.qa_request(row, tokenizer(model), i)
            row["request_id"] = rid
            if "prompt_token_ids" in row:
                tokens = tuple(row["prompt_token_ids"])
            else:
                assert d == "toolagent"
                tokens = tuple(workload.request_prompt(row, allowed_tokens(model), row.get("block_size") or 512))
            assert len(tokens) == row["input_length"] and min(tokens) >= 0
            result[rid] = tokens
            if len(result) == len(needed):
                break
    assert set(result) == needed, f"Missing {len(needed - set(result))} rows for {d}"
    return result


def from_trace(d, ref, model, ids):
    data = prompts(d, ROOT/ref["trace"], ref["trace_sha"], model, ids)
    index, reqs = {}, {}
    for i, (rid, (computed, generated)) in enumerate(sorted(ref["progress"].items())):
        prompt = data[rid]
        assert generated > 0 and len(prompt)+generated == computed+1, (d, rid, "progress mismatch")
        # Decode content is absent from the portable bundle. No invented cross-request reuse.
        private = (-1-i,)*generated
        tok = prompt+private
        parent, keys = 0, []
        for pos in range(0, computed-B+1, B):
            parent = index.setdefault((parent, tok[pos:pos+B]), len(index)+1)
            keys.append(parent)
        reqs[rid] = SimpleNamespace(request_id=rid, prompt_token_ids=prompt,
            output_token_ids=private, n=len(tok), g=generated, keys=keys, arrival_time=i)
    if len(index) != ref["blocks"]:
        raise ValueError(f"{d}: deduplicated blocks {len(index)} != reference {ref['blocks']}. "
                         "Check source/tokenizer and obtain actual generated tokens for duplicate prompts.")
    return reqs


def prefix(keys, selected, count):
    for j in range(count):
        if keys[j] not in selected:
            return j
    return count


def forecast(live, age, selected, mode):
    actual = {r.request_id: B * prefix(r.keys, selected, (r.n - 1 - age)//B) for r in live}
    view = [SimpleNamespace(request_id=r.request_id, prompt_token_ids=r.prompt_token_ids,
                            output_token_ids=r.output_token_ids[:r.g-age]) for r in live]
    return kv.predict_backup_queues(view, WORKERS, ready_prefix_tokens=actual,
                                    ready_mode=mode, return_plan=True)


def select(live, age, selected, cap, policy, order, groups):
    # No completions in the window. retain-active keeps all previous blocks,
    # including shared pages that a new request can reference immediately.
    owners, rows = {}, []
    for r in live:
        k = (r.n - 1 - age) // B
        owners[r.request_id] = set(range(prefix(r.keys, selected, k)))
        rows.append([(r.request_id, i, k, key, key) for i, key in enumerate(r.keys[:k])])
    flat = [b for row in rows for b in row] if policy == "request-fifo" else []
    ret = kv.choose_backup_blocks(flat, cap, policy, live, live, prediction_cache=(None, order, groups),
                                  candidate_rows=None if policy == "request-fifo" else rows,
                                  selected=dict(selected), owners=owners)
    assert selected.keys() <= ret["selected"].keys() and len(ret["selected"]) <= cap
    return ret["selected"]


def protect(reqs, cap, policy, mode, window):
    selected, plan = {}, None
    # Empty pool at the start of a controlled pre-failure window. Only
    # final survivors are included. Newly selected blocks are READY one
    # decode step later. The last pre-fault update is at age=1.
    previous = None
    refreshes = 0
    last = full_age = None
    for age in range(window, 0, -1):
        live = [r for r in reqs.values() if r.g > age]
        if not live:
            continue
        refresh = plan is None or last - age >= kv.GROUP_PLAN_REFRESH_STEPS
        if refresh:
            order, groups, plan = forecast(live, age, selected, mode)
            last, refreshes = age, refreshes + 1
        if len(selected) == cap:
            continue  # owners are reconstructed by physical key at every read
        signature = tuple((r.request_id, (r.n-1-age)//B) for r in live)
        if refresh or signature != previous:
            selected = select(live, age, selected, cap, policy, order, groups)
            if len(selected) == cap:
                full_age = age
            previous = signature
    assert plan is not None
    return selected, plan, last, refreshes, full_age


def evaluate(reqs, cap, policy, mode, window):
    selected, plan, age, calls, full = protect(reqs, cap, policy, mode, window)
    checkpoints = []
    for rid, r in reqs.items():
        covered = prefix(r.keys, selected, len(r.keys))
        checkpoints.append(dict(request_id=rid, prompt_token_ids=r.prompt_token_ids,
                                generated_token_ids=r.output_token_ids,
                                cpu_kv=dict(slots=r.keys[:covered])))
    queues, info = append_ablation(sched.restore_completed_recovery_plan, plan, checkpoints, plan["config"])
    predicted = dict(zip(plan["request_ids"], plan["forecast_ready"], strict=True))
    assert len(predicted) == len(plan["request_ids"])
    details, loads = {}, []
    for w, rows in queues.items():
        cache = set()
        work = reads = 0
        frozen = [plan["request_ids"][item["cohort_index"]] for item in plan["queues"][w]]
        assert [r["request_id"] for r in rows[:len(frozen)]] == frozen
        for rank, row in enumerate(rows):
            rid = row["request_id"]
            r = reqs[rid]
            assert rid not in details and rank == row["queue_rank"] and w == row["target_worker"]
            # Independent cross-check against the scheduler's token comparisons.
            apc = B * prefix(r.keys, cache, len(r.keys))
            ready = B * prefix(r.keys, selected, len(r.keys))
            assert row["cpu_kv"]["slots"] == r.keys[:ready // B]
            cost = r.n - max(apc, ready)
            read = max(0, ready-apc)
            assert cost > 0 and cost == row["estimated_prefill_tokens"]
            assert apc == row["shared_prefix_tokens"] and cost+read+apc == r.n
            work += cost
            reads += read
            cache.update(r.keys)
            details[rid] = dict(request=rid, worker=w, rank=rank, appended=int(rid not in predicted),
                input_tokens=r.n, generated=r.g,
                forecast_ready=predicted.get(rid), fault_ready=ready, shared=apc, import_proxy=read,
                prefill_proxy=cost, cumulative=work, cumulative_read=reads,
                round_proxy=math.ceil(work/BATCH))
        loads.append(work)
    assert set(details) == set(reqs)
    assert all(r["appended"] == (r["forecast_ready"] is None) for r in details.values())
    rr = list(details.values())
    rounds = sorted(r["round_proxy"] for r in rr)
    placement = {rid: v["worker"] for rid, v in details.items()}
    sequence = {rid: (v["worker"], v["rank"]) for rid, v in details.items()}
    summary = dict(mode=mode, policy=policy, n=len(reqs), planned=len(predicted), late=len(reqs)-len(predicted),
        forecast_age=age, forecasts=calls, first_full_age=full, selected_blocks=len(selected), split_additions=sum(
            int(x["split"]) for x in info["decisions"]), prefill=sum(loads), peak=max(loads),
        imported=sum(r["import_proxy"] for r in rr), early=sum(t == 1 for t in rounds),
        mean_round=mean(rounds), p95_round=rounds[math.ceil(.95*len(rounds))-1],
        mean_cumulative=mean(r["cumulative"] for r in rr),
        mean_cumulative_h25=mean(r["cumulative"]+.25*r["cumulative_read"] for r in rr),
        mean_cumulative_h50=mean(r["cumulative"]+.50*r["cumulative_read"] for r in rr),
        block_hash=digest(sorted(selected)), placement_hash=digest(placement), queue_hash=digest(sequence))
    for w in WORKERS:
        on_gpu = [row for row in rr if row["worker"] == w]
        summary[f"gpu{w}_requests"] = len(on_gpu)
        summary[f"gpu{w}_prefill"] = sum(row["prefill_proxy"] for row in on_gpu)
        summary[f"gpu{w}_read"] = sum(row["import_proxy"] for row in on_gpu)
    assert sum(summary[f"gpu{w}_requests"] for w in WORKERS) == len(reqs)
    return summary, details, set(selected)


def run(job):
    d, scene, scale, canonical, slots, ref, variant, model, ids, window = job
    reqs = fixture(d, ref) if variant == "fixture" else from_trace(d, ref, model, ids)
    meta = dict(variant=variant, window_steps=window, dataset=d, scene=scene, budget=scale,
                canonical_blocks=canonical, unique_blocks=ref["blocks"], capacity=slots,
                block_bytes=ref["block_bytes"])
    cells = {(mode, pol): evaluate(reqs, slots, pol, mode, window)
             for mode in MODES for pol in POLICIES}
    assert len({cells["S0", pol][0]["queue_hash"] for pol in POLICIES}) == 1
    assert len({cells[m, POLICIES[0]][0]["block_hash"] for m in MODES}) == 1
    for pol in POLICIES:
        assert cells["S0", pol][0]["placement_hash"] == cells["S2", pol][0]["placement_hash"]
    summaries = []
    for (m, p), (s, details, selected) in cells.items():
        _, blind, _ = cells["S0", p]
        _, _, q = cells[m, POLICIES[1]]
        _, _, g = cells[m, POLICIES[2]]
        moved = ahead = protected = 0
        for rid, row in details.items():
            before = blind[rid]
            row["worker_s0"], row["rank_s0"] = before["worker"], before["rank"]
            moved += before["worker"] != row["worker"]
            if row["forecast_ready"] and row["worker"] == before["worker"]:
                protected += 1
                ahead += row["rank"] < before["rank"]
        summaries.append(dict(**meta, **s, migrated_vs_s0=moved, ready_same_worker=protected,
                              ready_advanced=ahead, advance_fraction=ahead/protected if protected else None,
                              q_g_jaccard=len(q & g)/len(q | g) if q or g else None))
    return summaries


def stage_of(item):
    d, scene, scale = item[:3]
    if scene != 1:
        return 324
    if scale != "0.5":
        return 108
    return 12 if d == "squality" else 36


def write_csv(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, default=ROOT/"conversation/data/amax407-local-validation")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--stage", type=int, choices=(12, 36, 108, 324), default=324)
    parser.add_argument("--window", type=int, default=40)
    parser.add_argument("--model", default=os.environ.get("MODEL", ""))
    parser.add_argument("--fixture", action="store_true", help="Synthetic prefix smoke test only")
    args = parser.parse_args()
    if not __debug__ or args.window < 1 or args.jobs < 1:
        raise ValueError("Enable assertions and specify positive window and jobs")
    assert B == 16 and kv.GROUP_PLAN_REFRESH_STEPS == 16
    variant = "fixture" if args.fixture else "trace"
    datasets = ("squality",) if args.stage == 12 else tuple(ARCHIVES)
    cases = sorted((x for x in inputs(args.references, datasets) if stage_of(x) <= args.stage),
                   key=stage_of)
    assert len(cases)*12 == args.stage
    ids = {d: tuple(sorted({rid for x in cases if x[0] == d for rid in x[5]["progress"]}))
           for d in datasets}
    args.out.mkdir(parents=True, exist_ok=True)
    files = ["failure_recovery/"+n+".py" for n in ("scheduling", "cpu_kv")]
    files += ["deployment/group_append_local.py", "deployment/remote_recovery_placement.py",
              "workload.py", "experiments.py"]
    runtime = {n: experiments.sha256(ROOT/n) for n in files}
    runtime["runner"] = experiments.sha256(__file__)
    model_digest = None
    if not args.fixture and args.model:
        model_digest = {n: experiments.sha256(Path(args.model)/n)
                        for n in ("config.json", "tokenizer_config.json", "tokenizer.json")
                        if (Path(args.model)/n).is_file()}
    config = dict(base=BASE, kind=variant, archive_sha256=ARCHIVES, runtime_sha256=runtime,
                  tokenizer_sha256=model_digest, window=args.window, refresh=16,
                  synthetic_prefixes=args.fixture, assumptions=["source-line order; final survivors only", "private decode tokens",
                               "empty initial pool; one decode token/step; READY next step",
                               "no GPU timing, evictions, background work or transfer contention",
                               "no TTFO prediction"])
    info = args.out/"config.json"
    if info.exists() and json.loads(info.read_text()) != config:
        raise ValueError("Use a different output path when changing inputs or configuration")
    experiments.save(info, config)
    metrics = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for stage in (12, 36, 108, 324):
            if stage > args.stage:
                break
            pending = []
            for item in cases:
                if stage_of(item) != stage:
                    continue
                d, scene, scale = item[:3]
                path = args.out/f"{d}-s{scene}-{scale}.json"
                job = (*item, variant, args.model, ids[d], args.window)
                pending.append((path, None if path.exists() else pool.submit(run, job)))
            for path, future in pending:
                if future is not None:
                    experiments.save(path, future.result())
                rows = json.loads(path.read_text())
                assert len(rows) == 12 and {(r["mode"], r["policy"]) for r in rows} == {
                    (m,p) for m in MODES for p in POLICIES}
                assert all(r["variant"] == variant and path.name ==
                    f"{r['dataset']}-s{r['scene']}-{r['budget']}.json" for r in rows)
                metrics.extend(rows)
            assert len(metrics) == stage
            write_csv(args.out/f"cells_{stage}.csv", metrics)
            print(f"{variant}: {stage} cells ready in {time.monotonic()-start:.2f}s (including cached cells), no TTFO", flush=True)


if __name__ == "__main__":
    main()
