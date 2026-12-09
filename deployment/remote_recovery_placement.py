"""Place unplanned requests using the remote KV that is ready at the fault."""

from collections import defaultdict

from failure_recovery import scheduling


def _queue_work(queue, worker, tokens, ready):
    """Estimate prefill in queue order, allowing same-target APC reuse."""
    previous = []
    costs = {}
    for rid in queue:
        sequence = tokens[rid]
        shared = max((scheduling._shared_blocks(other, sequence) for other in previous), default=0)
        costs[rid] = len(sequence) - max(ready[worker][rid], shared)
        previous.append(sequence)
    return costs


@scheduling.cache_prefix_comparisons()
def estimate_work(assignments, config, ready):
    tokens = {row['request_id']: scheduling._input_tokens(row, config['mode'])
              for rows in assignments.values() for row in rows}
    scheduling._index_prefixes(tokens.values())
    costs = {worker: _queue_work([row['request_id'] for row in rows], worker, tokens, ready)
             for worker, rows in assignments.items()}
    loads = {worker: sum(rows.values()) for worker, rows in costs.items()}
    return dict(per_gpu=loads, peak_tokens=max(loads.values()), total_tokens=sum(loads.values()),
                per_request={rid: cost for rows in costs.values() for rid, cost in rows.items()})


@scheduling.cache_prefix_comparisons()
def place_remote_additions(assignments, plan, checkpoints, ready, *, fast=False):
    """Keep the published queues and choose targets only for their missing requests.

    `ready[worker][rid]` is the continuous CPU prefix delivered before the
    fault. This function reads it without changing the transfer schedule.
    """
    config = plan['config']
    workers = config['survivors']
    planned = set(plan['request_ids'])
    rows, _ = scheduling._prepare(checkpoints, workers, config['mode'])
    tokens = {row['request_id']: row['_tokens'] for row in rows}
    scheduling._index_prefixes(tokens.values())
    source_rank = {row['request_id']: row['_index'] for row in rows}
    by_id = {row['request_id']: row for queue in assignments.values() for row in queue}
    old = {worker: [row['request_id'] for row in assignments[worker]
                    if row['request_id'] in planned] for worker in workers}
    groups = defaultdict(list)
    for row in rows:
        rid = row['request_id']
        if rid not in planned:
            key = scheduling._prefix_key(tokens[rid], source_rank[rid], config['min_shared_tokens'])
            groups[key].append(rid)
    additions = {worker: [] for worker in workers}
    loads = {worker: sum(_queue_work(old[worker], worker, tokens, ready).values())
             for worker in workers}
    if fast:
        old_loads = loads
        old_peak = max(loads.values())
        unplanned = [rid for group in groups.values() for rid in group]
        old_shared = {worker: {rid: max(
            (scheduling._shared_blocks(tokens[prior], tokens[rid]) for prior in old[worker]), default=0)
            for rid in unplanned} for worker in workers}
    decisions = []

    def group_order(group):
        unconsolidated = sum(len(tokens[rid]) - max(ready[w][rid] for w in workers) for rid in group)
        return -unconsolidated, min(source_rank[rid] for rid in group)

    def best_target(group, current, current_loads):
        alternatives = []
        for worker in workers:
            queued = sorted(current[worker] + group, key=source_rank.__getitem__)
            candidate = dict(current_loads)
            if fast:
                previous = []
                added = 0
                for rid in queued:
                    sequence = tokens[rid]
                    shared = max((scheduling._shared_blocks(other, sequence) for other in previous),
                                 default=0)
                    added += len(sequence) - max(ready[worker][rid], old_shared[worker][rid], shared)
                    previous.append(sequence)
                candidate[worker] = old_loads[worker] + added
            else:
                candidate[worker] = sum(_queue_work(old[worker] + queued, worker, tokens, ready).values())
            score = (max(candidate.values()), sum(candidate.values()), candidate[worker],
                     len(old[worker]) + len(queued))
            alternatives.append((score, worker, queued, candidate))
        _, worker, queue, new_loads = min(alternatives)
        return current | {worker: queue}, new_loads

    by_checkpoint = {row['request_id']: row for row in rows}
    for group in sorted(groups.values(), key=group_order):
        whole, whole_loads = best_target(group, additions, loads)
        parts, part_loads = additions, loads
        whole_peak = max(whole_loads.values())
        # Splitting the appended requests cannot reduce any fixed old queue.
        # When even that lower bound misses the threshold, skip all split trials.
        test_split = len(group) > 1 and (not fast or whole_peak > config['split_factor'] * old_peak)
        if test_split:
            ordered = sorted((by_checkpoint[rid] for rid in group), key=lambda row: row['_tokens'])
            branches = [[row['request_id'] for row in branch] for branch in scheduling._split_group(ordered)]
            for branch in sorted(branches, key=group_order):
                parts, part_loads = best_target(branch, parts, part_loads)
        split_peak = max(part_loads.values())
        split = test_split and whole_peak > config['split_factor'] * split_peak
        additions, loads = (parts, part_loads) if split else (whole, whole_loads)
        decisions.append(dict(requests=group, split=split, whole_peak_tokens=whole_peak,
                              split_peak_tokens=split_peak if test_split else None))

    result = {}
    for worker in workers:
        result[worker] = [by_id[rid] for rid in old[worker]]
        for rid in additions[worker]:
            rank = len(result[worker])
            row = (dict(by_id[rid], target_worker=worker, queue_rank=rank) if rid in by_id
                   else scheduling._place(by_checkpoint[rid], worker, queue_rank=rank))
            result[worker].append(row)
    return result, decisions
