"""Group-aware append with CPU KV shared across the local target instances."""

from contextlib import nullcontext

from deployment.remote_recovery_placement import place_remote_additions
from failure_recovery import scheduling


def append_local_groups(restore, plan, checkpoints, placement_policy, config, *, fast=False,
                        ready_by_worker=None):
    if plan is None:
        raise RuntimeError('Missing completed plan in the formal group-prefix replay')
    planned = set(plan['request_ids'])
    survivors = config['survivors']
    mode = config['mode']
    late = [row for row in checkpoints if row['request_id'] not in planned]

    # Share the token objects and LCP index across old queue restoration,
    # placement and final metadata. The original implementation is retained
    # for the in-progress measurement series.
    with scheduling.cache_prefix_comparisons() if fast else nullcontext():
        if fast and not late:
            placed = restore(plan, checkpoints, placement_policy=placement_policy, **config)
            return placed, dict(decisions=[], assignments={'new': {worker: [] for worker in survivors}})
        if fast:
            prepared, _ = scheduling._prepare(checkpoints, survivors, mode)
            scheduling._index_prefixes(row['_tokens'] for row in prepared)
            prepared_by_id = {row['request_id']: row for row in prepared}
            fixed = [row for row in checkpoints if row['request_id'] in planned]
            candidates = restore(plan, fixed, placement_policy=placement_policy, **config)
            for rows in candidates.values():
                for row in rows:
                    row['recovery_id'] = prepared_by_id[row['request_id']]['recovery_id']
        else:
            candidates = restore(plan, checkpoints, placement_policy=placement_policy, **config)

        if ready_by_worker is None:
            ready = {row['request_id']: scheduling._available_prefix_tokens(row, mode)[0]
                     for row in checkpoints}
            ready_by_worker = dict.fromkeys(survivors, ready)
        placed, decisions = place_remote_additions(candidates, plan, checkpoints,
                                                     ready_by_worker, fast=fast)
        with scheduling.cache_prefix_comparisons():
            tokens = {row['request_id']: scheduling._input_tokens(row, mode) for row in checkpoints}
            scheduling._index_prefixes(tokens.values())
            for worker, rows in placed.items():
                previous = []
                for row in rows:
                    rid = row['request_id']
                    sequence = tokens[rid]
                    if rid not in planned:
                        shared = max((scheduling._shared_blocks(prior, sequence) for prior in previous), default=0)
                        row.update(shared_prefix_tokens=shared,
                                   estimated_prefill_tokens=len(sequence) - max(ready_by_worker[worker][rid], shared))
                    previous.append(sequence)
    variants = [('new', placed)] if fast else [('old', candidates), ('new', placed)]
    assignments = {name: {worker: [row['request_id'] for row in rows if row['request_id'] not in planned]
                          for worker, rows in queues.items()} for name, queues in variants}
    return placed, dict(decisions=decisions, assignments=assignments)
