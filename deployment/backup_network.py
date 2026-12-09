"""Transfer READY KV from one source to destination hosts over a shared link."""

import time


def schedule_round(round_, block_bytes, bytes_per_second):
    ready = round_['ready']
    transfers = sorted((ready[key], rank, worker, key)
        for rank, (worker, key) in enumerate(round_['transfers']) if key in ready)
    channel = round_['start']
    ends = {}
    for release, _, worker, key in transfers:
        channel = max(channel, release) + block_bytes / bytes_per_second
        ends[worker, key] = channel
    return ends


def received_prefix(manifest, worker, deliveries, cutoff):
    prefix = []
    for ref in manifest['blocks']:
        if deliveries.get((worker, ref['block_key']), float('inf')) > cutoff:
            break
        prefix.append(ref)
    return prefix


def remote_prefix_credits(checkpoints, config, deliveries, cutoff):
    from failure_recovery.scheduling import _available_prefix_tokens

    limits = {r['request_id']: _available_prefix_tokens(r, config['mode'])[0] for r in checkpoints}
    return {worker: {r['request_id']: min(limits[r['request_id']],
                    16 * len(received_prefix(r['cpu_kv'], worker, deliveries, cutoff)))
                    for r in checkpoints} for worker in config['survivors']}


def mask_assignments(assignments, deliveries, cutoff):
    result = {}
    for worker, rows in assignments.items():
        result[worker] = []
        for row in rows:
            manifest = row['cpu_kv']
            prefix = received_prefix(manifest, worker, deliveries, cutoff)
            result[worker].append(dict(row, cpu_kv=dict(manifest, blocks=prefix,
                slots=[r['cpu_slot'] for r in prefix], unpublished_ready_blocks=0,
                missing_computed_tokens=max(0, row['source_computed_tokens'] - 16 * len(prefix)))))
    return result


class BackupNetwork:
    def __init__(self):
        self.rounds = []

    def observe(self, backup):
        plan = backup.core.recovery_plan
        if not plan or backup.core.step > backup.processed_step:
            return
        stamp = time.perf_counter()
        if not self.rounds or plan['version'] != self.rounds[-1]['version']:
            queues = plan['queues']
            requests = backup.snapshot_scheduler.requests
            transfers = {}
            for rank in range(max(map(len, queues.values()), default=0)):
                for worker, rows in queues.items():
                    if rank >= len(rows):
                        continue
                    rid = plan['request_ids'][rows[rank]['cohort_index']]
                    keys = backup.core.request_keys(requests[rid])
                    for pos in sorted(backup.core.owners.get(rid, ())):
                        transfers.setdefault((worker, keys[pos]), None)
            self.rounds.append(dict(version=plan['version'], step=backup.core.forecast_step,
                start=stamp, transfers=list(transfers), ready={}, pending={key for _, key in transfers}))
        current = self.rounds[-1]
        ready = {key for key in current['pending'] if backup.core.index.ref(key) is not None}
        current['ready'].update(dict.fromkeys(ready, stamp))
        current['pending'].difference_update(ready)

    def at_fault(self, source, gbps):
        cutoff = source['stopped_monotonic_s']
        round_ = next((r for r in reversed(self.rounds) if r['start'] <= cutoff), None)
        block_bytes = source['cpu_backup']['block_bytes']
        delivery = schedule_round(round_, block_bytes, gbps * 1e9 / 8) if round_ else {}
        # Only carry delivered keys that have a physical ref in the frozen source pool.
        # The coordinator still verifies the complete original CPU directory before masking it.
        physical = {b['block_key'] for r in source['checkpoints'] for b in r['cpu_kv']['blocks']}
        arrival = {(w, key): at for (w, key), at in delivery.items() if at <= cutoff and key in physical}
        stats = dict(gbps=gbps, topology='shared-source-egress', refresh='clear-and-resend',
            round_count=sum(r['start'] <= cutoff for r in self.rounds),
            round_step=round_['step'] if round_ else None,
            round_age_ms=(cutoff-round_['start'])*1000 if round_ else None,
            selected_copies=len(round_['transfers']) if round_ else 0,
            arrived_copies=sum(at <= cutoff for at in delivery.values()),
            arrived_copies_with_source_ref=len(arrival), block_bytes=block_bytes)
        return stats, arrival
