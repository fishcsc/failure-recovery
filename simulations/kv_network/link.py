"""Causal, block-level backup replay for one shared source NIC.

A copy is (destination, physical block key). Snapshots contain the ordered
READY copies only. All event times are in seconds on the same clock.
"""
from math import ceil, isfinite

MODES = ('clear', 'incremental', 'retained')
TICKS = 10**12  # picoseconds


class Link:
    def __init__(self, mode, block_bytes, gbps, delay_us=0):
        if mode not in MODES:
            raise ValueError(mode)
        if not (block_bytes > 0 and isfinite(gbps) and gbps > 0
                and isfinite(delay_us) and delay_us >= 0):
            raise ValueError("expected positive block size and Gbps, nonnegative delay")
        self.mode = mode
        self.service = ceil(block_bytes * 8 * 1000 / gbps)
        self.delay = round(delay_us * 1_000_000)
        self.queue = []
        self.resident = set()
        self.flight = {}
        self.next_free = self.now = self.busy = 0
        self.version = None
        self.wanted = set()

    def _advance(self, stop):
        if stop < self.now:
            raise ValueError("time went backwards")
        self.now = stop
        if self.flight:
            self.resident.update(k for k, arrival in self.flight.items() if arrival <= stop)
            self.flight = {k: arrival for k, arrival in self.flight.items() if arrival > stop}
        start = self.next_free
        if self.queue and stop > start:
            # Only issue blocks whose serialization STARTS strictly before stop.
            s = self.service
            issued = min(len(self.queue), (stop - start + s - 1) // s)
            arrived = min(issued, max(0, (stop - start - self.delay) // s))
            self.resident.update(self.queue[:arrived])
            for idx in range(arrived, issued):
                self.flight[self.queue[idx]] = start + (idx + 1) * s + self.delay
            self.busy += issued * s
            self.next_free = start + issued * s
            del self.queue[:issued]
        self.next_free = max(stop, self.next_free)

    def publish(self, time_s, version, ready):
        """Publish a full ordered snapshot of live READY (worker,key) pairs."""
        if version is None or not isfinite(time_s):
            raise ValueError('missing version or invalid time')
        self._advance(round(time_s * TICKS))
        new_round = version != self.version
        self.version = version
        if not isinstance(ready, (list, tuple)):
            ready = list(ready)
        self.wanted = set(ready)
        if new_round and self.mode != 'retained':
            self.resident.clear()
            self.flight.clear()
            self.queue.clear()
        if not new_round and self.mode == 'clear':
            # Fixed list: no newly selected targets within this round.
            return
        # Invalidate stale copies. Even discarded bytes occupy the NIC until
        # serialization ends. At refresh use the new plan order for unsent copies.
        self.resident.intersection_update(self.wanted)
        self.flight = {k: t for k, t in self.flight.items() if k in self.wanted}
        missing = self.wanted.difference(self.resident, self.flight)
        self.queue = list(dict.fromkeys(k for k in ready if k in missing))

    def finish(self, failure_s):
        """Stop immediately, without draining outstanding transmissions."""
        self._advance(round(failure_s * TICKS))
        delivered = self.resident.intersection(self.wanted)
        busy = self.busy - (self.next_free - self.now)
        return delivered, busy / self.service


def replay(events, *, mode, block_bytes, gbps, delay_us, failure_s):
    """Events are (time_s, plan_version, ordered_ready_pairs). No lookahead."""
    nic = Link(mode, block_bytes, gbps, delay_us)
    for stamp, version, pairs in events:
        if stamp > failure_s:
            break
        nic.publish(stamp, version, pairs)
    return nic.finish(failure_s)
