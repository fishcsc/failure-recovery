"""LMCache MP service and native queue instrumentation for normal-capacity runs."""

from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

from experiments import save

CHUNK = 256
METRICS = ('l1_memory_usage_bytes', 'l1_usage_ratio', 'l1_evicted', 'num_chunks_loaded',
           'num_finished_stores', 'num_finished_retrieves')


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def mp_metrics(port):
    if port is None:
        return {}
    with urlopen(f'http://127.0.0.1:{port}/metrics', timeout=2) as response:
        body = response.read().decode()
    values = Counter()
    for line in body.splitlines():
        if not line.startswith('lmcache_mp_'):
            continue
        label, value, *_ = line.split()
        name = label.split('{', 1)[0].removeprefix('lmcache_mp_').removesuffix('_total')
        if name in METRICS:
            values[name] += float(value)
    return dict(values)


@contextmanager
def cache_server(output, capacity):
    port, metrics_port = free_port(), free_port()
    while metrics_port == port:
        metrics_port = free_port()
    cmd = [str(Path(sys.executable).with_name('lmcache')), 'server', '--host', '127.0.0.1',
           '--port', str(port), '--http-port', str(metrics_port), '--chunk-size', str(CHUNK),
           '--l1-size-gb', str(capacity), '--eviction-policy', 'LRU']
    save(output / 'lmcache_command.json', cmd)
    with (output / 'lmcache.log').open('w') as log:
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError('LMCache MP server startup failed; see lmcache.log')
                try:
                    mp_metrics(metrics_port)
                    with socket.create_connection(('127.0.0.1', port), timeout=1):
                        break
                except OSError:
                    time.sleep(.5)
            else:
                raise TimeoutError('LMCache MP server not ready')
            yield port, metrics_port
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


class QueueRecorder:
    """Record queue changes at native scheduler transitions."""

    def __init__(self, scheduler, start):
        self.scheduler = scheduler
        self.start = start
        self.events = [(0., *scheduler.get_request_counts())]

    def observe(self, method):
        def recorded(*args, **kwargs):
            result = method(*args, **kwargs)
            counts = self.scheduler.get_request_counts()
            if counts != self.events[-1][1:]:
                self.events.append((time.monotonic() - self.start, *counts))
            return result

        return recorded

    @contextmanager
    def record(self):
        methods = {name: getattr(self.scheduler, name)
                   for name in ('add_request', 'schedule', 'update_from_output')}
        try:
            for name, method in methods.items():
                setattr(self.scheduler, name, self.observe(method))
            yield
        finally:
            for name, method in methods.items():
                setattr(self.scheduler, name, method)


def queue_means(events, begin, end):
    running = waiting = 0.
    for i, (time_s, active, queued) in enumerate(events):
        if time_s >= end:
            break
        next_s = events[i + 1][0] if i + 1 < len(events) else end
        width = max(0., min(next_s, end) - max(time_s, begin))
        running += active * width
        waiting += queued * width
    return running / (end - begin), waiting / (end - begin)
