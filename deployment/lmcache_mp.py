"""A fresh local LMCache MP server for each source-instance measurement."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import urlopen


CONNECTOR_MODULE = 'lmcache.integration.vllm.lmcache_mp_connector'


def server_entrypoint():
    return Path(sys.executable).with_name('lmcache')


def connector_settings(port):
    return dict(kv_connector='LMCacheMPConnector', kv_role='kv_both',
                kv_connector_module_path=CONNECTOR_MODULE, kv_connector_extra_config={
                    'lmcache.mp.host': '127.0.0.1', 'lmcache.mp.port': port,
                    'lmcache.mp.lazy_offload': True,
                    'lmcache.mp.lazy_offload_policy': 'EVICTION_AWARE',
                    'lmcache.mp.lazy_offload_max_deferral_seconds': 0,
                })


def verify_connector(connector):
    manager = getattr(connector, '_lazy_offload_manager', None)
    policy = type(getattr(manager, '_policy', None)).__name__
    if (type(connector).__module__ != CONNECTOR_MODULE or not getattr(connector, 'lazy_offload', False)
            or 'EvictionAware' not in policy):
        raise RuntimeError('LMCache MP EVICTION_AWARE lazy offloading did not take effect')
    print('MP LAZY VERIFIED', type(connector).__module__, policy, flush=True)


def free_port():
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        return listener.getsockname()[1]


@contextmanager
def cache_server(output, capacity_bytes, gpu):
    port, metrics_port = free_port(), free_port()
    while metrics_port == port:
        metrics_port = free_port()
    command = [str(server_entrypoint()), 'server', '--host', '127.0.0.1',
               '--port', str(port), '--http-port', str(metrics_port), '--chunk-size', '256',
               '--l1-size-gb', str(capacity_bytes / 1024**3), '--eviction-policy', 'LRU']
    (output/'lmcache_command.json').write_text(json.dumps(command, indent=2)+'\n')
    log_path = output/'lmcache_server.log'
    with log_path.open('w') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   env=os.environ | {'CUDA_VISIBLE_DEVICES': str(gpu),
                                                     'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'})
        try:
            deadline = time.monotonic()+120
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f'LMCache MP server failed to start. See {log_path}')
                try:
                    with urlopen(f'http://127.0.0.1:{metrics_port}/metrics', timeout=2):
                        pass
                    with socket.create_connection(('127.0.0.1', port), timeout=1):
                        break
                except OSError:
                    time.sleep(.5)
            else:
                raise TimeoutError(f'LMCache MP server readiness timed out. See {log_path}')
            yield port
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
