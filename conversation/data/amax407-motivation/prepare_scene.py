"""Prepare one matched E06 scene from a full journal or record only the fault boundary.
Run from the fixed experiment checkout. All input and state files stay local.
"""
from pathlib import Path
import argparse, hashlib, json, os, sys
from ReKV_E06_407_v3 import PIN, read, require, save

def prepare():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',required=True,choices=['loogle','squality'])
    ap.add_argument('--model',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--gpus',nargs=4,required=True,type=int)
    source=ap.add_mutually_exclusive_group(required=True)
    source.add_argument('--journal',type=Path,help='Existing verified injection-matched logs')
    source.add_argument('--capture',action='store_true',help='Record a new pre-failure state using 4 GPUs')
    source.add_argument('--check-only',action='store_true',help='Validate code/config, do not load model or use GPU')
    opt=ap.parse_args()
    root=Path.cwd()
    for f,h in PIN.items():
        require(hashlib.sha256((root/f).read_bytes()).hexdigest()==h,'Pinned source differs: '+f)
    require(len(set(opt.gpus))==4,'Need four distinct devices')
    sys.path.insert(0,str(root))
    from failure_recovery.main import parse_args
    from failure_recovery.engine import ReplayContext
    from failure_recovery.experiment import run_workers
    from workload import load_probe_traces
    profile=read(root/'conversation/data/amax407-local-validation/runtime-407.json')
    d=opt.dataset
    spec=profile['data'][d]; ref=spec['references']['1/lmcache_on/0.5']
    data=read(root/'data/manifest.json')
    out=opt.out.resolve(); journal=opt.journal.resolve() if opt.journal else out/'journal'
    floor=ref['lmcache_cpu_bytes']
    common=['--model',str(opt.model.expanduser().resolve()),'--gpus',*map(str,opt.gpus),
            '--trace',str(root/data[d]['path']),'--survivor-trace',str(root/data['background']['path']),
            '--source-qps',str(spec['source_qps']),'--survivor-qps','0.5','--seed','20261022',
            '--inference-replay-dir',str(journal),'--recovery-mode','resume',
            '--recovery-scheduler','kv-aware-no-balanced','--recovery-order','source',
            '--kv-min-shared-tokens','16','--backup-pool-policy','retain-active',
            '--replay-backup-mode','async','--kv-restore-mode','serial','--kv-load-policy','demand',
            '--batch-tokens','8192','--trace-order','file','--arrival','constant',
            '--max-model-len','40960','--max-num-seqs','256','--gpu-memory-utilization','0.9',
            '--warmup','60','--window','60','--failure-delay','10','180','--max-duration','300',
            '--recovery-drain','600','--ingress-policy','bounded']
    replay=common+['--inference-replay','replay','--cpu-kv-backup-bytes',
                   str(ref['gpu_blocks'][0]*ref['block_bytes']),'--backup-policy','group-prefix-priority']
    capture=common+['--inference-replay','record','--cpu-kv-backup-gb','0','--backup-policy','none']
    parse_args(replay)
    a=parse_args(capture)
    a.trace_shuffle_seed=None; a.source_submission_order=True
    a.source_eos=spec['source_eos']; a.lmcache_cpu_bytes=floor
    a.lmcache_source_log=str(out/'lmcache.log')
    print(d, 'source QPS',a.source_qps,'EOS',a.source_eos,'LMCache bytes',floor,'target s',a.failure_time_s)
    if opt.check_only:return
    for key in (d,'background'):
        require(hashlib.sha256((root/data[key]['path']).read_bytes()).hexdigest()==data[key]['sha256'],
                'Wrong input '+key)
    require((opt.model.expanduser()/'config.json').is_file(),'Model config missing')
    require(not out.exists(),'Choose a fresh private output directory')
    out.mkdir(parents=True)
    if opt.capture:
        journal.mkdir()
        inputs=out/'inputs'; inputs.mkdir()
        jobs,times=load_probe_traces(a,inputs)
        where=out/'prefailure';where.mkdir()
        ctx=ReplayContext(mode='record',directory=str(journal),inference_only=True,
                          gpu_blocks=tuple(ref['gpu_blocks']))
        run_workers(a,jobs,times,where,context=ctx,stop_at_prefailure=True)
    hashes=[]
    for w in range(4):
        f=journal/f'worker_{w}.json'
        j=read(f)
        require(j.get('inference_only') and j.get('state_signature') and j.get('steps')
                and all(s.get('signature') for s in j['steps']) and (w==0 or j.get('gpu_cache_signature'))
                and j['kv_blocks']==ref['gpu_blocks'][w],f'Worker {w} needs a full matched journal')
        hashes.append(hashlib.sha256(f.read_bytes()).hexdigest())
    save(out/'args.json',replay)
    save(out/'scene.json',dict(dataset=d,scene=1,source_eos=a.source_eos,source_qps=a.source_qps,
        recorded_here=opt.capture,lmcache_cpu_bytes=floor,source_gpu_kv_blocks=ref['gpu_blocks'],
        capture_flags=capture if opt.capture else None,journal_sha256=hashes))
    print('Full journals available. This step has not measured any recovery latency.')
if __name__=='__main__':
    os.umask(0o077)
    prepare()
