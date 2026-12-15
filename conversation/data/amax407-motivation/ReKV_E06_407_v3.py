"""E06 v3. Align Source and B2 with planned source arrivals in the fixed 407 tree.
A request's position in the running list can diverge from its original arrival rank.
The original running list is still used for placement and Shortest tie-breaking.
This version targets the fixed-order SQuALITY and LooGLE configurations.
No changes to the original checkout.
Use --prepare-only for a CPU-only source integration check. See README in replay kit.
Measurements require full journals, actual stages and GPUs. No synthetic fallback.
"""
from pathlib import Path
from collections import Counter
import argparse, csv, hashlib, json, math, os, random, shutil, statistics, subprocess, sys

PIN={
'failure_recovery/experiment.py':'e8447748600f766a3f1665ccfc74fdb4c4f49a99e1f17f3eb2ce08a3675b283b',
'failure_recovery/engine.py':'aad6a4f7ab88a3843437750cfb70d9183fb454679f664aa09fa3bd42ccbdf43b',
'failure_recovery/main.py':'18b3a06f03376446e7a9b9dac02680f621e10c767cd59820ea6fac369b428da5',
'failure_recovery/scheduling.py':'a399e5c4bb5c7774cb55170521023bbdd09342fbb734b6cb9d2f78a438d5b295',
'deployment/backup_network.py':'6cdfc0876e9b8bcb3aaa7c326520d8fe89044c276b5f3a095dfeb8fc79185dca'}
CELLS=[s+'_'+b for s in ('S1','S2') for b in ('empty','B1','B2')]
def require(test,reason):
    if not test:raise ValueError(reason)
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,x):
    with Path(p).open('x') as f:json.dump(x,f,indent=2,allow_nan=False)
def check_args(a):
    ds=os.environ['E06_DATASET']
    rate={'squality':1.5,'loogle':1.0}[ds]
    require(a.source_qps==rate and a.survivor_qps==0.5,
            f'Expected {rate} source QPS and 0.5 QPS per survivor')
    a.trace_shuffle_seed=None
    a.source_eos=(ds=='loogle')
    a.lmcache_cpu_bytes=int(os.environ.get('E06_LMCACHE_CPU_BYTES','0'))
    a.source_submission_order=True
    require(a.trace_order=='file' and a.arrival=='constant',
            'This matched experiment uses --trace-order file --arrival constant')
    a.network_gbps=float(os.environ['E06_GBPS'])
    require(a.inference_replay=='replay' and a.recovery_mode=='resume' and
            a.cpu_kv_backup_gb>0 and a.replay_backup_mode=='async' and
            a.recovery_scheduler=='kv-aware-no-balanced' and a.recovery_order=='source'
            and a.backup_policy in ('group-prefix-priority','request-fifo','recovery-queue-fifo')
            and a.kv_restore_mode=='serial' and not a.dry_run,
            'Need one matched, positive staging-pool replay. See protocol.')
    # The benchmark always uses the same pre-fault source policy in all six trials.
    # S1/S2 and empty/B1/B2 are applied only at the controlled replay boundary.
def controlled(checkpoints, config, source, deliveries, cell, slots, build):
    from deployment.backup_network import mask_assignments
    require(cell in CELLS and slots>0,'Bad E06 contrast')
    label,b=cell.split('_')
    sched=dict(config,strategy='kv-aware-no-balanced',order='source' if label=='S1' else 'prefix-shortest',
               source_submission_order=(label=='S1'),mode='resume')
    require(all(isinstance(r.get('source_arrival_s'),(int,float)) and
                math.isfinite(r['source_arrival_s']) for r in checkpoints),
            'Each request needs its original source_arrival_s. Do not infer it from the running queue.')
    source_sorted=sorted(checkpoints,key=lambda r:r['source_arrival_s'])
    require(len({r['request_id'] for r in source_sorted})==len(source_sorted),'Duplicate request ID')
    # Freeze both orders independently of backup visibility. Keep original manifests intact.
    bare=[{k:v for k,v in r.items() if k not in ('cpu_kv','cpu_ready_prefix_tokens')} for r in checkpoints]
    raw=build(bare,**sched)
    manifests={r['request_id']:r['cpu_kv'] for r in checkpoints}
    position={r['request_id']:j for j,r in enumerate(source_sorted)}
    if label=='S1':
        for items in raw.values():
            ranks=[position[r['request_id']] for r in items]
            require(ranks==sorted(ranks),'The target Source queue differs from the original source order')
    for items in raw.values():
        for r in items:r['cpu_kv']=manifests[r['request_id']]
    rows=mask_assignments(raw,deliveries,source['stopped_monotonic_s'])
    mapping={};masks={};allocation={};q=[];nbytes=int(source['cpu_backup']['block_bytes'])
    for w,items in rows.items():
        candidates={}
        for r in sorted(items,key=lambda x:position[x['request_id']]):
            keys=[]
            for ref in r['cpu_kv']['blocks']:
                if ref['logical_block']!=len(keys):break
                if 16*(len(keys)+1)>min(r['source_computed_tokens'],r['prefill_tokens']-1):break
                keys.append(ref['block_key'])
            candidates[r['request_id']]=keys
        fan=Counter(k for keys in candidates.values() for k in keys)
        require(len(fan)>=slots,f'Host {w} has {len(fan)} usable blocks, needs {slots}. No substitution.')
        shared=set(sorted(fan,key=lambda k:-fan[k])[:slots]);head=set(list(fan)[:slots])
        require(all(sum(k in a for k in keys)==next((j for j,k in enumerate(keys) if k not in a),len(keys))
                    for keys in candidates.values() for a in (shared,head)), 'Broken prefix closure')
        chosen={'B1':shared,'B2':head,'empty':set()}[b]
        masks[w]={k:digest(sorted(a)) for k,a in [('B1',shared),('B2',head)]}
        allocation[w]=dict(blocks=len(chosen),usable_bytes=nbytes*len(chosen),
                 private=sum(fan[k]==1 for k in chosen),shared=sum(fan[k]>1 for k in chosen),
                 selected=digest(sorted(chosen)))
        used=set()
        for j,r in enumerate(items):
            i=r['request_id']; keys=candidates[i]; m=r['cpu_kv']
            count=sum(k in chosen for k in keys)
            refs=m['blocks'][:count]
            require(all(z['block_key'] in chosen for z in refs),'Non-contiguous or wrong host')
            used.update(z['block_key'] for z in refs)
            r['cpu_kv']=dict(m,blocks=refs,slots=[z['cpu_slot'] for z in refs],
                   unpublished_ready_blocks=0,missing_computed_tokens=r['source_computed_tokens']-count*16)
            r['estimated_prefill_tokens']=r['prefill_tokens']-max(r['shared_prefix_tokens'],16*count)
            q.append([w,j,i]);mapping[i]=[w,keys[:count]]
        require(used==chosen,'Some chosen slots are unreachable')
    require(any(v['B1']!=v['B2'] for v in masks.values()),'The two masks coincide. Report this case separately.')
    cohort=digest([[r['request_id'],r['source_arrival_s'],r['source_computed_tokens'],list(r['prompt_token_ids']),
                    list(r['generated_token_ids'])] for r in checkpoints])
    return rows,dict(cell=cell,cohort=cohort,
        source_order=[[r['request_id'],r['source_arrival_s']] for r in source_sorted],
        running_rank_mismatches=sum(position[r['request_id']]!=j for j,r in enumerate(checkpoints)),
        placement=digest(sorted((k,v[0]) for k,v in mapping.items())),
        queue=digest(q),masks=masks,manifest=digest(mapping),allocation=allocation,ranks=q,
        order=sched['order'],scope='recovery-only mask of an already delivered staging pool')
def record(folder,plan,recovered,summary):
    md=plan['e06']; sig=[]
    for p in plan['prefailure']:
        require(p['verified'] and p['state_signature'] and
                (p['worker']==0 or p['gpu_cache_signature']),'Incomplete pre-failure verification')
        sig.append([p['worker'],p['state_signature'],p['gpu_cache_signature']])
    require(len(sig)==len(md['allocation'])+1,'Missing initial state')
    rank={i:(w,j) for w,j,i in md['ranks']}
    require(len(recovered)==len(rank) and {r['original_request_id'] for r in recovered}==set(rank),
        'Mismatched request cohort')
    values=[]
    for r in recovered:
        i=r['original_request_id'];w,j=rank[i]
        require(r['target_worker']==w and r['status']=='completed','Incomplete or moved request')
        q=r['first_scheduled_s']-r['enqueued_s'];s=r['first_s']-r['first_scheduled_s']
        L=r['first_s']-r['enqueued_s']
        require(min(q,s)>=-1e-8 and abs(q+s-L)<1e-7 and abs(L-r['ttft_ms']/1e3)<1e-6
                and abs(L-(r['queue_wait_ms']+r['scheduled_to_first_ms'])/1e3)<1e-6,'Clock mismatch')
        values.append(dict(id=i,worker=w,rank=j,L_s=L,wait_s=q,service_s=s,read_bytes=r['cpu_load_bytes'],
            recomputed=r['recomputed_tokens'],enqueued_s=r['enqueued_s'],
            output=r.get('continuation_sha256')))
    for w in md['allocation']:
        jobs=sorted((r for r in values if r['worker']==w),key=lambda v:v['rank'])
        require(all(a['enqueued_s']<=b['enqueued_s'] for a,b in zip(jobs,jobs[1:])), 'Unexpected enqueue order')
    require(summary['status']=='complete' and summary['traffic']['unfinished']==0,'Incomplete traffic')
    require(all(v['output'] for v in values),'Missing continuation checksums')
    save(Path(folder)/'e06.json',dict(**md,initial=digest(sig),requests=values,
         output_hash=digest(sorted((r['id'],r['output']) for r in values)),
         h2d_sum_worker_ms=summary['cpu_kv']['load_work_ms']))
def summarize(runs):
    require(set(runs)==set(CELLS),'Need all six cells')
    for cell,v in runs.items():require(v['cell']==cell,'Wrong arm file')
    for k in ('cohort','placement','initial','masks','output_hash'):
        require(len({digest(v[k]) for v in runs.values()})==1,'Matched replay failed: '+k)
    for s in ['S1','S2']:
        require(len({v['queue'] for k,v in runs.items() if k.startswith(s)})==1,'Queue changed')
    require(runs['S1_empty']['queue']!=runs['S2_empty']['queue'],'Orders coincide, no order contrast')
    for b in ['empty','B1','B2']:
        require(runs['S1_'+b]['manifest']==runs['S2_'+b]['manifest'],'Backup changed between orders')
    results=[]
    for cell in CELLS:
        v=runs[cell];s,b=cell.split('_');a=v['requests']
        ref=runs[s+'_empty']['requests']
        for w,m in v['allocation'].items():
            require(m['usable_bytes']==(0 if b=='empty' else runs['S1_B1']['allocation'][w]['usable_bytes']),
                    'Per-worker byte mismatch')
        L=statistics.mean(r['L_s'] for r in a)
        results.append(dict(order=s,backup=b,n=len(a),L_s=L,delta_s=statistics.mean(r['L_s'] for r in ref)-L,
            wait_s=statistics.mean(r['wait_s'] for r in a),service_s=statistics.mean(r['service_s'] for r in a),
            recomputed=sum(r['recomputed'] for r in a),restored_bytes=sum(r['read_bytes'] for r in a),
            h2d_sum_worker_ms=v['h2d_sum_worker_ms']))
    return results
def replace(path,old,new):
    s=path.read_text();require(s.count(old)==1,'Unexpected source: '+str(path))
    updated=s.replace(old,new);compile(updated,str(path),'exec');path.write_text(updated)
def stage(src,folder):
    for name,sha in PIN.items():
        require(hashlib.sha256((src/name).read_bytes()).hexdigest()==sha,'Source mismatch at '+name)
    folder.mkdir(parents=True,exist_ok=False)
    for f in src.glob('*.py'):shutil.copyfile(f,folder/f.name)
    for name in ('failure_recovery','deployment'):
        shutil.copytree(src/name,folder/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    pkg=folder/'failure_recovery'
    shutil.copyfile(Path(__file__),pkg/'e06_adapter.py')
    replace(pkg/'main.py','    args = parse_args(argv)\n','''    args = parse_args(argv)
    from failure_recovery.e06_adapter import check_args
    check_args(args)
''')
    replace(pkg/'engine.py',"if getattr(self.args, 'measure_prefailure_wall', False):\n                                    # 只统计",
            "if state['first_token_batch'] in (None, batch['batch_id']):\n                                    # 只统计")
    f=pkg/'experiment.py'
    anchor='        scheduling_ms=1000*(time.perf_counter()-schedule_started)'
    replace(f,anchor,'''        from .e06_adapter import controlled
        self.assignments, e06 = controlled(checkpoints,config,source,deliveries,
            os.environ['E06_CELL'],int(os.environ['E06_SLOTS']),build_recovery_queues)
        plan_reused=False
        append_details=None
        network_stats['assigned_remote_prefix_tokens']=sum(
            16*len(r['cpu_kv']['blocks']) for group in self.assignments.values() for r in group)
'''+anchor)
    anchor='        if append_details is not None:'
    replace(f,anchor,'''        self.plan.update(e06=e06,recovery_order=e06['order'],recovery_append_policy='frozen E06',
                         recovery_plan_locked=False)
'''+anchor)
    anchor='        write_result(self.output/RESULT_FILES[2], self.after_report)'
    replace(f,anchor,'''        from .e06_adapter import record
        record(self.output,self.plan,recovered,summary)
'''+anchor)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['squality','loogle'],required=True)
    p.add_argument('--lmcache-cpu-bytes',type=int,help='Source LMCache V1 capacity from the matched run. Use 0 only for a run without LMCache.')
    p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--args-json',type=Path);p.add_argument('--blocks',type=int,default=1024)
    p.add_argument('--gbps',type=float,default=200);p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--prepare-only',action='store_true');a=p.parse_args()
    require(a.blocks>0 and a.repeats>0 and math.isfinite(a.gbps) and a.gbps>0,'Invalid setting')
    out=a.out.resolve();root=a.repo.resolve()
    require(not out.exists(),'Choose a new output folder')
    flags=[] if a.prepare_only else read(a.args_json) if a.args_json else None
    require(isinstance(flags,list) and all(isinstance(k,str) for k in flags),'Supply --args-json with the original flag array')
    require(not any(t.split('=')[0] in ['--output','--compare-recovery-schedulers','--dry-run','--record-recovery-tokens',
            '--profile-backup-overhead','--profile-dir','--replay-diagnostics-dir'] for t in flags),'Remove output and comparison/profile flags')
    if not a.prepare_only:
        require(a.lmcache_cpu_bytes is not None and a.lmcache_cpu_bytes>=0,
                'Specify the matched source LMCache size (0 for LMCache off)')
        require('--inference-replay-dir' in flags and '--trace' in flags,'Specify full journal directory and explicit trace')
        files_by_role=read(root/'data/manifest.json')
        for flag,role in [('--trace',a.dataset),('--survivor-trace','background')]:
            require(flag in flags,'Provide the pinned source and background traces')
            path=Path(flags[flags.index(flag)+1]).expanduser()
            if not path.is_absolute(): path=root/path
            require(hashlib.sha256(path.read_bytes()).hexdigest()==files_by_role[role]['sha256'],
                    f'Input SHA256 differs from the pinned {role} trace')
        journal=Path(flags[flags.index('--inference-replay-dir')+1]).expanduser()
        if not journal.is_absolute(): journal=root/journal
        files=sorted(journal.glob('worker_*.json'))
        require(len(files)>1,'Full worker journals are missing')
        for f in files:
            steps=read(f)['steps']
            require(steps and all('signature' in s for s in steps),'Compact fault-only journal unsupported. Full replay needed.')
    copy=out/'private/source';stage(root,copy)
    save(out/'private/status.json',dict(version='e8ecf877aad34829b512853de93019c496ec1f0d + E06 v3',
        dataset=a.dataset,source_eos=(a.dataset=='loogle'),lmcache_cpu_bytes=a.lmcache_cpu_bytes,
        source_qps={'squality':1.5,'loogle':1.0}[a.dataset],survivor_qps=0.5,
        trace_order='file',arrival='constant',source_submission_order=True,
        source_sort_key='source_arrival_s (stable per target)',
        config=flags,blocks_per_worker=a.blocks,network_Gbps=a.gbps,repeats=a.repeats,original_sha256=PIN,
        staged_sha256={str(f.relative_to(copy)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(copy.rglob('*.py'))}))
    if a.prepare_only:
        print('Prepared and syntax-checked only, no GPU work performed.');return
    env=dict(os.environ,E06_DATASET=a.dataset,E06_LMCACHE_CPU_BYTES=str(a.lmcache_cpu_bytes),VLLM_BATCH_INVARIANT='1',E06_GBPS=str(a.gbps),E06_SLOTS=str(a.blocks))
    env['PYTHONPATH']=str(copy)+os.pathsep+env.get('PYTHONPATH','')
    results=[]
    for j in range(a.repeats):
        order=list(CELLS);random.Random(20261215+j).shuffle(order)
        runs={}
        for cell in order:
            dest=out/f'repeat-{j+1:02d}'/cell
            subprocess.run([sys.executable,str(copy/'failure_recovery/main.py'),*flags,'--output',str(dest)],
                            env=dict(env,E06_CELL=cell),cwd=root,check=True)
            runs[cell]=read(dest/'e06.json')
        results.extend(dict(repeat=j+1,**row) for row in summarize(runs))
        if j==0:reference=runs
        else:
            for cell in CELLS:
                for k in ['cohort','placement','queue','manifest','initial','output_hash']:
                    require(runs[cell][k]==reference[cell][k],f'Changed {k} on repetition {j+1}')
    with (out/'measured_cells.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
if __name__=='__main__':main()
