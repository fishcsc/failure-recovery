"""故障请求的纯调度算法：先选目标实例，再排各实例的恢复队列。

experiment 在故障时调用；cpu_kv 在备份时也调用同一算法预测当前队列。
入口是 assign_recovery_requests 和 order_recovery_requests，不执行 GPU 操作。
"""
from collections import defaultdict, deque
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import heapq
import pickle
import struct

KV_BLOCK_TOKENS = 16  # 与当前 EngineArgs(block_size=16) 保持一致。
_PREFIX_CACHE = ContextVar('recovery_prefix_comparisons',default=None)


@contextmanager
def cache_prefix_comparisons():
    """在一次计划计算内复用精确 LCP；嵌套调用共用缓存，退出即释放引用。"""
    if _PREFIX_CACHE.get() is not None:
        yield
        return
    token=_PREFIX_CACHE.set({})
    try:
        yield
    finally:
        _PREFIX_CACHE.reset(token)


def _prepare(checkpoints, survivors, mode):
    """把检查点转为可分配请求，并保留源 running 顺序作为稳定的并列次序。"""
    if not survivors or len(set(survivors)) != len(survivors):
        raise ValueError('Recovery needs distinct surviving instances')
    if mode not in ('restart', 'resume'):
        raise ValueError('Unknown recovery mode')
    rows = []
    for index, checkpoint in enumerate(checkpoints):
        tokens = _input_tokens(checkpoint,mode)
        length = len(tokens) or checkpoint.get('input_length', 0)
        rows.append(dict(checkpoint, recovery_id=f"REC0_{checkpoint['request_id']}_{index:05d}",
                         prefill_tokens=length, _tokens=tokens, _index=index))
    return rows, {w: [] for w in survivors}


def _input_tokens(row,mode):
    """分配和队列排序共用同一个不可变输入对象，使同一对输入的 LCP 也可复用。"""
    prompt = row.get('prompt_token_ids',())
    generated = row.get('generated_token_ids',()) if mode=='resume' else ()
    cache = _PREFIX_CACHE.get()
    key = ('input',id(prompt),id(generated))
    if cache is not None and key in cache:
        return cache[key][2]
    tokens = tuple(prompt)+tuple(generated)
    if cache is not None:
        cache[key] = (prompt,generated,tokens)
    return tokens


def _place(row, worker, cost=None, **metadata):
    return dict({k:v for k,v in row.items() if not k.startswith('_')}, target_worker=worker,
                estimated_prefill_tokens=row['prefill_tokens'] if cost is None else cost, **metadata)


def _prefix_key(tokens, rank, minimum):
    return ('prefix', tokens[:minimum]) if len(tokens) > minimum else ('single', rank)


def target_prefix_groups(rows, mode, minimum):
    """在已分配的单个目标上计算前缀组，保留调度算法已生成的组。"""
    local = {}
    groups = {}
    for rank, row in enumerate(rows):
        group = row.get('recovery_group')
        if group is None:
            key = _prefix_key(_input_tokens(row, mode), rank, minimum)
            group = local.setdefault(key, f"W{row['target_worker']}_G{len(local):04d}")
        groups[row['request_id']] = group
    return groups


def assign_equal_count(checkpoints, survivors, mode='restart'):
    """基线：按源 running 顺序轮询均分请求数，返回 worker → 恢复请求列表。"""
    rows, assigned = _prepare(checkpoints, survivors, mode)
    for index, row in enumerate(rows):
        worker = survivors[index % len(survivors)]
        assigned[worker].append(_place(row, worker))
    return assigned


def assign_prefill_balanced(checkpoints, survivors, mode='restart'):
    """按扣除 READY CPU 前缀后的重算量，从长到短均衡分配。

    长度优先只决定目标，分配完成后恢复源顺序，避免把长请求强制排到目标队首。
    """
    rows, assigned = _prepare(checkpoints, survivors, mode)
    costs = {row['recovery_id']: row['prefill_tokens']-_available_prefix_tokens(row, mode)[0]
             for row in rows}
    # 只平衡新增恢复输入；将幸存实例原有负载都视为相同，而非实时读取 GPU 使用率。
    loads = dict.fromkeys(survivors, 0)
    for row in sorted(rows, key=lambda r:(-costs[r['recovery_id']],r['_index'])):
        worker = min(survivors, key=lambda w:(loads[w],len(assigned[w]),survivors.index(w)))
        cost = costs[row['recovery_id']]
        assigned[worker].append(_place(row, worker, cost))
        loads[worker] += cost
    rank = {r['recovery_id']:r['_index'] for r in rows}
    for items in assigned.values():
        items.sort(key=lambda r:rank[r['recovery_id']])
    return assigned


def _available_prefix_tokens(row, mode, cached_blocks=()):
    """统计该请求实际 READY 的 CPU 前缀和目标 GPU 的连续命中，至少留一个 token 前向。"""
    limit = max(0, (len(_input_tokens(row, mode)) - 1) // KV_BLOCK_TOKENS)
    manifest = row.get('cpu_kv') or {}
    refs = manifest.get('blocks')
    cpu_blocks = 0
    if refs is None:
        # 后台预测只传 READY 连续长度，避免为排序反复构造整个块目录。
        cpu_blocks = min(limit, len(manifest['slots']) if 'slots' in manifest else
                         max(0, row.get('cpu_ready_prefix_tokens', 0))//KV_BLOCK_TOKENS)
    else:
        for ref in refs:
            if ref['logical_block'] != cpu_blocks or cpu_blocks >= limit:
                break
            cpu_blocks += 1
    gpu_blocks = 0
    for key in row.get('recovery_block_keys', ())[:limit]:
        if key not in cached_blocks:
            break
        gpu_blocks += 1
    return cpu_blocks * KV_BLOCK_TOKENS, gpu_blocks * KV_BLOCK_TOKENS


def assign_recompute_balanced(checkpoints, survivors, mode='resume', target_cached_blocks=None,
                              source_submission_order=False):
    """逐请求选择分配后累计缺失 token 最少的目标，并更新负载与后续可共享前缀。

    CPU 仅使用故障时 READY 的完整前缀，GPU 命中来自目标故障快照。
    已分配请求预期会形成新的可复用前缀；实际淘汰和分批执行仍由 vLLM 决定。
    """
    rows, assigned = _prepare(checkpoints, survivors, mode)
    if source_submission_order:
        rows.sort(key=lambda row: row['source_arrival_s'])
    _index_prefixes(row['_tokens'] for row in rows)
    caches = target_cached_blocks or {}
    available = {row['recovery_id']: {
        worker: _available_prefix_tokens(row, mode, caches.get(worker, ()))
        for worker in survivors} for row in rows}
    shared = {row['recovery_id']: dict.fromkeys(survivors, 0) for row in rows}
    loads = dict.fromkeys(survivors, 0)
    for index, row in enumerate(rows):
        rid = row['recovery_id']
        costs = {worker: row['prefill_tokens'] - max(*available[rid][worker], shared[rid][worker])
                 for worker in survivors}
        worker = min(survivors, key=lambda w: (loads[w] + costs[w], loads[w], len(assigned[w]),
                                               survivors.index(w)))
        loads[worker] += costs[worker]
        cpu, gpu = available[rid][worker]
        assigned[worker].append(_place(row, worker, costs[worker],
            allocation_recompute_tokens=costs[worker], allocation_load_tokens=loads[worker],
            cpu_prefix_tokens=cpu, target_prefix_tokens=gpu, assigned_prefix_tokens=shared[rid][worker]))
        # 只更新当前目标，其他目标仍需独立恢复相同前缀。
        for other in rows[index + 1:]:
            oid = other['recovery_id']
            shared[oid][worker] = max(shared[oid][worker], _shared_blocks(row['_tokens'], other['_tokens']))
    return assigned


def _common_length(left, right):
    if left is right:
        return len(left)
    cache=_PREFIX_CACHE.get()
    if cache is not None and (index:=cache.get('prefix_index')) is not None:
        positions=index['positions']
        a,b=positions.get(id(left)),positions.get(id(right))
        if a is not None and b is not None:
            low,high=(a,b) if a<b else (b,a)
            level=(high-low).bit_length()-1
            values=index['minimums'][level]
            return min(values[low],values[high-(1<<level)])
    key=(id(left),id(right))
    if cache is not None and key in cache:
        return cache[key][2]
    length=_scan_common_length(left,right)
    if cache is not None:
        # 缓存同时持有 token 对象，防止对象 ID 复用误命中旧比较结果。
        cache[key]=(left,right,length)
        cache[(key[1],key[0])]=(right,left,length)
    return length


def _index_prefixes(sequences):
    """为本次计划建立精确前缀索引，避免每对长输入各扫描一次。

    字典序中两条输入的LCP等于它们之间相邻LCP的最小值；稀疏表使查询为O(1)。
    只扫描相邻输入，不使用近似哈希。索引持有输入引用，退出计划上下文即释放。
    """
    cache=_PREFIX_CACHE.get()
    if cache is None:
        return
    incoming={id(sequence):sequence for sequence in sequences}
    previous=cache.get('prefix_index')
    if previous is not None:
        if incoming.keys()<=previous['positions'].keys():
            return
        incoming.update((id(sequence),sequence) for sequence in previous['sequences'])
    elif len(incoming)<16:
        return  # 小队列继续按需比较，避免建索引的固定开销。
    ordered=sorted(incoming.values())
    adjacent=[_scan_common_length(left,right) for left,right in zip(ordered,ordered[1:])]
    minimums=[adjacent]
    half=1
    while 2*half<=len(adjacent):
        values=minimums[-1]
        minimums.append([min(values[i],values[i+half]) for i in range(len(values)-half)])
        half*=2
    lexical_order={}
    rank=0
    for i,sequence in enumerate(ordered):
        if i and not len(ordered[i-1])==len(sequence)==adjacent[i-1]:
            rank=i
        lexical_order[id(sequence)]=rank
    cache['prefix_index']=dict(sequences=ordered,positions={id(sequence):i for i,sequence in enumerate(ordered)},
                               minimums=minimums,lexical_order=lexical_order)


def _scan_common_length(left, right):
    # 在线预测会重复比较长输入，先用切片成块比较；
    # 只有首个不同块逐 token 检查，减少 Python 扫描开销；
    # 仍保留精确公共前缀长度，最后不足一块也不能丢。
    offset=0
    limit=min(len(left),len(right))
    if type(left) is type(right) and isinstance(left,(list,tuple)):
        while offset+256<=limit and left[offset:offset+256]==right[offset:offset+256]:
            offset+=256
        end=min(offset+256,limit)
    else:
        end=limit
    for index, (a,b) in enumerate(zip(left[offset:end],right[offset:end]),offset):
        if a != b:
            return index
    return limit


def _shared_blocks(left, right):
    # 估算 left 可提供的完整前缀块；当前 right 至少重算最后一个 prompt token。
    # 短 prompt 是长 prompt 的完整前缀时，left 最后一块也可供 right 复用。
    length = min(_common_length(left,right),len(right)-1)
    return max(0,length//KV_BLOCK_TOKENS*KV_BLOCK_TOKENS)


def _group_ready_prefixes(group):
    """计算同组一起加载后每个请求可用的 CPU 前缀，避免依赖字典序中的先后。

    READY 块若被另一组员备份，也能在同一目标组内复用。字典序相邻 LCP 的
    两次线性扫描即可传播可用范围；拆组后重新计算，不跨目标假设这份复用。
    """
    ready=[row.get('_cpu_prefix_tokens',0) for row in group]
    if any(ready):
        for index in range(1,len(group)):
            shared=_shared_blocks(group[index-1]['_tokens'],group[index]['_tokens'])
            ready[index]=max(ready[index],min(ready[index-1],shared))
        for index in range(len(group)-2,-1,-1):
            shared=_shared_blocks(group[index+1]['_tokens'],group[index]['_tokens'])
            ready[index]=max(ready[index],min(ready[index+1],shared))
    return ready


def _group_cost(group):
    # 共享前缀和 CPU READY 区间可能重叠，取最大覆盖范围，不能相加扣减。
    ready=_group_ready_prefixes(group)
    return sum(len(row['_tokens'])-max(ready[index],0 if index==0 else
               _shared_blocks(group[index-1]['_tokens'],row['_tokens']))
               for index,row in enumerate(group))


def _split_group(group):
    """优先按更深的前缀分支拆组；完全相同的 prompt 过重时再按数量二分。"""
    depth = _common_length(group[0]['_tokens'],group[-1]['_tokens'])//KV_BLOCK_TOKENS*KV_BLOCK_TOKENS
    children = defaultdict(list)
    for row in group:
        children[row['_tokens'][depth:depth+KV_BLOCK_TOKENS]].append(row)
    if len(children)>1:
        return list(children.values())
    middle = len(group)//2
    return [group[:middle],group[middle:]]


def assign_kv_aware(checkpoints, survivors, mode='restart', min_shared_tokens=16, split_factor=1.2):
    """按真实 token 前缀分组，扣除 READY CPU 与组内共享后按剩余计算量均衡。

    输入为检查点及幸存 worker，返回 worker → 请求列表。过重的多成员组继续拆分；
    上限为 max（最长请求的 CPU 缺失量，当前剩余总量/实例数）× split_factor。
    拆组后重新估算共享收益，不读取幸存实例原负载，也不抵扣 PENDING 块。
    """
    if min_shared_tokens<16 or min_shared_tokens%KV_BLOCK_TOKENS:
        raise ValueError('min_shared_tokens must be a positive multiple of 16')
    if not 1 <= split_factor < float('inf'):
        raise ValueError('split_factor must be finite and at least 1')
    rows, assigned = _prepare(checkpoints,survivors,mode)
    for row in rows:
        row['_cpu_prefix_tokens']=_available_prefix_tokens(row,mode)[0]
    _index_prefixes(row['_tokens'] for row in rows)
    buckets = defaultdict(list)
    for row in rows:
        if not row['_tokens']:
            raise ValueError('KV-aware scheduling requires actual prompt token IDs')
        # 小于一个有效共享前缀的请求单独成组，避免误记为可共享。
        key = _prefix_key(row['_tokens'], row['_index'], min_shared_tokens)
        buckets[key].append(row)
    pending = []
    def enqueue(group):
        # 组内内容不变时成本也不变，只在初建或拆组时计算一次。
        cost = _group_cost(group)
        heapq.heappush(pending,(-cost,min(r['_index'] for r in group),group))
        return cost
    prefix_index=(_PREFIX_CACHE.get() or {}).get('prefix_index')
    lexical=prefix_index['lexical_order'] if prefix_index else None
    for group in buckets.values():
        # 复用索引的字典序，避免再次比较长输入；相同输入仍按本次源顺序打破并列。
        enqueue(sorted(group,key=lambda r:(lexical[id(r['_tokens'])] if lexical is not None else r['_tokens'],
                                          r['_index'])))
    pending_cost = sum(-entry[0] for entry in pending)
    loads = dict.fromkeys(survivors,0)
    largest = max((r['prefill_tokens']-r['_cpu_prefix_tokens'] for r in rows),default=0)
    group_number = 0
    while pending:
        total = sum(loads.values())+pending_cost
        limit = max(largest,total/len(survivors))*split_factor
        negative_cost,_,group = heapq.heappop(pending)
        cost = -negative_cost
        pending_cost -= cost
        worker = min(survivors,key=lambda w:(loads[w],len(assigned[w]),survivors.index(w)))
        # 组太重才拆；拆到不同 GPU 会重复计算共享前段，因此每次需重新估算上限。
        if len(group)>1 and loads[worker]+cost>limit:
            for child in _split_group(group):
                pending_cost += enqueue(child)
            continue
        group_id = f'G{group_number:04d}'
        group_number += 1
        ready=_group_ready_prefixes(group)
        for index,row in enumerate(group):
            shared = 0 if index==0 else _shared_blocks(group[index-1]['_tokens'],row['_tokens'])
            # 字典序仅用于估算共享量；所有请求均直接入队，不建立放行依赖。
            assigned[worker].append(_place(row,worker,len(row['_tokens'])-max(ready[index],shared),
                recovery_group=group_id,group_position=index,shared_prefix_tokens=shared))
        loads[worker] += cost
    rank = {r['recovery_id']:r['_index'] for r in rows}
    for items in assigned.values():
        items.sort(key=lambda r:rank[r['recovery_id']])
    return assigned


@cache_prefix_comparisons()
def assign_recovery_requests(checkpoints,survivors,strategy='equal',mode='restart',
                             min_shared_tokens=16,split_factor=1.2, target_cached_blocks=None,
                             source_submission_order=False):
    """统一分配入口：按 strategy 返回 worker → 恢复请求列表。

    mode 决定是否把已生成 token 计入恢复输入；后续 waiting/未来流量单独转发。
    """
    if strategy=='equal':
        return assign_equal_count(checkpoints,survivors,mode)
    if strategy=='prefill-balanced':
        return assign_prefill_balanced(checkpoints,survivors,mode)
    if strategy=='recompute-balanced':
        return assign_recompute_balanced(checkpoints, survivors, mode, target_cached_blocks,
                                          source_submission_order)
    if strategy=='kv-aware-no-balanced':
        rows, assigned = _prepare(checkpoints, survivors, mode)
        groups = {}
        # 组在源队列第一次出现时轮询选卡，组员复用同一归属，最后保留源顺序。
        for row in rows:
            key = _prefix_key(row['_tokens'], row['_index'], min_shared_tokens)
            if key not in groups:
                number = len(groups)
                groups[key] = survivors[number % len(survivors)], f'G{number:04d}'
            worker, group = groups[key]
            assigned[worker].append(_place(row, worker, recovery_group=group))
        return assigned
    if strategy=='kv-aware':
        return assign_kv_aware(checkpoints,survivors,mode,min_shared_tokens,split_factor)
    raise ValueError(f'Unknown recovery scheduler: {strategy}')


def _order_prefix_bundles(rows, tokens, rank, shared_first, mode='restart'):
    """按组新增 Prefill/成员数选择下一组，估计平均首 token 收益。

    shared_first=True 强制共享组先于单请求；False 让短单请求也参与比较。
    整组仅表示队列相邻，所有请求直接入队，不等待组首完成才放行。
    """
    groups = defaultdict(list)
    for row in rows:
        groups[row.get('recovery_group') or row['recovery_id']].append(row)
    ordered = []
    # base 只由已确定的全局队列更新；组内试排使用副本，不污染其他候选组。
    cpu = {row['recovery_id']: _available_prefix_tokens(row, mode)[0] for row in rows}
    base = {row['recovery_id']:0 for row in rows}
    estimates = {}
    def estimate(items):
        pending,sequence,shared_values,total = list(items),[],[],0
        best = {row['recovery_id']:base[row['recovery_id']] for row in items}
        while pending:
            index = min(range(len(pending)),key=lambda i:(
                len(tokens[pending[i]['recovery_id']])-max(cpu[pending[i]['recovery_id']],
                                                         best[pending[i]['recovery_id']]),
                rank[pending[i]['recovery_id']]))
            row = pending.pop(index)
            rid = row['recovery_id']
            total += len(tokens[rid])-max(cpu[rid], best[rid])
            shared_values.append(best[rid])
            for other in pending:
                oid = other['recovery_id']
                best[oid] = max(best[oid],_shared_blocks(tokens[rid],tokens[oid]))
            sequence.append(row)
        return total,sequence,shared_values
    while groups:
        candidates = [key for key,items in groups.items() if len(items)>1] if shared_first else []
        candidates = candidates or list(groups)
        for key in candidates:
            if key not in estimates:
                estimates[key] = estimate(groups[key])
        # CPU 备份与前面请求可提供的前缀取最大值，重叠区不能重复扣除。
        key = min(candidates,key=lambda key:(estimates[key][0]/len(groups[key]),estimates[key][0],
                                           min(rank[r['recovery_id']] for r in groups[key])))
        sequence = estimates[key][1]
        # 候选试排已经算出了每个位置的共享量，选中后直接记录，避免再扫一次全部请求对。
        for row,shared in zip(sequence,estimates[key][2]):
            row.update(queue_rank=len(ordered),shared_prefix_tokens=shared,
                       estimated_prefill_tokens=len(tokens[row['recovery_id']])-max(cpu[row['recovery_id']],shared))
            ordered.append(row)
        del groups[key]
        del estimates[key]
        for other,items in groups.items():
            changed = False
            for row in items:
                rid = row['recovery_id']
                shared = max(base[rid],max(_shared_blocks(tokens[r['recovery_id']],tokens[rid])
                                           for r in sequence))
                if shared>base[rid]:
                    base[rid] = shared
                    changed = True
            # 没有新增可复用前缀时，该组的试排结果仍然完全相同。
            if changed:
                estimates.pop(other,None)
    return ordered


@cache_prefix_comparisons()
def order_recovery_requests(items, policy='source', mode='restart', local_group_min_tokens=None):
    """对一个目标的 items 排序并返回新列表，不改变目标分配或延迟入队。

    source 保持源顺序；prefix-shortest 逐次选择预计新增 Prefill 最小的请求；
    interleave 隔开同组成员；group-first/group-ratio 按组选择。
    best 增量保存已排输入可提供的最大共享量，代表潜在复用，不是实际 GPU 命中。
    """
    if policy not in ('source','interleave','prefix-shortest','group-first','group-ratio'):
        raise ValueError('Unknown recovery queue order')
    rows = [dict(row) for row in items]
    rank = {r['recovery_id']:i for i,r in enumerate(rows)}
    tokens = {r['recovery_id']:_input_tokens(r,mode) for r in rows}
    _index_prefixes(tokens.values())
    if policy == 'group-ratio' and local_group_min_tokens is not None:
        local_groups = target_prefix_groups(rows, mode, local_group_min_tokens)
        for row in rows:
            row['recovery_group'] = local_groups[row['request_id']]
    def group(row):
        return row.get('recovery_group') or row['recovery_id']
    if policy in ('group-first','group-ratio'):
        return _order_prefix_bundles(rows,tokens,rank,shared_first=policy=='group-first',mode=mode)
    if policy=='interleave':
        groups = defaultdict(deque)
        for row in rows:
            groups[group(row)].append(row)
        priority = {key:(-len(values),rank[values[0]['recovery_id']]) for key,values in groups.items()}
        rows,previous = [],None
        while groups:
            candidates = [key for key in groups if key!=previous] or list(groups)
            key = min(candidates,key=priority.get)
            rows.append(groups[key].popleft())
            if not groups[key]:
                del groups[key]
            previous = key
    ordered = []
    best = dict.fromkeys(tokens,0)
    while rows:
        index = min(range(len(rows)),key=lambda i:(len(tokens[rows[i]['recovery_id']])-best[rows[i]['recovery_id']],
                    rank[rows[i]['recovery_id']])) if policy=='prefix-shortest' else 0
        row = rows.pop(index)
        rid = row['recovery_id']
        shared = best[rid]
        row.update(queue_rank=len(ordered),shared_prefix_tokens=shared,
                   estimated_prefill_tokens=len(tokens[row['recovery_id']])-max(
                       shared, _available_prefix_tokens(row, mode)[0]))
        ordered.append(row)
        # 新确定一个队列位置，仅比较它与剩余请求；不再重扫整个已排前缀集合。
        for other in rows:
            oid = other['recovery_id']
            best[oid] = max(best[oid],_shared_blocks(tokens[rid],tokens[oid]))
    return ordered


def recovery_plan_config(survivors,strategy,mode,min_shared_tokens,split_factor,order,
                         source_submission_order=False):
    return dict(survivors=list(survivors),strategy=strategy,mode=mode,
                min_shared_tokens=min_shared_tokens,split_factor=split_factor,order=order,
                source_submission_order=bool(source_submission_order and order=='source'))


@cache_prefix_comparisons()
def assign_fixed_prefix_requests(checkpoints, survivors, mode, previous_targets):
    """固定旧请求的目标；新请求先找共享前缀最长的目标，再比较预计补算负载。

    这里只预测故障后的归属，不读取幸存 GPU 的实时 APC。负载扣除 READY CPU
    和本目标前序请求可提供的前缀，二者取最大值；相同长度按稳定顺序打破并列。
    """
    rows, assigned = _prepare(checkpoints, survivors, mode)
    _index_prefixes(row['_tokens'] for row in rows)
    local = {worker: [] for worker in survivors}
    loads = dict.fromkeys(survivors, 0)

    def shared_prefix(row, worker):
        return max((_shared_blocks(old['_tokens'], row['_tokens'])
                    for old in local[worker]), default=0)

    def place(row, worker, shared, fixed, candidates=None):
        cpu = _available_prefix_tokens(row, mode)[0]
        cost = row['prefill_tokens'] - max(cpu, shared)
        metadata = dict(placement_fixed=fixed, placement_prefix_tokens=shared,
                        placement_load_before=loads[worker])
        if candidates is not None:
            metadata['placement_candidates'] = candidates
        assigned[worker].append(_place(row, worker, cost, **metadata))
        loads[worker] += cost
        local[worker].append(row)

    # 先登记所有仍活跃的旧请求，再接纳新请求，避免输入顺序影响旧目标的可见性。
    for row in rows:
        worker = previous_targets.get(row['request_id'])
        if worker is not None:
            if worker not in assigned:
                raise ValueError('A fixed request targets an unavailable survivor')
            place(row, worker, shared_prefix(row, worker), True)
    for row in rows:
        if row['request_id'] in previous_targets:
            continue
        prefixes = {worker: shared_prefix(row, worker) for worker in survivors}
        candidates = [[worker, prefixes[worker], loads[worker]] for worker in survivors]
        worker = min(survivors, key=lambda w: (-prefixes[w], loads[w],
                     len(assigned[w]), survivors.index(w)))
        place(row, worker, prefixes[worker], False, candidates)
    # 分卡规则不改变 source 的定义；卡内排序仍交给原来的排队函数。
    rank = {row['request_id']: row['_index'] for row in rows}
    for items in assigned.values():
        items.sort(key=lambda row: rank[row['request_id']])
    return assigned


@cache_prefix_comparisons()
def build_recovery_queues(checkpoints, survivors, strategy, mode, min_shared_tokens,
                          split_factor, order, source_submission_order=False, target_cached_blocks=None,
                          fixed_targets=None):
    """在线预测和实际故障派发使用同一份分卡、排队实现。"""
    assigned = (assign_recovery_requests(checkpoints, survivors, strategy, mode,
                                         min_shared_tokens, split_factor,
                                         target_cached_blocks, source_submission_order)
                if fixed_targets is None else
                assign_fixed_prefix_requests(checkpoints, survivors, mode, fixed_targets))
    if order == 'source' and source_submission_order:
        for items in assigned.values():
            items.sort(key=lambda row: row['source_arrival_s'])
    queues = {worker: order_recovery_requests(rows, order, mode, min_shared_tokens)
              for worker, rows in assigned.items()}
    if strategy == 'recompute-balanced':
        # 排队策略可能改变顺序。保留分配时的负载，另外按最终队列记录预计实际 Prefill。
        for worker, rows in queues.items():
            for row in rows:
                cpu, gpu = _available_prefix_tokens(row, mode, (target_cached_blocks or {}).get(worker, ()))
                saved = max(cpu, gpu, row['shared_prefix_tokens'])
                row.update(shared_prefix_tokens=saved,
                           estimated_prefill_tokens=row['prefill_tokens'] - saved)
    return queues


def recovery_input_digest(checkpoints,mode,source_submission_order=False):
    """对有序恢复输入生成稳定摘要；不包含与调度无关的 CPU 槽位和计算进度。"""
    digest = hashlib.sha256(struct.pack('<Q',len(checkpoints)))
    for row in checkpoints:
        # 固定协议编码整数元组，避免逐 token 的 Python 哈希循环。
        values = pickle.dumps(_input_tokens(row,mode),protocol=4)
        digest.update(struct.pack('<Q',len(values)))
        digest.update(values)
        if source_submission_order:
            digest.update(struct.pack('<d',row['source_arrival_s']))
    return digest.hexdigest()


_PLAN_FIELDS = ('prefill_tokens','estimated_prefill_tokens','recovery_group',
                'group_position','shared_prefix_tokens','queue_rank', 'placement_fixed',
                'placement_prefix_tokens','placement_load_before','placement_candidates')


def make_recovery_plan(checkpoints,queues,**config):
    """只保存输入标识和队列元数据，不保存旧检查点、旧槽位或旧 recovery_id。"""
    indices = {row['request_id']:i for i,row in enumerate(checkpoints)}
    return dict(schema_version=1,config=config,
        request_ids=[row['request_id'] for row in checkpoints],
        input_digest=recovery_input_digest(checkpoints,config['mode'],config.get('source_submission_order',False)),
        queues={w:[dict(cohort_index=indices[row['request_id']],
                       **{k:row[k] for k in _PLAN_FIELDS if k in row}) for row in rows]
                for w,rows in queues.items()})


def reuse_recovery_plan(plan,checkpoints,**config):
    """配置和有序输入匹配才复用；始终绑定故障时的新检查点，否则返回 None 重算。"""
    # 此策略依赖故障时 READY 目录与目标 APC，不能复用较早输入相同但缓存不同的计划。
    if config['strategy'] == 'recompute-balanced':
        return None
    if not plan or plan.get('schema_version')!=1 or plan.get('config')!=config:
        return None
    if (plan.get('request_ids')!=[row['request_id'] for row in checkpoints]
            or plan.get('input_digest')!=recovery_input_digest(
                checkpoints,config['mode'],config.get('source_submission_order',False))):
        return None
    queues = plan.get('queues',{})
    if set(queues)!=set(config['survivors']):
        return None
    assigned = {w:[] for w in config['survivors']}
    seen = set()
    for worker,items in assigned.items():
        for rank,metadata in enumerate(queues[worker]):
            index = metadata.get('cohort_index')
            if type(index) is not int or not 0<=index<len(checkpoints) or index in seen:
                return None
            seen.add(index)
            checkpoint = checkpoints[index]
            length = len(checkpoint.get('prompt_token_ids',()))
            if config['mode']=='resume':
                length += len(checkpoint.get('generated_token_ids',()))
            length = length or checkpoint.get('input_length',0)
            shared = metadata.get('shared_prefix_tokens')
            if (metadata.get('queue_rank')!=rank or metadata.get('prefill_tokens')!=length
                    or type(shared) is not int or not 0<=shared<=length
                    or metadata.get('estimated_prefill_tokens')!=length-shared):
                return None
            items.append(dict(checkpoint,
                recovery_id=f"REC0_{checkpoint['request_id']}_{index:05d}",target_worker=worker,
                **{k:metadata[k] for k in _PLAN_FIELDS if k in metadata}))
    return assigned if len(seen)==len(checkpoints) else None


@cache_prefix_comparisons()
def restore_completed_recovery_plan(plan, checkpoints, *, placement_policy='replan', **config):
    """保留已完成备份计划的目标和相对顺序，绑定故障时进度；新请求按策略追加。

    已结束请求从旧计划移除。输入增长、备份区间变化都只更新成本，不重新排队。
    没有完成计划时，所有故障请求都作为新增请求处理，不运行原调度器重新规划。
    """
    survivors, mode = config['survivors'], config['mode']
    rows, assigned = _prepare(checkpoints, survivors, mode)
    _index_prefixes(row['_tokens'] for row in rows)
    current = {row['request_id']: row for row in rows}
    if len(current) != len(rows):
        raise ValueError('Duplicate request IDs at fault')
    retained = set()
    if plan is not None:
        if plan.get('schema_version') != 1 or plan.get('config') != config:
            raise ValueError('Completed backup plan has different recovery settings')
        if set(plan['queues']) != set(survivors):
            raise ValueError('Completed backup plan has different survivors')
        seen = set()
        for worker in survivors:
            for metadata in plan['queues'][worker]:
                index = metadata['cohort_index']
                if type(index) is not int or not 0 <= index < len(plan['request_ids']) or index in seen:
                    raise ValueError('Invalid request coverage in completed backup plan')
                seen.add(index)
                rid = plan['request_ids'][index]
                if rid not in current:
                    continue
                row = current[rid]
                fields = {key: metadata[key] for key in ('recovery_group', 'group_position') if key in metadata}
                assigned[worker].append(_place(row, worker, **fields))
                retained.add(rid)
        if len(seen) != len(plan['request_ids']):
            raise ValueError('Incomplete request coverage in completed backup plan')

    def account(items):
        load = 0
        previous = []
        for position, row in enumerate(items):
            shared = max((_shared_blocks(row['_tokens'], old) for old in previous), default=0)
            cpu = _available_prefix_tokens(row, mode)[0]
            cost = row['prefill_tokens'] - max(cpu, shared)
            row.update(queue_rank=position, shared_prefix_tokens=shared,
                       estimated_prefill_tokens=cost)
            if config['strategy']=='recompute-balanced':
                row.update(cpu_prefix_tokens=cpu,target_prefix_tokens=0,assigned_prefix_tokens=shared,
                           allocation_recompute_tokens=cost,allocation_load_tokens=load+cost)
            previous.append(row['_tokens'])
            load += cost
        return load

    # _place 不保留内部输入缓存；只在本次恢复校验中临时补上，返回前删除。
    for items in assigned.values():
        for row in items:
            row['_tokens'] = current[row['request_id']]['_tokens']
    loads = {worker: account(items) for worker, items in assigned.items()}
    missing = [row for row in rows if row['request_id'] not in retained]
    costs = {row['request_id']: row['prefill_tokens']-_available_prefix_tokens(row, mode)[0]
             for row in missing}
    added = {worker: [] for worker in survivors}
    if placement_policy=='fixed-prefix':
        targets = dict((plan or {}).get('fixed_targets', {}))
        targets.update({row['request_id']: worker for worker, items in assigned.items() for row in items})
        predicted = assign_fixed_prefix_requests(checkpoints, survivors, mode, targets)
        for worker, items in predicted.items():
            for item in items:
                if item['request_id'] not in retained:
                    added[worker].append(current[item['request_id']])
    elif config['strategy']=='equal':
        # DejaVu 延续旧计划的轮询位置；已结束请求不倒退游标，不比较重算量。
        pending=sorted(missing,key=lambda row: row['source_arrival_s']
                       if config.get('source_submission_order') else row['_index'])
        offset=len(plan['request_ids']) if plan is not None else 0
        for index,row in enumerate(pending):
            added[survivors[(offset+index)%len(survivors)]].append(row)
    else:
        for row in sorted(missing, key=lambda row: (-costs[row['request_id']], row['_index'])):
            worker = min(survivors, key=lambda w: (loads[w], len(assigned[w])+len(added[w]), survivors.index(w)))
            added[worker].append(row)
            loads[worker] += costs[row['request_id']]
    for worker, items in assigned.items():
        # 分卡只决定新请求去哪里；目标队尾中的新请求保持源顺序。
        for row in sorted(added[worker], key=lambda row: (
                row['source_arrival_s'] if config.get('source_submission_order') else row['_index'])):
            items.append(dict(_place(row, worker), _tokens=row['_tokens']))
        account(items)
        for row in items:
            del row['_tokens']
    return assigned


def forwarding_assignment(waiting, future, survivors):
    """按原到达时间转发源 waiting 和未来流量，返回 worker → 转发请求列表。

    它们不是故障 running，需独立编号并走普通提交路径，避免重复恢复和重复计数。
    """
    assignments = {worker: [] for worker in survivors}
    for index, (kind, row) in enumerate(
            [('waiting', r) for r in waiting]+[('future', r) for r in future]):
        target = survivors[index % len(survivors)]
        assignments[target].append(dict(
            row, request_id=f"FWD0_{row['request_id']}_{index:05d}",
            original_request_id=row['request_id'], is_forwarded=True,
            source_queue_at_failure=kind, target_worker=target))
    return assignments
