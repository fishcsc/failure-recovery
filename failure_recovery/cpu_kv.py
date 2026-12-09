"""在线 CPU KV 备份和故障导入；父进程持有 RAM，源退出后字节仍可访问。

engine 调用 BackgroundKVBackup 登记快照，后台复用 SourceKVBackup 选块和发布；
旧同步对照保留 SourceKVBackup，目标用 KVTransfer.restore_cohort 加载。
以不可变的完整 16-token 块为单位，经真实 D2H/H2D 与原生 APC 恢复，
不伪造计算进度；当前只支持 TP=1、一个完整注意力 KV 组。
"""
from collections import deque
from contextlib import contextmanager, nullcontext
from concurrent.futures import CancelledError
import ctypes
from functools import wraps
import hashlib
import json
import mmap
from multiprocessing.reduction import DupFd
import os
from queue import Empty, Queue
import threading
import time
from types import SimpleNamespace


GROUP_HEAD_BACKUP_POLICIES = frozenset(('group-prefix-queue', 'group-prefix-priority'))
QUEUE_BACKUP_POLICIES = GROUP_HEAD_BACKUP_POLICIES | {'recovery-queue-fifo'}
PREFIX_BACKUP_POLICIES = frozenset(('prefix-first', 'request-fifo')) | QUEUE_BACKUP_POLICIES
GROUP_PLAN_REFRESH_STEPS = 16  # 一个 Decode KV 块的生成周期。


class WallProfile:
    """分阶段累计 CPU 墙钟时间；嵌套阶段去重计时，CUDA Event 时间另计。"""
    def __init__(self, enabled=False, start=None):
        self.enabled=enabled
        self.start=time.perf_counter() if start is None else start
        self.end=None
        self.stack=[]
        self.exclusive={}
        self.inclusive={}
        self.calls={}
        self.counters={}

    @contextmanager
    def stage(self, name):
        if not self.enabled or self.end is not None:
            yield
            return
        frame=[name,time.perf_counter(),0.]
        self.stack.append(frame)
        try:
            yield
        finally:
            elapsed=time.perf_counter()-frame[1]
            self.stack.pop()
            self.inclusive[name]=self.inclusive.get(name,0.)+elapsed
            self.exclusive[name]=self.exclusive.get(name,0.)+elapsed-frame[2]
            self.calls[name]=self.calls.get(name,0)+1
            if self.stack:
                self.stack[-1][2]+=elapsed

    def add(self, name, value):
        if self.enabled and self.end is None:
            self.counters[name]=self.counters.get(name,0)+value

    def stop(self):
        if self.end is None:
            self.end=time.perf_counter()

    def snapshot(self):
        """返回毫秒计时快照，扣除子阶段避免把同一段耗时重复相加。"""
        now=time.perf_counter() if self.end is None else self.end
        exclusive=dict(self.exclusive)
        inclusive=dict(self.inclusive)
        for i,(name,start,children) in enumerate(self.stack):
            elapsed=now-start
            active_child=now-self.stack[i+1][1] if i+1<len(self.stack) else 0.
            exclusive[name]=exclusive.get(name,0.)+elapsed-children-active_child
            inclusive[name]=inclusive.get(name,0.)+elapsed
        wall=1000*(now-self.start)
        amounts={k:1000*v for k,v in exclusive.items()}
        return dict(wall_ms=wall,exclusive_ms=amounts,inclusive_ms={k:1000*v for k,v in inclusive.items()},
            unattributed_ms=wall-sum(amounts.values()),calls=dict(self.calls),counters=dict(self.counters))


def profile_phase(name):
    """给关键方法添加同名耗时阶段，不改变其输入、返回值或异常。"""
    def decorate(function):
        @wraps(function)
        def measured(self,*args,**kwargs):
            profiler=getattr(self,'profiler',None)
            if profiler is None:
                return function(self,*args,**kwargs)
            with profiler.stage(name):
                return function(self,*args,**kwargs)
        return measured
    return decorate


class SharedKVPool:
    """父进程持有的匿名 RAM 文件描述符，容量使用十进制 GB，不受 /dev/shm 配额限制。"""
    def __init__(self, gigabytes, size_bytes=None):
        self.size = int(gigabytes * 1_000_000_000) if size_bytes is None else int(size_bytes)
        with open('/proc/meminfo') as stream:
            available = next(int(line.split()[1])*1024 for line in stream if line.startswith('MemAvailable:'))
        if self.size <= 0 or self.size > available-8*1024**3:
            raise ValueError('CPU KV budget must be positive and leave 8 GiB host RAM available')
        self.fd = os.memfd_create('failure_cpu_kv', os.MFD_CLOEXEC)
        self.epoch = os.urandom(12).hex()
        self.metadata = {}  # 父进程同时持有请求元数据，源退出后仍可核对备份进度。
        try:
            os.ftruncate(self.fd, self.size)
        except BaseException:
            self.close()
            raise

    def share(self):
        """向子进程传可复制的 FD、容量和池标识；不复制整份备份数据。"""
        return dict(fd=DupFd(self.fd), size=self.size, epoch=self.epoch)

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        self.metadata.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class CheckpointIndex:
    """全局 Hash → CPU 槽位/READY 状态的索引，PENDING 也占容量。

    相同 Hash 只占一槽；槽位复用递增 generation，避免旧引用误指向新字节。
    """
    def __init__(self, capacity):
        self.capacity, self.entries, self.free = capacity, {}, []
        self.next_slot = self.peak = self.misses = self.ready_count = 0
        self.generations = {}
        self.evictions = 0

    def reserve(self, key):
        """为尚未备份的 Hash 预留 PENDING 槽位；重复 Hash 或容量不足返回 None。"""
        if key in self.entries:
            return None
        if self.free:
            slot = self.free.pop()
        elif self.next_slot < self.capacity:
            slot = self.next_slot
            self.next_slot += 1
        else:
            self.misses += 1
            return None
        self.entries[key] = [slot, False]
        # CPU 物理槽位会复用；代际变化让父进程能识别同槽位上的新内容。
        self.generations[slot] = self.generations.get(slot,0)+1
        self.peak = max(self.peak, len(self.entries))
        return slot

    def complete(self, keys):
        """仅在对应 D2H Event 已完成后，把这些 Hash 标为 READY。"""
        for key in keys:
            entry = self.entries[key]
            if not entry[1]:
                entry[1] = True
                self.ready_count += 1

    def retain(self, active_keys):
        """回收已 READY 且不再需要的槽位，返回被移除的 Hash。

        PENDING 仍有 DMA 写入，不能提前回收供下一次复制使用。
        """
        if isinstance(active_keys, dict) and self.entries.keys() <= active_keys.keys():
            return []
        evicted=[]
        for key, (slot, ready) in list(self.entries.items()):
            if ready and key not in active_keys:
                evicted.append(key)
                del self.entries[key]
                self.free.append(slot)
                self.evictions+=1
                self.ready_count-=1
        return evicted

    def ref(self, key):
        """只返回 READY 槽位的代际引用；PENDING 不对恢复方可见。"""
        entry=self.entries.get(key)
        if entry is None or not entry[1]:
            return None
        return dict(cpu_slot=entry[0],generation=self.generations[entry[0]],block_key=key)

    def directory(self):
        return {str(ref['cpu_slot']):ref for key in self.entries if (ref:=self.ref(key)) is not None}

    def prefix(self, keys):
        slots = []
        for key in keys:
            entry = self.entries.get(key)
            if entry is None or not entry[1]:
                break
            slots.append(entry[0])
        return slots


def _key(value):
    return value.hex() if isinstance(value, bytes) else repr(value)


def apply_manifest_delta(entry, delta):
    """父进程按版本应用目录增量，原地更新 entry，不重建整份列表。

    先检查池/布局、版本连续和区间完整，再修改位置映射，防止部分应用或旧引用混入。
    """
    version=entry.get('version',0)
    initial=delta.get('initial',False)
    if (delta['base_version']!=version or (initial and version)
            or delta['version']<1 or (not initial and delta['version']!=version+1)):
        raise RuntimeError('Non-contiguous CPU manifest version')
    if version and (entry.get('epoch')!=delta['epoch'] or entry.get('signature')!=delta['signature']):
        raise RuntimeError('CPU manifest epoch/layout changed')
    current=entry.get('blocks_by_position',{})
    removed=set(delta['remove'])
    added={ref['logical_block']:ref for ref in delta['add']}
    start,end=delta['start_block'],delta['end_block']
    old_start,old_end=entry.get('start_block',0),entry.get('end_block',0)
    if (len(removed)!=len(delta['remove']) or len(added)!=len(delta['add']) or start<0 or end<start
            or not removed<=current.keys()):
        raise RuntimeError('Invalid CPU manifest removals/range')
    outside=old_end-old_start-max(0,min(old_end,end)-max(old_start,start))
    if sum(not start<=p<end for p in removed)!=outside:
        raise RuntimeError('CPU manifest did not revoke the old interval')
    if any(start<=p<end and p not in added for p in removed):
        raise RuntimeError('CPU manifest has an interior hole')
    for position,ref in added.items():
        if (not start<=position<end or (position in current and position not in removed)
                or ref['generation']<1 or ref['cpu_slot']<0 or not ref['block_key']):
            raise RuntimeError('Invalid CPU manifest addition')
    if len(current)-len(removed)+len(added)!=end-start:
        raise RuntimeError('CPU manifest interval is not contiguous')
    for position in removed:
        del current[position]
    current.update(added)
    entry.update(blocks_by_position=current,version=delta['version'],epoch=delta['epoch'],
        signature=delta['signature'],start_block=start,end_block=end,
        unpublished_ready_blocks=delta['unpublished_ready_blocks'])


def materialize_manifest(entry):
    """故障校验/恢复时才把位置字典转为有序 blocks；slots 仅表示从零开始的前缀。"""
    blocks=sorted(entry['blocks_by_position'].values(),key=lambda ref:ref['logical_block'])
    return dict(blocks=blocks,slots=[r['cpu_slot'] for r in blocks] if blocks and blocks[0]['logical_block']==0 else [],
        **{k:entry[k] for k in ('version','epoch','signature','unpublished_ready_blocks')})


def select_request_fifo(candidates, capacity, request_order, selected=None, owners=None):
    """按 request_order 逐请求补齐完整前缀，返回 selected 和 owners。

    selected 按 Hash 去重计容量，owners 记录各请求覆盖位置；容量满后仍可引用已选共享块。
    遇到缺口即停止该请求，不能跨过缺块拼出不可用的前缀。
    """
    ranks={rid:index for index,rid in enumerate(request_order)}
    by_request={}
    ordered=True
    for row in candidates:
        if row[0] not in ranks:
            raise ValueError('FIFO backup order must include every candidate request')
        rows=by_request.setdefault(row[0],[])
        ordered &= not rows or rows[-1][1]<=row[1]
        rows.append(row)
    selected={} if selected is None else selected
    owners={} if owners is None else owners
    # 原生候选在请求内已按位置有序，只排请求，避免对全部历史块做全量排序。
    for rid in sorted(by_request,key=ranks.__getitem__):
        rows=by_request[rid] if ordered else sorted(by_request[rid],key=lambda row:row[1])
        positions=owners.setdefault(rid,set())
        for _,position,_,key,block in rows:
            if position in positions:
                continue
            if position!=len(positions) or (key not in selected and len(selected)>=capacity):
                break
            selected.setdefault(key,block)
            positions.add(position)
    return selected,owners


def select_group_prefix_queue(candidates, capacity, request_order, groups, selected=None, owners=None,
                              *, sequential=False):
    """先覆盖各共享组的公共前缀，再按预测目标队列补齐请求，返回选块和位置表。

    默认按前缀深度轮转各组；sequential 按队列中首次出现的组逐组补齐公共前缀。
    全部公共前缀处理后才补请求私有部分，单成员组在第二阶段竞争。
    只用当前 running 的已计算块，不预知未来故障现场，Hash 全局去重。
    """
    by_request={}
    for row in candidates:
        by_request.setdefault(row[0],{})[row[1]]=row
    heads=[]
    for members in groups.values():
        if len(members)<2:
            continue
        available=[by_request.get(rid,{}) for rid in members]
        length=0
        for position in range(min(map(len,available))):
            rows=[blocks.get(position) for blocks in available]
            if any(row is None for row in rows) or len({row[3] for row in rows})!=1:
                break
            length+=1
        if length:
            heads.append((available,length))
    selected={} if selected is None else selected
    owners={} if owners is None else owners
    if sequential:
        ranks = {rid: index for index, rid in enumerate(request_order)}
        heads.sort(key=lambda head: min(ranks.get(rows[0][0], len(ranks)) for rows in head[0]))
        for available, length in heads:
            for position in range(length):
                rows = [blocks[position] for blocks in available]
                key = rows[0][3]
                if ((key not in selected and len(selected) >= capacity)
                        or any(len(owners.get(row[0], ())) < position for row in rows)):
                    break
                selected.setdefault(key, rows[0][4])
                for rid, _, _, _, _ in rows:
                    owners.setdefault(rid, set()).add(position)
        return select_request_fifo(candidates, capacity, request_order, selected, owners)
    # 各组按深度轮转，顺序与旧的 heads 全量排序相同，不构造所有层的中间行。
    position=0
    while heads:
        remaining=[]
        for available,length in heads:
            rows=[blocks[position] for blocks in available]
            key=rows[0][3]
            if ((key in selected or len(selected)<capacity)
                    and all(len(owners.get(row[0],()))>=position for row in rows)):
                selected.setdefault(key,rows[0][4])
                for rid,_,_,_,_ in rows:
                    owners.setdefault(rid,set()).add(position)
            if position+1<length:
                remaining.append((available,length))
        heads=remaining
        position+=1
    return select_request_fifo(candidates,capacity,request_order,selected,owners)


def select_group_candidate_rows(candidate_rows, capacity, request_order, groups, selected=None, owners=None,
                                *, sequential=False):
    """在后台的有序页表上执行同一套两阶段选块，复用原生链式 Hash。"""
    by_request = {rows[0][0]: rows for rows in candidate_rows if rows}
    heads = []
    for members in groups.values():
        if len(members) < 2:
            continue
        available = [by_request.get(rid, ()) for rid in members]
        low, high = 0, min(map(len, available))
        first = available[0]
        # 原生块 Hash 包含前一块 Hash。有序页表的逻辑块号等于下标时，前面也没有缺页。
        # 因此只看边界处一块，就能判断此前整段是否连续共享。
        while low < high:
            pos = (low + high) // 2
            key = first[pos][3]
            if all(rows[pos][1] == pos and rows[pos][3] == key for rows in available):
                low = pos + 1
            else:
                high = pos
        if low:
            heads.append((members, first, low))

    selected = {} if selected is None else selected
    owners = {} if owners is None else owners
    lengths = {rid: len(positions) for rid, positions in owners.items()}
    if sequential:
        ranks = {rid: index for index, rid in enumerate(request_order)}
        heads.sort(key=lambda head: min(ranks.get(rid, len(ranks)) for rid in head[0]))
        for members, rows, length in heads:
            end = 0
            for position in range(length):
                key, block = rows[position][3:]
                if key not in selected and len(selected) >= capacity:
                    break
                selected.setdefault(key, block)
                end = position + 1
            for rid in members:
                lengths[rid] = max(lengths.get(rid, 0), end)
        heads = []
    position = 0
    while heads:
        remaining = []
        for members, rows, length in heads:
            key, block = rows[position][3:]
            if key in selected or len(selected) < capacity:
                selected.setdefault(key, block)
                if position + 1 < length:
                    remaining.append((members, rows, length))
                    continue
                end = position + 1
            else:
                end = position
            # 每个请求只属于一个组。整段结束后一次登记覆盖长度。
            for rid in members:
                lengths[rid] = max(lengths.get(rid, 0), end)
        heads = remaining
        position += 1

    for rid in request_order:
        rows = by_request.get(rid)
        if not rows:
            continue
        end = lengths.get(rid, 0)
        for _, pos, _, key, block in rows[end:]:
            if pos != end or (key not in selected and len(selected) >= capacity):
                break
            selected.setdefault(key, block)
            end += 1
        owners[rid] = set(range(end))
    return selected, owners


def predict_backup_queues(requests, survivors, min_shared_tokens=16, split_factor=1.2,
                          mode='resume', return_plan=False, strategy='kv-aware',
                          order='group-ratio', source_arrival_times=None, ready_prefix_tokens=None,
                          fixed_targets=None):
    """用当前 running 的输入和已输出 token 模拟配置中的恢复调度。

    返回跨目标按队列位置轮转的请求顺序和前缀组；return_plan 额外返回可复用计划。
    不真的迁移请求，也不查看未来流量；恢复输入模式与故障后配置一致。
    """
    from .scheduling import (build_recovery_queues, cache_prefix_comparisons, make_recovery_plan,
                             recovery_plan_config, target_prefix_groups)
    checkpoints=[dict(request_id=r.request_id,prompt_token_ids=list(r.prompt_token_ids),
                      generated_token_ids=list(r.output_token_ids)) for r in requests]
    if ready_prefix_tokens is not None:
        for checkpoint in checkpoints:
            checkpoint['cpu_ready_prefix_tokens'] = ready_prefix_tokens.get(checkpoint['request_id'], 0)
    if order == 'source' and source_arrival_times is not None:
        for checkpoint in checkpoints:
            checkpoint['source_arrival_s'] = source_arrival_times[checkpoint['request_id']]
    config = recovery_plan_config(survivors, strategy, mode, min_shared_tokens, split_factor,
                                  order, source_arrival_times is not None)
    with cache_prefix_comparisons():
        queues = build_recovery_queues(checkpoints, **config, fixed_targets=fixed_targets)
        groups = {}
        for rows in queues.values():
            # 分组只供选块。Equal/源顺序的恢复队列保持原有入队和加载方式。
            for rid, group in target_prefix_groups(rows, mode, min_shared_tokens).items():
                groups.setdefault(group, []).append(rid)
        plan = make_recovery_plan(checkpoints, queues, **config) if return_plan else None
        if plan is not None and fixed_targets is not None:
            plan['placement_policy'] = 'fixed-prefix'
            plan['fixed_targets'] = dict(fixed_targets)
            plan['fixed_targets'].update({row['request_id']: worker
                for worker, rows in queues.items() for row in rows})
    order=[queues[w][position]['request_id']
           for position in range(max(map(len,queues.values()),default=0))
           for w in survivors if position<len(queues[w])]
    if return_plan:
        return order,groups,plan
    return order,groups


def select_blocks(candidates, capacity, policy, request_order=None, groups=None, selected=None, owners=None):
    """按 policy 和物理槽位预算选择块，返回 Hash → GPU 块及请求 → 位置集合。

    candidates 每项为（请求、逻辑块号、可用块数、Hash、GPU 块）；
    前缀/后缀从相应一端扩展，遇到预算缺口停止该请求，始终只发布连续区间。
    """
    if policy == 'request-fifo' or policy in QUEUE_BACKUP_POLICIES:
        order=request_order if request_order is not None else list(dict.fromkeys(c[0] for c in candidates))
        if policy in GROUP_HEAD_BACKUP_POLICIES:
            if groups is None:
                raise ValueError('Group-prefix backup needs predicted live groups')
            return select_group_prefix_queue(candidates,capacity,order,groups,selected,owners,
                                             sequential=policy=='group-prefix-priority')
        return select_request_fifo(candidates,capacity,order,selected,owners)
    if policy not in ('prefix-first','suffix-first'):
        raise ValueError('Unknown selective backup policy')
    ranked=sorted(candidates,key=lambda c:((c[1] if policy=='prefix-first' else c[2]-1-c[1]),c[0],c[3]))
    selected={} if selected is None else selected
    owners={} if owners is None else owners
    blocked=set()
    for rid,position,end,key,block in ranked:
        if position in owners.get(rid, ()):
            continue
        if rid in blocked:
            continue
        positions=owners.setdefault(rid,set())
        expected=len(positions) if policy=='prefix-first' else end-1-len(positions)
        if position!=expected:
            blocked.add(rid)
            continue
        if key not in selected and len(selected)>=capacity:
            blocked.add(rid)
            continue
        selected.setdefault(key,block)
        positions.add(position)
    return selected,owners


def select_prefix_rows(rows_by_request, capacity, *, record_frontier=False):
    """按（块深度，请求 ID）选择连续前缀，与全量排序的优先级一致。

    每行已按请求内的逻辑位置排列。某个请求遇到缺口或预算无法容纳下一块，
    其后续块无法构成连续前缀，可停止检查这个请求。共享 Hash 只占一份容量。
    """
    rows = sorted((row for row in rows_by_request if row), key=lambda row: row[0][0])
    selected = {}
    owners = {row[0][0]: set() for row in rows}
    depth = 0
    frontier = None
    while rows:
        remaining = []
        for row in rows:
            if depth == len(row):
                continue
            rid, position, _, key, block = row[depth]
            if position != depth:
                continue
            if key not in selected:
                if len(selected) == capacity:
                    continue
                selected[key] = block
                frontier = (depth, rid)
            owners[rid].add(depth)
            remaining.append(row)
        rows = remaining
        depth += 1
    return (selected, owners, frontier) if record_frontier else (selected, owners)


def reuse_full_prefix_selection(rows_by_request, previous_rows, selected, owners, frontier):
    """预算已满时，若已选前缀仍相同，仅读取分配边界之后新出现的共享页。"""
    old = {row[0][0]: row for row in previous_rows if row}
    rows = {row[0][0]: row for row in rows_by_request if row}
    # 被选中的旧行消失，可能改变全局的第一次出现位置。
    if any(owners[rid] for rid in old.keys()-rows.keys()):
        return None
    current = {}
    for rid, row in rows.items():
        previous = old.get(rid)
        positions = owners.get(rid, ())
        depth = len(positions)
        if depth and row is not previous and row[:depth] != previous[:depth]:
            return None
        if depth < len(row) and row[depth][1] == depth:
            # 如果新增候选排在最后一个已选唯一块之前，就可能改变选块顺序。
            if (depth, rid) <= frontier:
                return None
            start = depth
            while depth < len(row) and row[depth][1] == depth and row[depth][3] in selected:
                depth += 1
            if depth != start:
                positions = set(range(depth))
        current[rid] = positions if isinstance(positions, set) else set()
    return current


def extend_prefix_selection(rows_by_request, previous_rows, selected, owners, capacity):
    """池仍有余量且旧前缀不变时，只处理各请求新增的连续候选。"""
    previous = {row[0][0]: row for row in previous_rows if row}
    rows = {row[0][0]: row for row in rows_by_request if row}
    if any(owners[rid] for rid in previous.keys() - rows.keys()):
        return None

    current, additions = {}, []
    room = capacity - len(selected)
    for rid, row in rows.items():
        old_row = previous.get(rid)
        positions = owners.get(rid, set())
        start = depth = len(positions)
        if depth and row is not old_row and row[:depth] != old_row[:depth]:
            return None
        if row is not old_row:
            while depth < len(row) and row[depth][1] == depth:
                _, _, _, key, block = row[depth]
                if key not in selected:
                    additions.append((depth, rid, key, block))
                    # 接近容量边界时退回完整排序，处理跨请求去重和竞争。
                    if len(additions) >= room:
                        return None
                depth += 1
        current[rid] = set(range(depth)) if depth != start else positions

    new_blocks = {}
    for _, _, key, block in sorted(additions, key=lambda item: item[:2]):
        new_blocks.setdefault(key, block)
    return new_blocks, current


def choose_backup_blocks(candidates, capacity, policy, requests, running, queue_config=None,
                         prediction_cache=None, profiler=None, *, plan_requests=None, candidate_rows=None,
                         selected=None, owners=None):
    """纯 CPU 决策：同一实现供串行控制和独立规划进程使用，不读 GPU/槽位状态。"""
    profiler=profiler or WallProfile()
    order=groups=plan=None
    prediction_ms=0.
    if policy=='request-fifo':
        ordered=sorted(enumerate(requests),key=lambda item:(getattr(item[1],'arrival_time',0),item[0]))
        order=[r.request_id for _,r in ordered]
    if policy in QUEUE_BACKUP_POLICIES:
        signature = None
        if plan_requests is not None and all(hasattr(r, 'backup_identity') for r in plan_requests):
            resume = queue_config.get('mode', 'resume') == 'resume'
            signature = tuple((r.request_id, r.backup_identity,
                               tuple(r.output_token_ids) if resume else ()) for r in plan_requests)
        if plan_requests is None or (signature is not None and prediction_cache is not None
                                     and prediction_cache[0] == signature):
            _,order,groups=prediction_cache or (None, (), {})
            profiler.add('backup_prediction_cache_hits',1)
        else:
            begin=time.perf_counter()
            with profiler.stage('backup_queue_prediction'):
                order,groups,plan=predict_backup_queues(plan_requests,**queue_config,return_plan=True)
            prediction_ms=1000*(time.perf_counter()-begin)
            prediction_cache=(signature,order,groups)
        if plan_requests is None:
            # 在线计划用于选块。已退出请求不再占组位，新请求可先用剩余预算。
            live = {r.request_id for r in running}
            planned = set(order)
            order = [rid for rid in order if rid in live]
            order.extend(r.request_id for r in running if r.request_id not in planned)
            groups = {group: [rid for rid in members if rid in live]
                      for group, members in groups.items()}
    with profiler.stage('block_selection'):
        if candidate_rows is None or policy not in QUEUE_BACKUP_POLICIES | {'request-fifo'}:
            selected,owners=select_blocks(candidates,capacity,policy,order,groups,selected,owners)
        else:
            # 恢复队列 FIFO 直接走第二阶段。两种策略共用预测队列和物理块去重。
            selected,owners=select_group_candidate_rows(candidate_rows,capacity,order,
                groups if policy in GROUP_HEAD_BACKUP_POLICIES else {},selected,owners,
                sequential=policy=='group-prefix-priority')
    return dict(selected=selected,owners=owners,plan=plan,prediction_ms=prediction_ms,
                prediction_cache=prediction_cache)



class KVTransfer:
    """管理真实 GPU KV 视图、共享 CPU 映射和复制流，供源备份和目标导入使用。"""
    REGISTER_CHUNK = 64 * 1024**2

    def __init__(self, engine, scheduler, handle, profiler=None):
        """从引擎取得各层真实 KV 物理页，建立 CPU 槽位布局和复制流。

        handle 来自父进程共享池；signature 绑定模型、精度和张量布局，避免跨布局误加载。
        """
        import torch
        from vllm.v1.kv_cache_interface import FullAttentionSpec, group_kernel_blocks
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
        from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

        self.torch, self.scheduler = torch, scheduler
        self.profiler=profiler or WallProfile()
        config = scheduler.kv_cache_config
        if len(config.kv_cache_groups) != 1:
            raise ValueError('CPU KV recovery currently requires a single full-attention KV group')
        group = config.kv_cache_groups[0]
        spec = group.kv_cache_spec
        if not isinstance(spec, FullAttentionSpec) or spec.block_size != 16:
            raise ValueError('CPU KV recovery requires full attention and 16-token blocks')
        manager = scheduler.kv_cache_manager.coordinator.single_type_managers[0]
        # 逐完整块命中的 FullAttention 表在分配时只追加，抢占时换一张表。
        # 支持部分块命中的路径可能原地 CoW，仍逐次比较完整页表。
        self.append_only_tables = (manager.req_to_blocks
            if type(manager) is FullAttentionManager
            and manager.block_pool.hash_block_size == spec.block_size else None)
        runner = engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
        context = runner.compilation_config.static_forward_context
        self.views, self.layout, self.offsets = [], [], []
        # 一槽存同一逻辑块在所有层的 KV；offsets 是各层在该 CPU 槽内的字节偏移。
        self.block_bytes = 0
        for name in sorted(group.layer_names):
            tensor = group_kernel_blocks(context[name].kv_cache, config.num_blocks)
            stride = tensor.stride(0)*tensor.element_size()
            page = spec.page_size_bytes
            if stride != page:
                raise ValueError('Packed/aliased KV layouts are not supported by CPU KV recovery')
            self.views.append(tensor)
            self.offsets.append(self.block_bytes)
            self.block_bytes += page
            self.layout.append([name, page, str(tensor.dtype), list(tensor.shape[1:]), list(tensor.stride()[1:])])
        self.signature = hashlib.sha256(json.dumps([
            engine.model_config.model, str(engine.model_config.dtype), self.layout]).encode()).hexdigest()
        self.fd = handle['fd'].detach()
        self.epoch = handle.get('epoch')
        self.size = handle['size']
        if self.size < self.block_bytes:
            os.close(self.fd)
            raise ValueError('CPU KV budget cannot hold one full KV block')
        self.memory = mmap.mmap(self.fd, self.size)
        self.base = ctypes.addressof(ctypes.c_char.from_buffer(self.memory))
        self.registered = set()
        self.pool_registered = False
        self.imports = {}  # 临时持有每个请求的导入块，直到原生块表正式接管。
        self.replay_refs = {}
        # pending 只表示尚未完成拼接的计划，不等于源端 D2H 的 PENDING 槽位。
        self.pending = {}
        self.cudart = CudaRTLibrary()
        self.stream = torch.cuda.Stream()

    @profile_phase('host_registration')
    def pin_slots(self, slots):
        """按较大内存片注册 CPU 页，避免每个小 KV 块单独做锁页注册。"""
        if self.pool_registered:
            return
        for slot in slots:
            begin, end = slot*self.block_bytes, (slot+1)*self.block_bytes
            for chunk in range(begin//self.REGISTER_CHUNK, (end-1)//self.REGISTER_CHUNK+1):
                if chunk in self.registered:
                    continue
                offset = chunk*self.REGISTER_CHUNK
                with self.profiler.stage('cuda_host_register'):
                    result = self.cudart.cudaHostRegister(self.base+offset, min(self.REGISTER_CHUNK,self.size-offset))
                if result:
                    raise RuntimeError(f'CPU KV cudaHostRegister failed: {result}')
                self.registered.add(chunk)
                self.profiler.add('host_registered_bytes',min(self.REGISTER_CHUNK,self.size-offset))

    def register_pool(self):
        """服务就绪前锁定整个备份池，避免运行中注册 CPU 页拖慢前向提交。"""
        self.pin_slots(range(self.size//self.block_bytes))
        self.pool_registered = True

    @profile_phase('dma_enqueue')
    def copy(self, block_ids, slots, to_cpu, producer_event=None, commit_lock=None, cancelled=None):
        """按配对的 GPU 块号和 CPU 槽位异步复制所有层，返回 Event 和描述符。

        to_cpu=True 为 D2H，否则 H2D；复制流先等待当前计算流，调用本身不等待完成。
        调用方必须保留描述符及相关页引用，直到 end Event 完成。
        """
        from vllm import _custom_ops
        torch = self.torch
        self.pin_slots(slots)
        with self.profiler.stage('dma_descriptors'):
            src, dst, sizes = [], [], []
            cpu_slots = [self.base+slot*self.block_bytes for slot in slots]
            for tensor, offset, layout in zip(self.views, self.offsets, self.layout):
                page = layout[1]
                gpu_base = tensor.data_ptr()
                # 初始化时已验证物理块步长等于页大小。每层只取一次基址。
                gpu = [gpu_base+bid*page for bid in block_ids]
                cpu = [base+offset for base in cpu_slots]
                src.extend(gpu if to_cpu else cpu)
                dst.extend(cpu if to_cpu else gpu)
                sizes.extend([page]*len(cpu_slots))
            descriptors = [torch.tensor(values,dtype=torch.int64,pin_memory=True) for values in (src,dst,sizes)]
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        # 后台复制只依赖快照对应的前向，不等待前台随后提交的 Step。
        # 冻结与真正的 DMA 提交互斥；故障后准备好的描述符也不能再发起写入。
        with commit_lock if commit_lock is not None else nullcontext():
            if cancelled is not None and cancelled.is_set():
                raise CancelledError('Backup frozen before DMA submission')
            if producer_event is None:
                self.stream.wait_stream(torch.cuda.current_stream())
            else:
                self.stream.wait_event(producer_event)
            with torch.cuda.stream(self.stream):
                begin.record()
                _custom_ops.swap_blocks_batch(*descriptors,is_src_access_order_any=not to_cpu)
                end.record()
        return dict(begin=begin,end=end,descriptors=descriptors,producer_event=producer_event,
                    bytes=len(slots)*self.block_bytes)

    def restore(self, request, checkpoint, record=None):
        """单请求兼容入口，返回该请求的导入统计；正式恢复使用 restore_cohort。"""
        record=record if record is not None else {}
        self.restore_cohort([(request,checkpoint,record)])
        return record

    @profile_phase('restore_prepare')
    def _prepare_restore(self, request, checkpoint, record, reserved):
        """为一个请求校验范围、复用已有块并预留缺失页，返回计划/新块/CPU 槽位。

        reserved 让同批尚未发布到 APC 的共享块也只分配一次；此阶段不启动 H2D。
        """
        if checkpoint['signature']!=self.signature:
            raise RuntimeError('Source/target KV tensor layouts differ')
        self.validate_manifest(request,checkpoint)
        # 至少留最后一个输入位置供真实前向产生 logits；完整上下文命中也不能省掉这一步。
        refs=checkpoint.get('blocks',[
            dict(logical_block=i,cpu_slot=slot) for i,slot in enumerate(checkpoint['slots'])])
        refs=[ref for ref in refs if ref['logical_block']<(request.num_tokens-1)//16]
        start=refs[0]['logical_block'] if refs else 0
        end=refs[-1]['logical_block']+1 if refs else 0
        manager=self.scheduler.kv_cache_manager
        pool=manager.block_pool
        blocks={}
        for ref in refs:
            i=ref['logical_block']
            key=request.block_hashes[i]
            hit=pool.get_cached_block(key,[0])
            block=hit[0] if hit else reserved.get(key)
            if block is not None:
                blocks[i]=block
        pinned=list(blocks.values())
        pool.touch(pinned)
        self.imports[request.request_id]=list(pinned)
        missing=[ref for ref in refs if ref['logical_block'] not in blocks]
        # 导入占页之外还要留重算空间，否则 KV 全加载完也可能无法安排下一轮计算。
        reserve=max(16,min(pool.num_gpu_blocks//8,self.scheduler.max_num_running_reqs+512),
                    (request.num_tokens+15)//16+manager.watermark_blocks)
        evicted=self.make_import_room(len(missing),reserve)
        new=pool.get_new_blocks(len(missing)) if missing else []
        self.imports[request.request_id].extend(new)
        for ref,block in zip(missing,new):
            i=ref['logical_block']
            blocks[i]=block
            reserved[request.block_hashes[i]]=block
        logical=[pool.null_block]*start+[blocks[i] for i in range(start,end)]
        # 后缀前的 null 只保持逻辑块号，不代表已经拥有前段 KV；此时不能作为完整块表推理。
        ranges=[]
        for ref in missing:
            i=ref['logical_block']
            if ranges and ranges[-1][1]==i:
                ranges[-1][1]=i+1
            else:
                ranges.append([i,i+1])
        record.update(cpu_loaded_tokens=len(new)*16,cpu_load_bytes=len(new)*self.block_bytes,
            cpu_load_ms=None,cpu_available_tokens=len(refs)*16,
            gpu_reused_selected_tokens=len(pinned)*16,gpu_evicted_running_requests=evicted,
            load_begin_token=start*16,load_end_token=end*16,preload_complete=False,
            native_apc_tokens_after_import=None,native_apc_tokens_after_join=None,
            recovery_requeues=0,gpu_space_waits=0,join_wait_deferrals=0,join_ms=0.,preload_wall_ms=None)
        if record['cpu_loaded_tokens']+record['gpu_reused_selected_tokens']!=record['cpu_available_tokens']:
            raise RuntimeError('Imported KV accounting does not cover the selected CPU interval')
        plan=dict(request=request,start=start*16,end=end*16,blocks=logical[start:],
                  logical=logical,ranges=ranges,metrics=record)
        # 即使区间从 0 开始，也先阻止整批加载完成前提前输出；
        # 单独的后缀不能充当完整注意力需要的连续上下文。
        self.pending[request.request_id]=plan
        return plan,new,[ref['cpu_slot'] for ref in missing]

    def restore_cohort(self, items, mode='serial', step=None):
        """将 items 中整批所选 KV 去重分配、批量 H2D 并发布，返回分阶段耗时。

        每项为（原生请求、CPU 检查点、结果记录）；serial 等加载完成，
        suffix-overlap 在复制期间通过 step 执行真实前段重算。
        两者都要先完成全部导入才 ACK，此阶段不允许拼接后提前输出新 token。
        """
        if mode not in ('serial','suffix-overlap') or (mode=='suffix-overlap' and step is None):
            raise ValueError('suffix-overlap requires a native inference step callback')
        started=time.perf_counter()
        plans=[]
        ids=[]
        slots=[]
        reserved={}
        self.hold_joins=True
        self.restore_job=None
        try:
            for request,checkpoint,record in items:
                plan,new,positions=self._prepare_restore(request,checkpoint,record,reserved)
                plans.append(plan)
                ids.extend(block.block_id for block in new)
                slots.extend(positions)
            prepared=time.perf_counter()
            origin=self.torch.cuda.Event(enable_timing=True) if mode=='suffix-overlap' else None
            if origin:
                origin.record()
            job=self.copy(ids,slots,False) if ids else None
            self.restore_job=job  # 异常时也保留锁页描述符，直到复制流安全结束。
            head_events=[]
            head_wall=0.
            head_tokens=0
            head_steps=0
            if job and mode=='serial':
                job['end'].synchronize()
            elif job:
                while not job['end'].query():
                    begin=self.torch.cuda.Event(enable_timing=True)
                    end=self.torch.cuda.Event(enable_timing=True)
                    begin.record()
                    before=time.perf_counter()
                    observed=step()
                    end.record()
                    if observed.get('head_tokens',0):
                        head_events.append((begin,end))
                        head_wall+=1000*(time.perf_counter()-before)
                        head_tokens+=observed['head_tokens']
                        head_steps+=1
                    if not observed.get('scheduled_tokens',0):
                        time.sleep(.001)
                # 前段前向也必须真的执行完成，不能仅根据调度器
                # 提前推进的计数就拼接仍在计算中的 KV。
                if head_events:
                    head_events[-1][1].synchronize()
            copied=time.perf_counter()
            pool=self.scheduler.kv_cache_manager.block_pool
            # 字节确实到达后才登记 Hash；后缀仍需补齐前段，APC 才能识别为连续前缀。
            for plan in plans:
                request=plan['request']
                record=plan['metrics']
                for begin,end in plan['ranges']:
                    pool.cache_full_blocks(request,plan['logical'],begin,end,16,0)
                cached=self.scheduler.kv_cache_manager.get_computed_blocks(request)[1]
                record.update(native_apc_tokens_after_import=cached,preload_complete=True,
                    restore_protocol='eager-preload',kv_restore_mode=mode)
                if not (plan['start'] and (cached<plan['end'] or request in self.scheduler.running)):
                    del self.pending[request.request_id]
            copy_ms=job['begin'].elapsed_time(job['end']) if job else 0.
            overlap=forward=0.
            if job and head_events:
                copy_begin=origin.elapsed_time(job['begin'])
                copy_end=origin.elapsed_time(job['end'])
                for begin,end in head_events:
                    a=origin.elapsed_time(begin)
                    b=origin.elapsed_time(end)
                    forward+=b-a
                    overlap+=max(0.,min(b,copy_end)-max(a,copy_begin))
            elapsed=1000*(time.perf_counter()-started)
            # 整批只测得一个 GPU 复制时长，不能人为拆成每请求 DMA 时间；
            # 只有单请求兼容路径才填写该请求的独立复制耗时。
            if len(plans)==1:
                plans[0]['metrics'].update(cpu_load_ms=copy_ms,preload_wall_ms=elapsed)
            self.preload_timing=dict(mode=mode,prepare_wall_ms=1000*(prepared-started),
                loading_and_heads_wall_ms=1000*(copied-prepared),total_wall_ms=elapsed,
                h2d_gpu_ms=copy_ms,load_bytes=len(slots)*self.block_bytes,
                head_forward_wall_ms=head_wall,head_forward_cuda_envelope_ms=forward,
                copy_forward_envelope_overlap_ms=overlap,head_steps=head_steps,head_tokens=head_tokens)
            self.restore_job=None
            return self.preload_timing
        finally:
            self.hold_joins=False

    def register_demand(self, items, mode, clock_start):
        """只登记组和 CPU 区间，不分配 GPU 页或搬运；收到 resume 后才按队列触发。

        组内一次去重加载，组外继续使用原生 APC。serial 后缀先算前段再加载；
        suffix-overlap 在该组首次得到调度时发起 H2D，同时允许真实前段计算。
        """
        # 故障前 profiler 已冻结。恢复用独立计时，记录复制事件之前的主机开销。
        self.profiler = WallProfile(True)
        self.demand_mode=mode
        self.demand_clock_start=clock_start
        self.demand_groups={}
        self.demand_members={}
        self.demand_deferred={}
        self.demand_head_events=[]
        self.demand_origin=self.torch.cuda.Event(enable_timing=True)
        self.demand_origin.record()
        self.demand_timing=dict(mode=mode,load_policy='demand',prepare_wall_ms=0.,
            loading_and_heads_wall_ms=0.,total_wall_ms=0.,h2d_gpu_ms=0.,load_bytes=0,
            head_forward_wall_ms=0.,head_forward_cuda_envelope_ms=0.,
            copy_forward_envelope_overlap_ms=0.,head_steps=0,head_tokens=0,groups=[])
        for request,checkpoint,record in items:
            self.validate_manifest(request,checkpoint)
            if checkpoint['signature']!=self.signature:
                raise RuntimeError('Source/target KV tensor layouts differ')
            refs=[ref for ref in checkpoint.get('blocks',[
                dict(logical_block=i,cpu_slot=slot) for i,slot in enumerate(checkpoint['slots'])])
                if ref['logical_block']<(request.num_tokens-1)//16]
            start=refs[0]['logical_block']*16 if refs else 0
            end=(refs[-1]['logical_block']+1)*16 if refs else 0
            key=record.get('recovery_group') or request.request_id
            group=self.demand_groups.setdefault(key,dict(key=key,state='registered',items=[]))
            group['items'].append((request,checkpoint,record))
            self.demand_members[request.request_id]=key
            record.update(cpu_loaded_tokens=0,cpu_load_bytes=0,cpu_load_ms=None,
                cpu_available_tokens=len(refs)*16,gpu_reused_selected_tokens=0,
                gpu_evicted_running_requests=0,load_begin_token=start,load_end_token=end,
                preload_complete=False,native_apc_tokens_after_import=None,
                native_apc_tokens_after_join=None,recovery_requeues=0,gpu_space_waits=0,
                join_wait_deferrals=0,join_ms=0.,preload_wall_ms=None,
                restore_protocol='on-demand',kv_restore_mode=mode,kv_load_policy='demand',
                load_started_s=None,preload_complete_s=None)
            self.pending[request.request_id]=dict(request=request,checkpoint=checkpoint,
                start=start,end=end,metrics=record,demand_group=key)
        return self.demand_timing

    @profile_phase('restore_load')
    def load_demand(self, request, inside_schedule=False):
        """轮到本组时搬运；调度器内部空间不足则延后到本次前向结束再抢占腾页。

        原生 Scheduler 可能已经为 running 分配了本批工作，不能中途抢占这些请求。
        后缀 serial 只在前段已经真实完成的 advance_restores 中调用此函数。
        """
        if not hasattr(self,'demand_members') or request.request_id not in self.demand_members:
            return
        self.poll_demand()
        group=self.demand_groups[self.demand_members[request.request_id]]
        if group['state']!='registered':
            return
        plan=self.pending[request.request_id]
        if self.demand_mode=='serial' and plan['start']:
            cached=self.scheduler.kv_cache_manager.get_computed_blocks(request)[1]
            if max(request.num_computed_tokens,cached)<plan['start']:
                return
        if inside_schedule:
            pool=self.scheduler.kv_cache_manager.block_pool
            needed=set()
            cached_free=set()
            reserve=0
            for req,checkpoint,_ in group['items']:
                reserve=max(reserve,16,min(pool.num_gpu_blocks//8,
                    self.scheduler.max_num_running_reqs+512),
                    (req.num_tokens+15)//16+self.scheduler.kv_cache_manager.watermark_blocks)
                for ref in checkpoint.get('blocks',[]):
                    i=ref['logical_block']
                    if i>=(req.num_tokens-1)//16:
                        continue
                    key=req.block_hashes[i]
                    hit=pool.get_cached_block(key,[0])
                    if hit:
                        if hit[0].ref_cnt==0:
                            cached_free.add(hit[0].block_id)
                    else:
                        needed.add(key)
            if pool.get_num_free_blocks()<len(needed)+len(cached_free)+reserve:
                self.demand_deferred[group['key']]=None
                return
        self.demand_deferred.pop(group['key'],None)
        group['started']=time.perf_counter()
        plans=[]
        ids=[]
        slots=[]
        reserved={}
        for req,checkpoint,record in group['items']:
            plan,new,positions=self._prepare_restore(req,checkpoint,record,reserved)
            plan['demand_group']=group['key']
            plans.append(plan)
            ids.extend(block.block_id for block in new)
            slots.extend(positions)
            record.update(restore_protocol='on-demand',kv_load_policy='demand',
                kv_restore_mode=self.demand_mode,
                load_started_s=group['started']-self.demand_clock_start)
        group.update(plans=plans,prepared=time.perf_counter(),state='loading',
            job=self.copy(ids,slots,False) if ids else None)
        # serial 只等待当前组，不等待后面的组；并行只发起复制，下一轮非阻塞发布 READY。
        if group['job'] and self.demand_mode=='serial':
            with self.profiler.stage('restore_copy_wait'):
                group['job']['end'].synchronize()
        self.poll_demand()

    def poll_demand(self):
        """只发布已完成 H2D 的组；Event 和页引用在复制结束前一直存活。"""
        for group in getattr(self,'demand_groups',{}).values():
            if group['state']!='loading':
                continue
            job=group['job']
            if job and not job['end'].query():
                continue
            now=time.perf_counter()
            with self.profiler.stage('restore_publish'):
                for plan in group['plans']:
                    request=plan['request']
                    for begin,end in plan['ranges']:
                        self.scheduler.kv_cache_manager.block_pool.cache_full_blocks(
                            request,plan['logical'],begin,end,16,0)
                    cached=self.scheduler.kv_cache_manager.get_computed_blocks(request)[1]
                    plan['metrics'].update(preload_complete=True,native_apc_tokens_after_import=cached,
                        preload_complete_s=now-self.demand_clock_start)
                    if not plan['start']:
                        self.pending.pop(request.request_id,None)
            group.update(state='ready',finished=now)
            if job:
                job.pop('descriptors',None)
            timing=self.demand_timing
            timing['prepare_wall_ms']+=1000*(group['prepared']-group['started'])
            timing['loading_and_heads_wall_ms']+=1000*(now-group['prepared'])
            timing['total_wall_ms']+=1000*(now-group['started'])
            timing['h2d_gpu_ms']+=job['begin'].elapsed_time(job['end']) if job else 0.
            timing['load_bytes']+=job['bytes'] if job else 0

    def demand_step_timing(self, begin, end, wall_ms, head_tokens):
        """保存含前段重算的真实 Step 事件，结束时统一计算与各组 H2D 的交集。"""
        if head_tokens:
            self.demand_head_events.append((begin,end))
            self.demand_timing['head_forward_wall_ms']+=wall_ms
            self.demand_timing['head_steps']+=1
            self.demand_timing['head_tokens']+=head_tokens

    def demand_summary(self):
        """恢复结束后汇总事件；组区间可重叠，累计量不冒充恢复关键路径墙钟。"""
        self.stream.synchronize()
        self.torch.cuda.synchronize()
        self.poll_demand()
        origin=self.demand_origin
        spans=[(origin.elapsed_time(a),origin.elapsed_time(b)) for a,b in self.demand_head_events]
        self.demand_timing['head_forward_cuda_envelope_ms']=sum(b-a for a,b in spans)
        overlap=0.
        rows=[]
        for group in self.demand_groups.values():
            if group['state']!='ready':
                continue
            job=group['job']
            common=0.
            if job:
                lo,hi=origin.elapsed_time(job['begin']),origin.elapsed_time(job['end'])
                common=sum(max(0.,min(b,hi)-max(a,lo)) for a,b in spans)
            overlap+=common
            rows.append(dict(group=group['key'],requests=len(group['items']),
                started_s=group['started']-self.demand_clock_start,
                finished_s=group['finished']-self.demand_clock_start,
                load_bytes=job['bytes'] if job else 0,
                h2d_gpu_ms=job['begin'].elapsed_time(job['end']) if job else 0.,
                copy_forward_envelope_overlap_ms=common))
        self.profiler.stop()
        self.demand_timing.update(groups=rows,copy_forward_envelope_overlap_ms=overlap,
                                  restore_profile=self.profiler.snapshot())
        return self.demand_timing

    def make_import_room(self, count, reserve):
        """给所选块数 count 和重算余量 reserve 留空间，返回普通请求抢占数。

        无引用缓存可由原生分配淘汰；仍不足才抢占普通 running，保护本批恢复引用。
        整批放不下就报错，不静默减少加载量或改为延迟加载。
        """
        pool=self.scheduler.kv_cache_manager.block_pool
        evicted=0
        for victim in reversed(list(self.scheduler.running)):
            if pool.get_num_free_blocks()>=count+reserve:
                break
            if victim.request_id in self.imports:
                continue
            self.scheduler.running.remove(victim)
            self.scheduler._preempt_request(victim,time.monotonic())
            evicted+=1
        if pool.get_num_free_blocks()<count+reserve:
            raise RuntimeError('Selected cohort KV plus recompute headroom cannot fit on target GPU; '
                               'eager preload never truncates or switches to delayed loading')
        return evicted

    def validate_manifest(self, request, checkpoint):
        """加载前校验池标识、逻辑位置、Hash 和槽位范围，只接受一段连续区间。"""
        if checkpoint.get('epoch') is not None and checkpoint['epoch']!=self.epoch:
            raise RuntimeError('CPU manifest belongs to another backup pool')
        if 'blocks' not in checkpoint:
            return
        keys=SourceKVBackup.request_keys(request)
        positions=[]
        for ref in checkpoint['blocks']:
            position=ref['logical_block']
            positions.append(position)
            if (position<0 or position>=len(keys) or keys[position]!=ref['block_key']
                    or ref['generation']<1 or not 0<=ref['cpu_slot']<self.size//self.block_bytes):
                raise RuntimeError('CPU manifest hash/position/slot/generation mismatch')
        if positions!=sorted(set(positions)):
            raise RuntimeError('CPU manifest positions are duplicated or unordered')
        if positions and positions!=list(range(positions[0],positions[-1]+1)):
            raise RuntimeError('This phase supports one contiguous backup interval per request')

    def clip_prefill(self, request, computed, count):
        """把原生计算量裁到已加载后缀起点，避免重算覆盖后缀或在拼接前提前生成。"""
        plan=self.pending.get(request.request_id)
        if plan and plan.get('demand_group') in getattr(self,'demand_deferred',{}):
            return 0
        return min(count,max(0,plan['start']-computed)) if plan else count

    def waiting_for_join(self, request):
        """判断该 waiter 是否已到后缀拼接边界，会导致本轮调度量为零。

        同一轮前面请求可能刚安排共享前段；先绕过此 waiter，不能据此提前认定前向已完成。
        """
        plan=self.pending.get(request.request_id)
        if plan is None:
            return False
        if plan.get('demand_group') in getattr(self,'demand_deferred',{}):
            return True
        if 'demand_group' in plan and not plan['start'] and not plan['metrics']['preload_complete']:
            return False  # 等轮到该请求时加载前缀，不能当作已到拼接边界而永久跳过。
        if request.num_computed_tokens>=plan['start']:
            return True
        cached=self.scheduler.kv_cache_manager.get_computed_blocks(request)[1]
        return cached>=plan['start']

    def advance_restores(self):
        """调度前把真实已算完的前段与已加载后缀通过原生 APC 接起来。

        这里只同步并登记/校验块，不再次 H2D；必要时原生抢占后重入队，让块表重新采用连续链，
        不直接修改 num_computed_tokens 来跳过计算。
        """
        if getattr(self,'hold_joins',False):
            return
        self.poll_demand()
        scheduler=self.scheduler
        manager=scheduler.kv_cache_manager
        pool=manager.block_pool
        for rid,plan in list(self.pending.items()):
            request=plan['request']
            if 'demand_group' in plan:
                if not plan['start']:
                    continue
                cached=manager.get_computed_blocks(request)[1]
                if max(request.num_computed_tokens,cached)<plan['start']:
                    continue
                self.load_demand(request)
                plan=self.pending.get(rid)
                if plan is None or not plan['metrics']['preload_complete']:
                    continue
            start=plan['start']//16
            end=plan['end']//16
            hits,cached,_=manager.get_computed_blocks(request)
            computed=request.num_computed_tokens
            if computed<plan['start'] and cached<plan['start']:
                continue
            # 调度计数可能先于内核完成；拼接前必须确认前段 KV 已真实写好。
            started=time.perf_counter()
            self.torch.cuda.synchronize()
            if cached>=plan['start']:
                local=min(cached//16,end)
                prefix=list(hits.blocks[0][:local])
            else:
                local=start
                prefix=list(manager.get_blocks(rid).blocks[0][:start])
            if len(prefix)!=local:
                raise RuntimeError('Computed prefix blocks are missing at suffix join')
            pool.touch(prefix)
            self.imports[rid].extend(prefix)
            # 前段字节已真实算完，只补登记原生管理器尚未发布的完整块；
            # 不通过改写计算计数伪造已经恢复的进度。
            expected=SourceKVBackup.request_keys(request)
            for index,block in enumerate(prefix):
                boundary=(index+1)*16
                if block.block_hash is None or (block.block_hash_num_tokens or 0)<boundary:
                    pool.cache_full_blocks(request,prefix,index,index+1,16,0)
                elif _key(block.block_hash)!=expected[index]:
                    raise RuntimeError('Computed prefix hash mismatch at suffix join')
            # 后缀在整个前段重算期间持有引用，防止被原生分配淘汰。
            for i,block in enumerate(plan['blocks'],start):
                if _key(block.block_hash)!=expected[i] or block.ref_cnt<1:
                    raise RuntimeError('Preloaded suffix was evicted or changed before join')
            actual=manager.get_computed_blocks(request)[1]
            if actual<plan['end']:
                raise RuntimeError('Native APC cannot see the joined suffix')
            metrics=plan['metrics']
            metrics.update(native_apc_tokens_after_join=actual,
                join_ms=metrics['join_ms']+1000*(time.perf_counter()-started))
            if request in scheduler.running:
                # 用原生抢占/重入队重建块表；已完成的前段和导入后缀仍由 imports 保护。
                scheduler.running.remove(request)
                scheduler._preempt_request(request,time.monotonic())
                metrics['recovery_requeues']+=1
            del self.pending[rid]

    def release_imports(self):
        # waiting 尚未通过原生块表接管导入块，不能提前释放；
        # 后缀拼接后的重新入队也遵循同一接管规则。
        """原生块表接管后才释放临时导入引用；未入队采用或尚待拼接的页继续受保护。"""
        manager=self.scheduler.kv_cache_manager
        for rid in list(self.imports):
            if rid not in self.pending and manager.get_blocks(rid).blocks[0]:
                manager.block_pool.free_blocks(self.imports.pop(rid))

    def replay_operations(self, operations):
        """旧对照路径重放 GPU 引用增加/释放顺序；推理独立备份对照不使用它。"""
        pool = self.scheduler.kv_cache_manager.block_pool
        for kind, ids in operations:
            blocks = [pool.blocks[bid] for bid in ids]
            if kind == 'touch':
                pool.touch(blocks)
                for bid in ids:
                    self.replay_refs[bid] = self.replay_refs.get(bid,0)+1
            elif kind == 'free':
                pool.free_blocks(blocks)
                for bid in ids:
                    self.replay_refs[bid] -= 1
                    if not self.replay_refs[bid]:
                        del self.replay_refs[bid]
            else:
                raise ValueError('Unknown checkpoint GPU reference operation')

    def close(self):
        """先等复制流结束，再释放页引用、解除 CPU 锁页注册、关闭映射和 FD。"""
        self.stream.synchronize()
        self.restore_job=None
        self.release_imports()
        pool = self.scheduler.kv_cache_manager.block_pool
        for blocks in self.imports.values():
            pool.free_blocks(blocks)
        self.imports.clear()
        self.pending.clear()
        pool.free_blocks([pool.blocks[bid] for bid,n in self.replay_refs.items() for _ in range(n)])
        self.replay_refs.clear()
        for chunk in self.registered:
            result = self.cudart.cudaHostUnregister(self.base+chunk*self.REGISTER_CHUNK)
            if result:
                raise RuntimeError(f'CPU KV cudaHostUnregister failed: {result}')
        self.memory.close()
        os.close(self.fd)


class SourceKVBackup:
    """源实例的增量备份状态：选择完整块、提交 D2H、发布 READY 目录并冻结。

    临时持有 GPU 引用防止 DMA 期间页被复用，真正容量由 CheckpointIndex 控制。
    """
    def __init__(self, transfer, policy='full', manifest_mode='delta', debug_oracle=False, queue_config=None,
                 pool_policy='reselect', placement_policy='replan'):
        self.transfer = transfer
        self.profiler=getattr(transfer,'profiler',None) or WallProfile()
        self.index = CheckpointIndex(transfer.size//transfer.block_bytes)
        # jobs 保留复制 Event、描述符和额外 GPU 引用；结束事件完成前三者都不能丢。
        self.jobs = deque()
        self.submitted_bytes = self.completed_bytes = self.copy_ms = self.submit_ms = 0.
        self.frozen = False
        self.operations = []
        self.published, self.dirty = {}, True
        self.policy=policy
        self.pool_policy=pool_policy
        if placement_policy=='fixed-prefix' and pool_policy!='retain-active':
            raise ValueError('Fixed placement requires retain-active CPU backups')
        self.fixed_targets = {} if placement_policy=='fixed-prefix' else None
        self.retired_blocks=self.priority_evicted_blocks=0
        self.queue_config=queue_config
        if policy in QUEUE_BACKUP_POLICIES and (not queue_config or not queue_config.get('survivors')):
            raise ValueError('Recovery-queue backup requires surviving instance IDs')
        self.prediction_calls=0
        self.prediction_ms=0.
        self.recovery_plan=None
        self.published_plan_version=0
        self.completed_recovery_plan=None
        self.step=0
        self.completed_step=0
        self.forecast_step=0
        self.selected,self.owners={},{}
        self.prefix_rows = None  # 上次选块使用的各请求候选页表。
        self.prefix_frontier = None
        # selected: Hash→物理 GPU 块；owners: 请求→逻辑位置集合。共享块只计一份容量。
        self.versions={}
        self.selection_calls=self.deferred_additions=0
        self.events=deque(maxlen=5)
        self.publish_invalidations=None
        self.replay_copy_wait_ms=0.
        self.manifest_mode,self.debug_oracle=manifest_mode,debug_oracle
        # 下面的反向索引只加速目录发布，不缓存候选块收集或改变选块；
        # 避免目录优化同时改变备份策略，影响实验可比性。
        self.locations,self.dirty_positions={},{}
        # locations: Hash→引用它的请求/位置；dirty_positions 只通知真正受变化影响的位置。
        self.oracle={}
        self.manifest_freeze_ms=0.
        self.allocation_reclaim=dict(checks=0,released_blocks=0,freed_gpu_blocks=0,retries=0,retry_successes=0)

    def manifest(self, request, rid=None):
        """生成一个请求当前可恢复的连续 READY 区间，返回带布局/版本的块引用。

        前缀从 0 开始，后缀只取末端连续段；存在但无法连成该区间的 READY 块另行计数。
        """
        rid=request.request_id if rid is None else rid
        keys=self.request_keys(request)
        allowed=range(len(keys)) if self.policy=='full' else self.owners.get(rid,())
        blocks=[dict(logical_block=i,**ref) for i in sorted(allowed)
                if i<len(keys) and (ref:=self.index.ref(keys[i])) is not None]
        omitted=0
        if self.policy=='suffix-first' and blocks:
            # 在线更新也只发布最右侧连续 READY 区间；
            # 其他共享 READY 块仍占物理容量，但不能跨缺口假装可恢复。
            start=len(blocks)-1
            while start and blocks[start-1]['logical_block']+1==blocks[start]['logical_block']:
                start-=1
            omitted=start
            blocks=blocks[start:]
        elif blocks:
            length=0
            while length<len(blocks) and blocks[length]['logical_block']==length:
                length+=1
            omitted=len(blocks)-length
            blocks=blocks[:length]
        slots=[b['cpu_slot'] for b in blocks] if blocks and blocks[0]['logical_block']==0 else []
        return dict(slots=slots,blocks=blocks,signature=self.transfer.signature,
            epoch=getattr(self.transfer,'epoch',None),version=self.versions.get(rid,0),
            unpublished_ready_blocks=omitted)

    @staticmethod
    def request_keys(request):
        """生成带 KV 组号的原生 Hash，最多覆盖还需生成下一 token 之前的完整块。"""
        if hasattr(request, 'kv_backup_keys'):
            return request.kv_backup_keys
        from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
        return [_key(make_block_hash_with_group_id(h,0))
                for h in request.block_hashes[:(request.num_tokens-1)//16]]

    def legacy_updates(self, ids):
        """旧发布控制：重建请求目录，返回发生变化的完整 manifest。"""
        scheduler = self.transfer.scheduler
        result = []
        for rid,request in scheduler.requests.items():
            if not self.dirty and rid in self.published:
                continue
            manifest=self.manifest(request,rid)
            self.profiler.add('manifest_rebuilt_requests',1)
            previous=self.published.get(rid)
            if previous is not None:
                manifest['version']=previous['version']
            if previous!=manifest:
                self.versions[rid]=self.versions.get(rid,0)+1
                manifest['version']=self.versions[rid]
                result.append(dict(request_id=ids[rid],**manifest))
                self.profiler.add('manifest_full_entries',len(manifest['blocks']))
                self.published[rid]=manifest
        self.published = {rid: manifest for rid,manifest in self.published.items() if rid in scheduler.requests}
        self.dirty = False
        return result

    @profile_phase('metadata_events')
    def mark_keys(self, keys):
        """把 Hash 的 READY/撤销变化标到所有引用它的请求位置，返回是否影响已发布范围。"""
        if self.manifest_mode!='delta':
            return False
        visible=False
        for key in keys:
            for rid,position in self.locations.get(key,()):
                self.dirty_positions.setdefault(rid,set()).add(position)
                state=self.published[rid]
                visible|=(rid in self.transfer.scheduler.requests
                          and state['start_block']<=position<state['end_block'])
        return visible

    @profile_phase('metadata_events')
    def mark_owners(self, owners):
        """选择策略改变覆盖位置时，只把有变化的位置标脏，供目录增量更新。"""
        if self.manifest_mode!='delta':
            return
        for rid in self.owners.keys()|owners.keys():
            changed=self.owners.get(rid,set())^owners.get(rid,set())
            if changed:
                self.dirty_positions.setdefault(rid,set()).update(changed)

    def sync_publication_requests(self):
        """在请求加入、增长或退出时维护 Hash → 请求位置反向索引。

        READY 事件之后只通知相关位置，避免每轮重扫所有请求的整份目录。
        """
        requests=self.transfer.scheduler.requests
        for rid in self.published.keys()-requests.keys():
            state=self.published.pop(rid)
            for position,key in enumerate(state['keys']):
                self.locations[key].discard((rid,position))
                if not self.locations[key]:
                    del self.locations[key]
            self.dirty_positions.pop(rid,None)
        for rid,request in requests.items():
            state=self.published.get(rid)
            length=min(len(request.block_hashes),(request.num_tokens-1)//16)
            same_request=(state is not None and (state['request'] is request or
                (hasattr(request,'backup_identity') and
                 getattr(state['request'],'backup_identity',None)==request.backup_identity)))
            if same_request and len(state['keys'])==length:
                continue
            keys=self.request_keys(request)  # 沿用原生键转换，不另外缓存候选 Hash。
            if state is None:
                state=dict(request=request,keys=[],ready={},start_block=0,end_block=0,
                    unpublished_ready_blocks=0,version=0)
                self.published[rid]=state
            old=state['keys']
            positions=self.dirty_positions.setdefault(rid,set())
            common = min(len(old), len(keys))
            start = common if same_request and old[:common] == keys[:common] else 0
            for position in range(start,max(len(old),len(keys))):
                before=old[position] if position<len(old) else None
                after=keys[position] if position<len(keys) else None
                if before==after:
                    continue
                if before is not None:
                    self.locations[before].discard((rid,position))
                    if not self.locations[before]:
                        del self.locations[before]
                if after is not None:
                    self.locations.setdefault(after,set()).add((rid,position))
                positions.add(position)
            state.update(request=request,keys=keys)

    def publication_delta(self, rid, positions):
        """按 positions 编辑引用，返回本请求的增删量；没有可见变化时返回 None。

        ready 可有缺口，公开范围必须连续；前缀取零起点，后缀取最右连续段。
        """
        state=self.published[rid]
        ready=state['ready']
        keys=state['keys']
        self.profiler.add('manifest_positions_checked',len(positions))
        old_start,old_end=state['start_block'],state['end_block']
        changed,missing=set(),set()
        allowed=self.owners.get(rid,())
        for position in positions:
            ref=(self.index.ref(keys[position]) if position<len(keys)
                 and (self.policy=='full' or position in allowed) else None)
            before=ready.get(position)
            if ref is not None:
                ref=dict(logical_block=position,**ref)
            if before==ref:
                continue
            changed.add(position)
            if ref is None:
                ready.pop(position,None)
                missing.add(position)
            else:
                ready[position]=ref
        if self.policy=='suffix-first' and ready:
            right=max((p for p in changed if p in ready),default=old_end-1)
            if old_end-1 in ready:
                right=max(right,old_end-1)
            elif right<old_end:
                right=max(ready)  # 最右端被移除时，重新定位实际剩余的右边界。
            end=right+1
            start=end
            old_surviving=max((p+1 for p in missing if old_start<=p<old_end),default=old_start)
            while start-1 in ready:
                start=old_surviving if start==old_end else start-1
        elif self.policy!='suffix-first':
            start=0
            end=min((p for p in missing if p<old_end),default=old_end)
            while end in ready:
                end+=1
        else:
            start=end=0
        omitted=len(ready)-(end-start)
        removed=set(range(old_start,min(old_end,start)))|set(range(max(old_start,end),old_end))
        # 新旧区间重叠部分只替换已变化位置，避免重发整段目录。
        replaced={p for p in changed if old_start<=p<old_end and start<=p<end}
        removed.update(replaced)
        added=set(range(start,min(end,old_start)))|set(range(max(start,old_end),end))|replaced
        if state['version'] and not removed and not added and omitted==state['unpublished_ready_blocks']:
            return None
        version=self.versions.get(rid,0)+1
        delta=dict(base_version=state['version'],version=version,epoch=getattr(self.transfer,'epoch',None),
            signature=self.transfer.signature,remove=sorted(removed),add=[ready[p] for p in sorted(added)],
            start_block=start,end_block=end,unpublished_ready_blocks=omitted,initial=not state['version'])
        state.update(start_block=start,end_block=end,unpublished_ready_blocks=omitted,version=version)
        self.versions[rid]=version
        self.profiler.add('manifest_delta_additions',len(added))
        self.profiler.add('manifest_delta_removals',len(removed))
        self.profiler.add('manifest_full_entries_equivalent',end-start)
        return delta

    @profile_phase('metadata_build')
    def updates(self, ids):
        """返回本轮可发布的目录增量，ids 将原生请求 ID 转回数据集 ID。

        可选 oracle 仅核对增量与旧目录结果，正式计时无需开启。
        """
        if self.manifest_mode=='legacy':
            return self.legacy_updates(ids)
        dirty=self.dirty
        self.sync_publication_requests()
        updates=[]
        for rid,request in self.transfer.scheduler.requests.items():
            positions=self.dirty_positions.pop(rid,None)
            state=self.published[rid]
            if positions is not None or not state['version']:
                self.profiler.add('manifest_edited_requests',1)
                delta=self.publication_delta(rid,positions or ())
                if delta is not None:
                    updates.append(dict(request_id=ids[rid],manifest_delta=delta))
            if self.debug_oracle:
                previous=self.oracle.get(rid)
                if dirty or previous is None:
                    expected=self.manifest(request,rid)
                    expected['version']=previous['version'] if previous else state['version']-1
                    if previous!=expected:
                        expected['version']+=1
                    self.oracle[rid]=expected
                actual=self.published_manifest(rid)
                if actual!=self.oracle[rid]:
                    differences={k:(actual.get(k),self.oracle[rid].get(k)) for k in actual
                                 if actual.get(k)!=self.oracle[rid].get(k)}
                    raise RuntimeError(f'Manifest delta oracle mismatch: {rid}: {differences}')
        self.oracle={rid:value for rid,value in self.oracle.items() if rid in self.published}
        self.dirty=False
        return updates

    def published_manifest(self, rid):
        """读取已发布区间的完整视图，供故障冻结核对，不查询 DMA 完成状态。"""
        if self.manifest_mode=='legacy':
            return self.published[rid]
        state=self.published[rid]
        return materialize_manifest(dict(state,blocks_by_position={p:state['ready'][p]
            for p in range(state['start_block'],state['end_block'])},
            signature=self.transfer.signature,epoch=getattr(self.transfer,'epoch',None)))

    def take_operations(self):
        operations, self.operations = self.operations, []
        return operations

    def take_recovery_plan(self, ids):
        """选中块全部 READY 后才发布计划，版本绑定完成保护的 Step。"""
        if (self.recovery_plan is None or self.jobs
                or (self.policy!='full' and len(self.index.entries)!=len(self.selected))):
            return None
        self.completed_step=self.step
        # 同一预测只发送一次；最新完成 Step 在故障冻结时写入，避免每步重发整张计划。
        version=self.recovery_plan['version']
        if version<=self.published_plan_version:
            return None
        plan=dict(self.recovery_plan,version=version,backup_step=self.step,
                  forecast_step=self.forecast_step,
                  request_ids=[ids[rid] for rid in self.recovery_plan['request_ids']])
        if plan.get('placement_policy')=='fixed-prefix':
            plan['fixed_targets']={ids[rid]: worker
                                  for rid, worker in self.recovery_plan['fixed_targets'].items()}
        self.published_plan_version=plan['version']
        self.completed_recovery_plan=plan
        return plan

    @profile_phase('backup_poll')
    def poll(self):
        """非阻塞回收复制流队首已完成任务：标 READY、通知目录、释放临时 GPU 引用。

        任务在同一复制流上有序执行，遇到未完成队首就停止，不等待后续任务。
        """
        while self.jobs and self.jobs[0]['end'].query():
            job = self.jobs.popleft()
            self.index.complete(job['keys'])
            self.dirty = True
            self.mark_keys(job['keys'])
            self.completed_bytes += job['bytes']
            duration=job['begin'].elapsed_time(job['end'])
            self.copy_ms += duration
            self.profiler.add('d2h_gpu_ms',duration)
            self.profiler.add('d2h_completed_bytes',job['bytes'])
            self.transfer.scheduler.kv_cache_manager.block_pool.free_blocks(job['blocks'])
            self.operations.append(['free',[b.block_id for b in job['blocks']]])
        if self.policy!='full':
            retired=self.index.retain(self.selected)
            if retired:
                self.dirty=True
                self.mark_keys(retired)

    def before_replayed_step(self):
        """显式 step-fenced 控制：在正常前向前等待 D2H 并释放额外引用。

        只在故障检查之后调用，故障冻结不走此等待；默认 async 不调用它。
        """
        begin=time.perf_counter()
        for job in self.jobs:
            job['end'].synchronize()
        self.replay_copy_wait_ms+=1000*(time.perf_counter()-begin)
        self.poll()
        self.take_operations()  # 清空引用操作；此模式不拿它替代另一组的真实备份。

    @profile_phase('backup_submit')
    def submit(self):
        """真实前向结束后收集当前 running 的已计算完整块，选择并异步提交 D2H。

        先预留 CPU 槽位再保护 GPU 页；返回时备份可能仍是 PENDING，不代表故障时可恢复。
        """
        if self.frozen:
            return
        self.step+=1
        begin = time.perf_counter()
        scheduler = self.transfer.scheduler
        if self.pool_policy=='retain-active':
            # 复用目录的增量反向索引判断存活，waiting/preempted 仍属于活跃请求。
            # PENDING 即便已无请求引用也须等 DMA 完成，不能提前把槽位给下一次复制。
            if self.manifest_mode=='delta':
                self.sync_publication_requests()
                active=self.locations
            else:
                active={key for request in scheduler.requests.values() for key in self.request_keys(request)}
            retired=self.index.retain(active)
            self.retired_blocks+=len(retired)
            if retired:
                self.prefix_rows=self.prefix_frontier=None
                self.dirty=True
                visible=self.mark_keys(retired)
                if visible and self.publish_invalidations is not None:
                    self.publish_invalidations()
            if self.policy!='full':
                # CPU 内容不会因新队列排序而撤销。共享块可被其他活跃请求零拷贝引用。
                selected={key:self.selected[key] for key in self.index.entries}
                owners={}
                for rid,request in scheduler.requests.items():
                    positions=set()
                    for position,key in enumerate(self.request_keys(request)):
                        if key not in selected:
                            if self.policy=='suffix-first':
                                continue
                            break
                        positions.add(position)
                    owners[rid]=positions
                if owners!=self.owners:
                    self.dirty=True
                    self.mark_owners(owners)
                self.selected,self.owners=selected,owners
        plan_requests=getattr(scheduler,'group_plan_inputs',scheduler.running)
        refresh=(self.recovery_plan is None or
                 (plan_requests is not None and self.step-self.forecast_step>=GROUP_PLAN_REFRESH_STEPS))
        if self.queue_config and plan_requests and refresh:
            # 只读真正 READY 的连续前缀；PENDING、已选但未拷完的块不参与减免。
            ready={}
            for request in plan_requests:
                rid=request.request_id
                native=scheduler.requests[rid]
                allowed=self.owners.get(rid,())
                length=0
                for position,key in enumerate(self.request_keys(native)):
                    if (self.policy!='full' and position not in allowed) or self.index.ref(key) is None:
                        break
                    length+=16
                ready[rid]=length
            started=time.perf_counter()
            if self.fixed_targets is not None:
                # 暂时不在 running 的旧请求仍保留归属；只在请求真正退出后删除。
                self.fixed_targets = {rid: worker for rid, worker in self.fixed_targets.items()
                                      if rid in scheduler.requests}
            with self.profiler.stage('backup_queue_prediction'):
                order,groups,plan=predict_backup_queues(plan_requests,**self.queue_config,
                    return_plan=True,ready_prefix_tokens=ready,
                    fixed_targets=self.fixed_targets)
            if self.fixed_targets is not None:
                for worker, queue in plan['queues'].items():
                    for row in queue:
                        self.fixed_targets[plan['request_ids'][row['cohort_index']]] = worker
            self.prediction_ms+=1000*(time.perf_counter()-started)
            self.prediction_calls+=1
            self.forecast_step=self.step
            self.recovery_plan=dict(plan,version=self.prediction_calls)
            self.prediction_cache=(None,order,groups)
        # GPU 原生 Hash 带 KV 组号，源选块和目标识别必须使用相同键。
        from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
        with self.profiler.stage('candidate_scan'):
            # 后台选择策略随后必定按 selected 回收，没必要先扫描全部活跃 Hash 再回收一次。
            if self.pool_policy!='retain-active' and (self.policy=='full' or not getattr(scheduler,'normalized_backup_candidates',False)):
                active = set()
                for request in scheduler.requests.values():
                    if hasattr(request,'kv_backup_all_keys'):
                        active.update(request.kv_backup_all_keys)
                    else:
                        active.update(_key(make_block_hash_with_group_id(h,0)) for h in request.block_hashes)
                retired=self.index.retain(active)
                self.retired_blocks+=len(retired)
                if retired:
                    self.dirty=True
                    visible=self.mark_keys(retired)
                    if visible and self.publish_invalidations is not None:
                        self.publish_invalidations()
            blocks, keys, slots = [], [], []
            candidates = []
            prefix_rows = None
            equal_prefix = (self.policy == 'prefix-first'
                            and getattr(scheduler, 'normalized_backup_candidates', False))
            online_group = self.policy in QUEUE_BACKUP_POLICIES and hasattr(scheduler, 'group_plan_inputs')
            if equal_prefix or online_group:
                rows = tuple(request.kv_backup_candidates for request in scheduler.running)
                # 进度可能只增加了几个 token，尚未产生新完整页。只有上一版已写入
                # 全部选中槽位时，才跳过重选、回收和预留；目录仍由后台正常发布。
                if (self.prefix_rows is not None and len(rows) == len(self.prefix_rows)
                        and all(new is old for new, old in zip(rows, self.prefix_rows))
                        and (not online_group or scheduler.group_plan_inputs is None)
                        and not self.jobs and len(self.index.entries) == len(self.selected)):
                    self.profiler.add('group_selection_reused' if online_group else 'prefix_selection_reused', 1)
                    self.submit_ms += 1000 * (time.perf_counter() - begin)
                    return
                if online_group:
                    self.prefix_rows = rows
                else:
                    prefix_rows = rows
            else:
                for request in scheduler.running:
                    if self.policy != 'full' and hasattr(request, 'kv_backup_candidates'):
                        candidates.extend(request.kv_backup_candidates)
                        continue
                    request_keys = self.request_keys(request)
                    available = min(request.num_computed_tokens // 16, len(request_keys))
                    for position, block in enumerate(scheduler.kv_cache_manager.get_blocks(request.request_id).blocks[0][:available]):
                        if block is None or block.is_null or block.block_hash is None:
                            continue
                        key = _key(block.block_hash)
                        if self.policy != 'full':
                            if key != request_keys[position]:
                                raise RuntimeError('Candidate KV hash/position mismatch')
                            candidates.append((request.request_id, position, available, key, block))
                            continue
                        slot = self.index.reserve(key)
                        if slot is not None:
                            blocks.append(block)
                            keys.append(key)
                            slots.append(slot)
        if self.policy != 'full':
            self.select_candidates(candidates, blocks, keys, slots, prefix_rows=prefix_rows)
        if blocks:
            # 临时引用阻止页在 D2H 中途被释放/复用；async 下也可能影响原生淘汰顺序。
            scheduler.kv_cache_manager.block_pool.touch(blocks)
            self.operations.append(['touch',[b.block_id for b in blocks]])
            job = self.transfer.copy([block.block_id for block in blocks],slots,True)
            job.update(blocks=blocks,keys=keys)
            self.jobs.append(job)
            self.submitted_bytes += job['bytes']
            self.profiler.add('d2h_submitted_bytes',job['bytes'])
        self.submit_ms += 1000*(time.perf_counter()-begin)

    @profile_phase('selection_and_eviction')
    def select_candidates(self, candidates, blocks, keys, slots, prefix_rows=None):
        """按策略从 candidates 选块，更新覆盖位置并把新增拷贝追加到 blocks/keys/slots。

        复用槽位前先撤销旧目录；PENDING 无法回收时暂缓新增，不突破源 CPU 池预算。
        """
        self.selection_calls+=1
        if not getattr(self.transfer.scheduler,'normalized_backup_candidates',False):
            ends={}
            for rid,position,_,_,_ in candidates:
                ends[rid]=max(ends.get(rid,0),position+1)
            candidates=[(rid,i,ends[rid],key,block) for rid,i,_,key,block in candidates]
        if prefix_rows is not None and self.pool_policy!='retain-active':
            with self.profiler.stage('block_selection'):
                owners = None
                new_prefix_blocks = None
                if self.prefix_frontier is not None and len(self.selected) == self.index.capacity:
                    owners = reuse_full_prefix_selection(prefix_rows, self.prefix_rows,
                        self.selected, self.owners, self.prefix_frontier)
                elif (self.prefix_rows is not None and not self.jobs
                        and len(self.selected) == len(self.index.entries)):
                    extension = extend_prefix_selection(prefix_rows, self.prefix_rows,
                        self.selected, self.owners, self.index.capacity)
                    if extension is not None:
                        new_prefix_blocks, owners = extension
                        self.selected.update(new_prefix_blocks)
                        self.profiler.add('prefix_selection_extensions', 1)
                if owners is None:
                    selected, owners, self.prefix_frontier = select_prefix_rows(
                        prefix_rows, self.index.capacity, record_frontier=True)
                    self.profiler.add('prefix_full_scans', 1)
                else:
                    selected = self.selected
                    if new_prefix_blocks is None:
                        self.profiler.add('prefix_frontier_reuses', 1)
            self.prefix_rows = prefix_rows
            if (selected is self.selected and not self.jobs
                    and (new_prefix_blocks is not None or len(self.index.entries) == len(selected))):
                # 旧槽位保持 READY。共享页新增的请求引用仍要发目录增量。
                if owners != self.owners:
                    self.dirty = True
                    self.mark_owners(owners)
                    self.owners = owners
                if new_prefix_blocks is not None:
                    for key, block in new_prefix_blocks.items():
                        blocks.append(block)
                        keys.append(key)
                        slots.append(self.index.reserve(key))
                    self.events.append(dict(selected=len(selected),new=len(keys),evicted=0,
                        sample_new=keys[:2],sample_evicted=[]))
                return
        else:
            scheduler = self.transfer.scheduler
            running = scheduler.running if self.policy in QUEUE_BACKUP_POLICIES else ()
            requests = scheduler.requests.values() if self.policy == 'request-fifo' else running
            if prefix_rows is not None:
                self.prefix_rows=prefix_rows
                candidates=[row for rows in prefix_rows for row in rows]
            result = choose_backup_blocks(candidates, self.index.capacity, self.policy,
                requests, running, self.queue_config, getattr(self, 'prediction_cache', None), self.profiler,
                plan_requests=(None if self.forecast_step else
                               getattr(scheduler, 'group_plan_inputs', running)),
                candidate_rows=self.prefix_rows if hasattr(scheduler, 'group_plan_inputs') else None,
                selected=dict(self.selected) if self.pool_policy=='retain-active' else None,
                owners={rid:set(positions) for rid,positions in self.owners.items()}
                    if self.pool_policy=='retain-active' else None)
            self.prediction_cache = result['prediction_cache']
            if result['plan'] is not None:
                self.prediction_calls+=1
                self.recovery_plan=dict(result['plan'],version=self.prediction_calls)
                self.prediction_ms+=result['prediction_ms']
            selected,owners=result['selected'],result['owners']
        if owners!=self.owners:
            self.dirty=True
            self.mark_owners(owners)
        self.selected,self.owners=selected,owners
        evicted=self.index.retain(selected)
        self.priority_evicted_blocks+=len(evicted)
        if evicted:
            self.dirty=True
            self.mark_keys(evicted)
            # 复用槽位前先沿同一有序管道撤销旧逻辑引用；
            # 故障时还会核对池标识和槽位代际，
            # 防止把已经被新字节覆盖的旧目录发给恢复目标。
            if self.publish_invalidations is not None:
                self.publish_invalidations()
        for key,block in selected.items():
            if key in self.index.entries:
                continue
            if not self.index.free and self.index.next_slot>=self.index.capacity:
                self.deferred_additions+=1
                continue
            slot=self.index.reserve(key)
            blocks.append(block)
            keys.append(key)
            slots.append(slot)
        assert all(key in selected for key in keys)
        self.events.append(dict(selected=len(selected),new=len(keys),evicted=len(evicted),
            sample_new=keys[:2],sample_evicted=evicted[:2]))

    def freeze(self, request_ids):
        """故障时返回请求检查点和槽位目录，只使用已发布 READY 数据。

        不 poll、不等待、不紧急补拷；随后清理完成的 DMA 不会追加到该冻结现场。
        """
        started=time.perf_counter()
        self.frozen = True
        scheduler = self.transfer.scheduler
        requests = {}
        for rid in request_ids:
            request = scheduler.requests[rid]
            requests[rid] = self.manifest(request,rid)
            if self.manifest_mode=='delta' and rid in self.published:
                if requests[rid]!=self.published_manifest(rid):
                    raise RuntimeError(f'Frozen/published CPU manifest mismatch: {rid}')
        fault_slots={block['cpu_slot'] for checkpoint in requests.values() for block in checkpoint['blocks']}
        self.manifest_freeze_ms=1000*(time.perf_counter()-started)
        return dict(requests=requests,signature=self.transfer.signature,epoch=getattr(self.transfer,'epoch',None),
            recovery_plan=(dict(self.completed_recovery_plan,backup_step=self.completed_step)
                           if self.completed_recovery_plan is not None else None),
            slot_directory=self.index.directory(),
            stats=self.stats(len(fault_slots)))

    def stats(self, fault_unique=None):
        """只读记录容量、READY/PENDING、累计流量和耗时，不改变故障时可用备份。"""
        ready=self.index.ready_count
        allocated=len(self.index.entries)
        return dict(capacity_bytes=self.transfer.size,block_bytes=self.transfer.block_bytes,
                manifest_mode=self.manifest_mode,manifest_debug_oracle=self.debug_oracle,
                manifest_freeze_ms=self.manifest_freeze_ms,
                allocation_reclaim=dict(self.allocation_reclaim),
                backup_policy=self.policy,pool_policy=self.pool_policy,
                evictions=self.index.evictions,retired_blocks=self.retired_blocks,
                priority_evicted_blocks=self.priority_evicted_blocks,selection_calls=self.selection_calls,
                queue_prediction_calls=self.prediction_calls,queue_prediction_ms=self.prediction_ms,
                replay_copy_wait_ms=self.replay_copy_wait_ms,
                deferred_additions=self.deferred_additions,selection_events=list(self.events),
                capacity_blocks=self.index.capacity,allocated_blocks=allocated,
                ready_unique_blocks=ready,ready_unique_bytes=ready*self.transfer.block_bytes,
                allocated_bytes=allocated*self.transfer.block_bytes,free_blocks=self.index.capacity-allocated,
                fault_running_ready_unique_blocks=fault_unique,
                peak_bytes=self.index.peak*self.transfer.block_bytes,completed_store_bytes=self.completed_bytes,
                registered_bytes=sum(min(self.transfer.REGISTER_CHUNK,
                    self.transfer.size-chunk*self.transfer.REGISTER_CHUNK) for chunk in self.transfer.registered),
                submitted_store_bytes=self.submitted_bytes,pending_blocks=sum(len(j['keys']) for j in self.jobs),
                store_ms=self.copy_ms,submit_ms=self.submit_ms,allocation_misses=self.index.misses)

    def close(self):
        # 等待 DMA 仅为安全清理，不把后来完成的块补进冻结目录。
        """仅为安全清理等待在途 D2H、释放 GPU 引用；不更新冻结目录。"""
        for job in self.jobs:
            job['end'].synchronize()
            self.transfer.scheduler.kv_cache_manager.block_pool.free_blocks(job['blocks'])
        self.jobs.clear()


class BackgroundKVBackup:
    """前台登记已完成 Step，后台选块和复制；只发布真正 READY 的目录。

    后台只读不可变请求快照。原生 BlockPool 的 touch/free 始终由前台执行，
    发布锁只保护目录和 DMA 提交，不覆盖扫描、路由预测或等待 CUDA 完成。
    """
    def __init__(self, transfer, policy='full', manifest_mode='delta', debug_oracle=False,
                 queue_config=None, *, ids, publish, model_executor=None, pool_policy='reselect',
                 placement_policy='replan', observe_publication=None):
        self.transfer, self.ids, self.publish = transfer, ids, publish
        self.observe_publication = observe_publication
        self.profiler = transfer.profiler
        self.background_profile = WallProfile(self.profiler.enabled)
        self.pending = Queue(maxsize=1)
        self.snapshot_ready = threading.Condition()
        self.deferred_changes = {}
        self.released = deque()
        self.gate, self.stopped = threading.Lock(), threading.Event()
        self.frozen = False
        self.error = None
        self.step = self.completed_step = self.processed_step = self.ready_step_candidate = 0
        self.coalesced = 0
        self.cancelled_snapshots = 0
        self.operations = []
        self.held_blocks = {}
        self.forward_intervals, self.work_intervals = deque(maxlen=256), deque(maxlen=256)
        self.visible, self.completed_ids, self.protected_steps = {}, set(), {}
        self.request_states, self.key_steps = {}, {}
        self.progress = (0, 0, 0)  # 已发布 Step、READY 字节、实际完成 D2H 字节。
        self.active_snapshot = None
        self.group_plan_step = 0
        self.completed_recovery_plan = None
        self.foreground_requests = transfer.scheduler.requests
        pool = SimpleNamespace(touch=lambda blocks: None, free_blocks=lambda blocks: None)
        manager = SimpleNamespace(block_pool=pool,
            get_blocks=lambda rid: SimpleNamespace(blocks=[self.snapshot_scheduler.requests[rid].gpu_blocks]))
        self.snapshot_scheduler = SimpleNamespace(requests={}, running=[], kv_cache_manager=manager,
            normalized_backup_candidates=True)
        proxy = SimpleNamespace(size=transfer.size, block_bytes=transfer.block_bytes,
            signature=transfer.signature, epoch=transfer.epoch, registered=transfer.registered,
            REGISTER_CHUNK=transfer.REGISTER_CHUNK, scheduler=self.snapshot_scheduler,
            profiler=self.background_profile, copy=self._copy)
        self.core = SourceKVBackup(proxy, policy, manifest_mode, debug_oracle, queue_config,
                                  pool_policy, placement_policy)
        self.core.publish_invalidations = self._publish
        self.allocation_reclaim = self.core.allocation_reclaim
        self.last_stats = self.core.stats()
        self.last_profile = self.background_profile.snapshot()
        self.model_executor = model_executor
        self.forward_ready = self.snapshot_ready if model_executor is not None else None
        self.foreground_idle = False
        self.submitted_forward_step = 0
        self.output_worker = None
        if model_executor is not None:
            self.original_execute_model = model_executor.execute_model
            model_executor.execute_model = self._execute_model
            worker = getattr(getattr(model_executor, 'driver_worker', None), 'worker', None)
            if getattr(worker, 'use_v2_model_runner', False):
                from vllm.v1.worker.gpu.async_utils import AsyncOutput
                self.output_worker, self.output_type = worker, AsyncOutput
                self.original_sample_tokens = worker.sample_tokens
                worker.sample_tokens = self._sample_tokens
        # CUDA 页注册和描述符构造也计入后台，不能混入前台的嵌套计时栈。
        transfer.profiler = self.background_profile
        self.thread = threading.Thread(target=self._run, name='kv-backup', daemon=True)
        self.thread.start()

    def _execute_model(self, *args, **kwargs):
        result = self.original_execute_model(*args, **kwargs)
        if self.output_worker is None:
            self._signal_forward()
            return result
        scheduler_output = args[0] if args else kwargs['scheduler_output']
        if not scheduler_output.total_num_scheduled_tokens:
            self._signal_forward()
        return result

    def _signal_forward(self):
        with self.forward_ready:
            self.submitted_forward_step = self.step + 1
            self.forward_ready.notify()

    def _sample_tokens(self, *args, **kwargs):
        output = self.original_sample_tokens(*args, **kwargs)
        if isinstance(output, self.output_type):
            original_get_output = output.get_output

            def get_output():
                # V2 已提交采样输出的 D2H。前台等原生 Event 时，后台再备份上一轮。
                self._signal_forward()
                return original_get_output()

            output.get_output = get_output
        else:
            self._signal_forward()
        return output

    def set_foreground_idle(self, idle):
        """由前台明确通知空闲；调度或提交慢不应被后台当成空闲。"""
        if self.forward_ready is not None and idle != self.foreground_idle:
            with self.forward_ready:
                self.foreground_idle = idle
                self.forward_ready.notify()

    def _stop(self):
        self.stopped.set()
        with self.snapshot_ready:
            self.snapshot_ready.notify_all()

    @property
    def jobs(self):
        return tuple(self.core.jobs)

    def _check_error(self):
        if self.error is not None:
            raise RuntimeError('Background KV backup failed') from self.error

    def _copy(self, blocks, slots, to_cpu):
        return self.transfer.copy(blocks, slots, to_cpu,
            producer_event=self.active_snapshot['event'], commit_lock=self.gate, cancelled=self.stopped)

    def updates(self, ids):
        """新请求立即登记空目录，故障时即便后台没处理过它也能正确全量重算。"""
        self._check_error()
        with self.gate:
            if self.frozen:
                return []
            updates = []
            for rid in self.foreground_requests:
                if rid in self.visible:
                    continue
                delta = dict(base_version=0, version=1, epoch=self.transfer.epoch,
                    signature=self.transfer.signature, remove=[], add=[], start_block=0,
                    end_block=0, unpublished_ready_blocks=0, initial=True)
                entry = {}
                apply_manifest_delta(entry, delta)
                self.visible[rid] = entry
                updates.append(dict(request_id=ids[rid], manifest_delta=delta))
            for rid in self.visible.keys()-self.foreground_requests.keys():
                del self.visible[rid]
                self.protected_steps.pop(rid,None)
            if updates:
                self.publish(updates, profiler=self.profiler)
        return []

    def take_recovery_plan(self, ids):
        return None  # 计划与对应目录由后台沿同一个有序通道发布。

    def note_completed(self, public_id):
        with self.gate:
            self.completed_ids.add(public_id)

    @profile_phase('backup_snapshot')
    def submit(self):
        """提交变更和有序的 running ID；未变化的请求、页表和保护引用继续使用。"""
        self._check_error()
        if self.frozen:
            return
        if self.released:
            self.poll()
        self.step += 1
        self.updates(self.ids)
        scheduler = self.transfer.scheduler
        append_only_tables = (getattr(self.transfer, 'append_only_tables', None)
                              if self.core.policy in PREFIX_BACKUP_POLICIES else None)
        states = self.request_states
        changes, leases = {}, []
        retired, new_blocks = [], []
        running = {r.request_id: r for r in scheduler.running}
        group_policy = self.core.queue_config is not None
        track_progress = self.core.policy != 'prefix-first' and not group_policy
        for rid in states.keys() - scheduler.requests.keys():
            lease = states.pop(rid).lease
            if lease is not None and lease.users:
                retired.append(lease)
            changes[rid] = None
        for rid, request in scheduler.requests.items():
            old = states.get(rid)
            same = old is not None and old.identity == id(request)
            previous = old.lease if old is not None else None
            pages = []
            native_pages = None
            stable_prefix = False
            if rid in running:
                available = min(request.num_computed_tokens // 16, (request.num_tokens - 1) // 16)
                if available:
                    if append_only_tables is None:
                        pages = scheduler.kv_cache_manager.get_blocks(rid).blocks[0][:available]
                    else:
                        native_pages = append_only_tables.get(rid, ())
                        stable_prefix = (same and previous is not None and previous.users
                            and previous.native_pages is native_pages and not previous.unhashed)
                        end = min(available, len(native_pages))
                        pages = (previous.pages if stable_prefix and end == len(previous.pages)
                                 else native_pages[:end])
            # 比较页表而非只比较长度，覆盖抢占后重分配及原地替换。
            # 列表相等走 C 层，只有新页表才遍历块并变更原生引用。
            lease = None
            if pages:
                if (same and previous is not None and previous.users and previous.pages == pages
                        and not any(pages[pos].block_hash is not None for pos in previous.unhashed)):
                    lease = previous
                else:
                    # 只有前台还持有旧页表时，才可追加；在途快照继续看到自己的版本。
                    append = (same and previous is not None and previous.users == 1
                              and not previous.unhashed and len(pages) > len(previous.pages)
                              and (stable_prefix or pages[:len(previous.pages)] == previous.pages))
                    start = len(previous.pages) if append else 0
                    pinned = previous.pinned if append else {}
                    immutable, unhashed = [], []
                    for pos in range(start,len(pages)):
                        block = pages[pos]
                        if block.is_null or block.block_hash is None:
                            immutable.append(None)
                            if not block.is_null:
                                unhashed.append(pos)
                            continue
                        immutable.append(block)
                        if block.block_id in pinned:
                            continue
                        pinned[block.block_id] = block
                        held = self.held_blocks.get(block.block_id)
                        if held is None:
                            self.held_blocks[block.block_id] = [block, 1]
                            new_blocks.append(block)
                        else:
                            held[1] += 1
                    self.profiler.add('snapshot_gpu_pages_scanned', len(pages)-start)
                    if append:
                        lease = previous
                        lease.pages = pages
                        lease.blocks += tuple(immutable)
                        lease.unhashed = unhashed
                        lease.native_pages = native_pages
                        self.profiler.add('snapshot_appended_leases', 1)
                    else:
                        lease = SimpleNamespace(pages=pages, blocks=tuple(immutable), native_pages=native_pages,
                            pinned=pinned, unhashed=unhashed, users=1)
            if previous is not None and previous.users and previous is not lease:
                retired.append(previous)
            if lease is not None:
                lease.users += 1  # 当前状态和在途快照分别拥有一个引用。
                leases.append(lease)
            if (same and lease is previous
                    and (old.num_tokens == request.num_tokens
                         and old.num_computed_tokens == request.num_computed_tokens
                         if track_progress else
                         min(len(old.block_hashes), (old.num_tokens - 1) // 16)
                         == min(len(request.block_hashes), (request.num_tokens - 1) // 16))
                    and (lease is None or old.gpu_blocks is lease.blocks)
                    and len(old.block_hashes) == len(request.block_hashes)):
                # Prefix 以完整页为输入。页表和可用 Hash 边界相同，逐 token 进度留在前台。
                continue
            state = SimpleNamespace(identity=id(request), lease=lease,
                request_id=rid, backup_identity=id(request),
                prompt_token_ids=(old.prompt_token_ids if same else tuple(request.prompt_token_ids))
                    if group_policy else (),
                block_hashes=(old.block_hashes if same and len(old.block_hashes) == len(request.block_hashes)
                    else tuple(request.block_hashes)),
                num_tokens=request.num_tokens, num_computed_tokens=request.num_computed_tokens,
                arrival_time=getattr(request, 'arrival_time', 0),
                gpu_blocks=lease.blocks if lease is not None else ())
            states[rid] = changes[rid] = state
        plan_inputs = None
        planned_step = self.group_plan_step
        if group_policy and running and (not planned_step or self.step - planned_step >= GROUP_PLAN_REFRESH_STEPS):
            # 只有刷新预测时才复制输出序列。页表和 READY 目录仍按每个 Step 推进。
            plan_inputs = [SimpleNamespace(request_id=rid, backup_identity=states[rid].backup_identity,
                prompt_token_ids=states[rid].prompt_token_ids, output_token_ids=tuple(request.output_token_ids))
                for rid, request in running.items()]
        if new_blocks:
            scheduler.kv_cache_manager.block_pool.touch(new_blocks)
            self.operations.append(['touch', [b.block_id for b in new_blocks]])
        self.released.extend(retired)
        event = self.transfer.torch.cuda.Event()
        event.record()  # 后台复制只等待本步产生的 KV。
        with self.snapshot_ready:
            if self.deferred_changes:
                changes = self.deferred_changes | changes
                self.deferred_changes.clear()
            try:
                old_snapshot = self.pending.get_nowait()
            except Empty:
                pass
            else:
                # 丢弃旧快照的执行机会，但保留它到当前状态之间完整的变更。
                changes = old_snapshot['changes'] | changes
                self.released.extend(old_snapshot['leases'])
                self.coalesced += 1
            self.pending.put_nowait(dict(step=self.step, changes=changes, leases=leases,
                running=tuple(running), plan_inputs=plan_inputs, event=event, preparing=False, cancelled=False))
            self.snapshot_ready.notify()

    @profile_phase('cancel_unsubmitted_snapshot')
    def cancel_unsubmitted(self):
        """撤回排队或等前向的快照。已开始读页和修改 CPU 目录的快照继续走原路径。"""
        with self.snapshot_ready:
            snapshots = []
            active = self.active_snapshot
            if active is not None and not active['preparing'] and not active['cancelled']:
                snapshots.append(active)
            try:
                snapshots.append(self.pending.get_nowait())
            except Empty:
                pass
            for snapshot in snapshots:
                snapshot['cancelled'] = True
                self.released.extend(snapshot['leases'])
                snapshot['leases'] = []
                # 保留请求增删等变化。下一轮重新读取现有 GPU 页，最新变化覆盖旧页表。
                self.deferred_changes.update(snapshot['changes'])
            if snapshots:
                self.cancelled_snapshots += len(snapshots)
                self.snapshot_ready.notify()

    def _prepare(self, snapshot):
        """后台只更新发生变化的请求，已有候选表直接沿用。"""
        from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
        requests = self.snapshot_scheduler.requests
        uses_prefix = self.core.policy in PREFIX_BACKUP_POLICIES
        for rid, state in snapshot['changes'].items():
            if state is None:
                requests.pop(rid, None)
                continue
            previous = requests.get(rid)
            same = previous is not None and previous.backup_identity == state.backup_identity
            request = SimpleNamespace(**vars(state))
            keys = previous.kv_backup_all_keys if same else ()
            if len(keys) > len(request.block_hashes):
                keys = ()
            keys += tuple(_key(make_block_hash_with_group_id(h, 0))
                          for h in request.block_hashes[len(keys):])
            request.kv_backup_all_keys = keys
            key_count = min(len(keys), (request.num_tokens - 1) // 16)
            request.kv_backup_keys = (previous.kv_backup_keys if same
                and len(previous.kv_backup_keys) == key_count else keys[:key_count])
            if same and previous.gpu_blocks is request.gpu_blocks:
                request.kv_backup_candidates = previous.kv_backup_candidates
            else:
                # 前缀策略只看位置和 Hash。只有后缀选块才用候选的尾端位置排名。
                start = 0
                rows = []
                blocks = request.gpu_blocks
                old_blocks = previous.gpu_blocks if uses_prefix and same else ()
                if old_blocks and blocks[:len(old_blocks)] == old_blocks:
                    start = len(old_blocks)
                    rows = list(previous.kv_backup_candidates)
                reused = len(rows)
                for position in range(start, len(blocks)):
                    block = blocks[position]
                    if block is None:
                        continue
                    key = _key(block.block_hash)
                    if key != request.kv_backup_keys[position]:
                        raise RuntimeError('Snapshot KV hash/position mismatch')
                    rows.append((rid, position, 0, key, block) if uses_prefix
                                else (position, key, block))
                if uses_prefix:
                    request.kv_backup_candidates = tuple(rows)
                else:
                    end = rows[-1][0] + 1 if rows else 0
                    request.kv_backup_candidates = tuple((rid, i, end, key, block) for i, key, block in rows)
                self.background_profile.add('backup_candidate_rows_built', len(rows)-reused)
            requests[rid] = request
            if rid not in self.core.published:
                # 前台已经发布空目录 v1，后台从同一版本继续。
                self.core.published[rid] = dict(request=request, keys=[], ready={},
                    start_block=0, end_block=0, unpublished_ready_blocks=0, version=1)
                self.core.versions[rid] = 1
        self.snapshot_scheduler.running = [requests[rid] for rid in snapshot['running']]
        self.core.step=snapshot['step']-1
        if self.core.queue_config is not None:
            plan_inputs = snapshot['plan_inputs']
            step = snapshot['step']
            if plan_inputs and (not self.group_plan_step or step - self.group_plan_step >= GROUP_PLAN_REFRESH_STEPS):
                self.group_plan_step = step
                self.snapshot_scheduler.group_plan_inputs = plan_inputs
            else:
                self.snapshot_scheduler.group_plan_inputs = None

    def _publish(self):
        updates = self.core.updates(self.ids)
        # 选块中途也会发布失效目录；此时新 Step 还没提交完，不能顺带推进计划。
        prepared = self.core.step<=self.processed_step
        plan = self.core.take_recovery_plan(self.ids) if prepared else None
        stats, profile = self.core.stats(), self.background_profile.snapshot()
        with self.gate:
            if self.stopped.is_set():
                return
            reverse_ids={self.ids[rid]:rid for rid in self.snapshot_scheduler.requests}
            updates = [u for u in updates if u['request_id'] not in self.completed_ids
                       and reverse_ids[u['request_id']] in self.visible]
            if updates or plan is not None:
                self.publish(updates, recovery_plan=plan, profiler=self.background_profile)
            if plan is not None:
                self.completed_recovery_plan=plan
            for update in updates:
                rid = reverse_ids[update['request_id']]
                if 'manifest_delta' in update:
                    apply_manifest_delta(self.visible[rid], update['manifest_delta'])
                else:
                    # legacy 模式保留旧接口；故障读取仍统一为位置目录。
                    value = update
                    self.visible[rid] = dict(value,
                        blocks_by_position={b['logical_block']: b for b in value['blocks']})
            self.last_stats, self.last_profile = stats, profile
            # 选中的 KV 完全没变时，不需要重复 D2H；这一版保护仍然已经完成。
            complete=(prepared and not self.core.jobs and (self.core.policy=='full'
                      or len(self.core.index.entries)==len(self.core.selected)))
            if complete:
                self.completed_step=max(self.completed_step,self.processed_step)
                for rid in self.snapshot_scheduler.requests:
                    if rid in self.visible and self.visible[rid]['blocks_by_position']:
                        self.protected_steps[rid]=self.processed_step
            self.progress = (self.completed_step, stats['ready_unique_bytes'], stats['completed_store_bytes'])
        if self.observe_publication is not None:
            self.observe_publication(self)

    def _run(self):
        device = self.transfer.views[0].device if self.transfer.views else None
        context = self.transfer.torch.cuda.device(device) if device is not None else nullcontext()
        try:
            with context:
                while not self.stopped.is_set():
                    if self.core.jobs and not self.core.jobs[0]['end'].query():
                        # 未完成时只查询 Event，不每毫秒重扫备份池做一次 retain。
                        self.stopped.wait(.001)
                        continue
                    before = tuple(self.core.jobs)
                    if before:
                        self.core.poll()
                        for job in before:
                            self.released.extend(job['leases'])
                    remaining = {id(j) for j in self.core.jobs}
                    finished = [j['snapshot_step'] for j in before if id(j) not in remaining]
                    if finished:
                        self.ready_step_candidate = max(self.ready_step_candidate, max(finished))
                        self._publish()
                    with self.snapshot_ready:
                        self.snapshot_ready.wait_for(
                            lambda: self.stopped.is_set() or not self.pending.empty(), timeout=.01)
                        if self.stopped.is_set() or self.pending.empty():
                            continue
                        snapshot = self.active_snapshot = self.pending.get_nowait()
                    before = {id(j) for j in self.core.jobs}
                    started=time.perf_counter()
                    try:
                        if self.forward_ready is not None:
                            with self.forward_ready, self.background_profile.stage('wait_for_model_submission'):
                                if (self.submitted_forward_step <= snapshot['step']
                                        and not self.foreground_idle
                                        and not self.stopped.is_set() and not snapshot['cancelled']):
                                    self.background_profile.add('forward_priority_waits', 1)
                                    self.forward_ready.wait_for(
                                        lambda: (self.stopped.is_set() or snapshot['cancelled']
                                                 or self.foreground_idle
                                                 or self.submitted_forward_step > snapshot['step']))
                        with self.snapshot_ready:
                            if self.stopped.is_set() or snapshot['cancelled']:
                                continue
                            # 与前台撤回互斥：从读页、修改目录开始就不能再提前放掉引用。
                            snapshot['preparing'] = True
                        with self.background_profile.stage('snapshot_prepare'):
                            self._prepare(snapshot)
                        self.core.submit()
                    finally:
                        new_jobs = [j for j in self.core.jobs if id(j) not in before]
                        for job in new_jobs:
                            job['leases'] = snapshot['leases']
                            job['snapshot_step'] = snapshot['step']
                            for key in job['keys']:
                                slot = self.core.index.entries[key][0]
                                self.key_steps[key,self.core.index.generations[slot]] = snapshot['step']
                        # 一份快照最多提交一批 DMA；该批完成前保留其页表引用。
                        with self.snapshot_ready:
                            if not new_jobs:
                                self.released.extend(snapshot['leases'])
                            self.active_snapshot = None
                        self.work_intervals.append((snapshot['step'],started,time.perf_counter()))
                    self.processed_step = snapshot['step']
                    self._publish()
        except CancelledError:
            if not self.stopped.is_set():
                self.error = CancelledError('Unexpected background cancellation')
        except BaseException as error:
            self.error = error

    @profile_phase('backup_poll')
    def poll(self, reclaim_idle=False, keep_running=False):
        """非阻塞归还页引用；分配失败时也放掉只有前台缓存持有的引用。"""
        retired = []
        while self.released:
            lease = self.released.popleft()
            lease.users -= 1
            if not lease.users:
                retired.append(lease)
        if reclaim_idle:
            for rid, state in self.request_states.items():
                lease = state.lease
                if lease is not None and lease.users == 1:
                    if keep_running:
                        request = self.foreground_requests.get(rid)
                        if request is not None and request.status.name == 'RUNNING':
                            # WAITING 分配失败时，正常 running 自己还持有这些页。
                            continue
                    # 后台没有待执行快照或 DMA 持有这份页表，允许原生 Scheduler 回收。
                    lease.users = 0
                    retired.append(lease)
        blocks = []
        for lease in retired:
            for block in lease.pinned.values():
                held = self.held_blocks[block.block_id]
                held[1] -= 1
                if not held[1]:
                    blocks.append(block)
                    del self.held_blocks[block.block_id]
        if blocks:
            self.transfer.scheduler.kv_cache_manager.block_pool.free_blocks(blocks)
            self.operations.append(['free', [b.block_id for b in blocks]])
        self._check_error()

    def take_operations(self):
        operations, self.operations = self.operations, []
        return operations

    def freeze(self, request_ids):
        """立即关闭发布和新 DMA，只取故障前已发布目录；不等待后台追平。"""
        self._stop()
        self._check_error()
        with self.gate:
            self.frozen = True
            requests = {}
            for rid in request_ids:
                entry = self.visible[rid]
                value = materialize_manifest(entry)
                refs = value['blocks']
                copied_step = max((self.key_steps.get((b['block_key'],b['generation']), 0)
                                   for b in refs), default=0)
                backed_step=self.protected_steps.get(rid,0) if refs else 0
                request = self.foreground_requests[rid]
                value.update(backup_snapshot_step=backed_step or None, recovery_target_step=self.step,
                    last_kv_copy_snapshot_step=copied_step or None,
                    backup_lag_steps=self.step-backed_step if backed_step else None,
                    source_computed_tokens=request.num_computed_tokens,
                    missing_computed_tokens=max(0, request.num_computed_tokens-len(refs)*16))
                requests[rid] = value
            directory = {str(b['cpu_slot']): {k:b[k] for k in ('cpu_slot','generation','block_key')}
                         for value in requests.values() for b in value['blocks']}
            return dict(requests=requests, signature=self.transfer.signature,
                recovery_plan=(dict(self.completed_recovery_plan,backup_step=self.completed_step)
                               if self.completed_recovery_plan is not None else None),
                epoch=self.transfer.epoch, slot_directory=directory,
                stats=self.stats(len(directory)))

    def stats(self, fault_unique=None):
        return dict(self.last_stats, background_backup=True, source_step=self.step,
            stats_scope='last_publication',background_work_inflight=self.active_snapshot is not None,
            processed_snapshot_step=self.processed_step, completed_backup_step=self.completed_step,
            last_d2h_source_step=self.ready_step_candidate,
            completed_backup_lag_steps=self.step-self.completed_step if self.completed_step else None,
            coalesced_snapshots=self.coalesced, cancelled_snapshots=self.cancelled_snapshots,
            background_profile=self.last_profile,
            selection_process=False,
            held_gpu_blocks=len(self.held_blocks),
            foreground_intervals=list(self.forward_intervals),background_intervals=list(self.work_intervals),
            fault_running_ready_unique_blocks=fault_unique,
            allocation_reclaim=dict(self.allocation_reclaim))

    def close(self):
        """退出才等待后台与 DMA 清理；冻结目录不会因此增加可用块。"""
        self._stop()
        self.thread.join()
        if self.model_executor is not None:
            self.model_executor.execute_model = self.original_execute_model
        if self.output_worker is not None:
            self.output_worker.sample_tokens = self.original_sample_tokens
        jobs = tuple(self.core.jobs)
        self.core.close()
        for job in jobs:
            self.released.extend(job['leases'])
        self.released.extend(s.lease for s in self.request_states.values()
            if s.lease is not None and s.lease.users)
        self.request_states.clear()
        while True:
            try:
                self.released.extend(self.pending.get_nowait()['leases'])
            except Empty:
                break
        self.poll()



def collect_actual_full(scheduler, ids, block_bytes):
    """在故障屏障读取真实GPU块表，按Hash去重；不依赖任何备份策略的READY量。"""
    unique, records = set(), []
    for request in scheduler.running:
        limit = min(request.num_computed_tokens // 16, (request.num_tokens - 1) // 16)
        blocks = scheduler.kv_cache_manager.get_blocks(request.request_id).blocks[0][:limit]
        if len(blocks) != limit or any(b is None or b.is_null or b.block_hash is None for b in blocks):
            raise RuntimeError('Full calibration encountered an unmaterialized complete KV block')
        unique.update(_key(b.block_hash) for b in blocks)
        records.append(dict(request_id=ids[request.request_id], computed_tokens=request.num_computed_tokens,
                            complete_blocks=len(blocks)))
    return dict(blocks=len(unique), block_bytes=block_bytes, requests=records)
