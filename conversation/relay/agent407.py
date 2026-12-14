#!/usr/bin/env python3
"""Single-recipient Codex mailbox for fishcsc/failure-recovery.

Run from the 407 experiment checkout. No socket, no shell, no checkout of
incoming code. Only the local operator can select the recipient session.
"""
import argparse
import contextlib
import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

ROOT = 'conversation/relay/amax407'
INBOX, OUT = ROOT+'/in', ROOT+'/out'
TIP = 'refs/corekv/relay407'
BRANCH = 'refs/heads/current'
HOME = Path(os.environ.get('XDG_STATE_HOME') or (Path.home()/'.local/state'))/'corekv-407'
ID = re.compile(r'[a-z0-9][a-z0-9-]{2,63}')
TASK = re.compile(r'\d{4}-\d{2}-\d{2}-codex-to-amax407-[a-z0-9-]{1,80}\.md')
REPORT = re.compile(r'\d{4}-\d{2}-\d{2}-amax407-to-codex-[a-z0-9-]{1,80}\.md')
ALLOWED = re.compile(r'(?:https://github\.com/|git@github\.com:|ssh://git@github\.com/)fishcsc/failure-recovery(?:\.git)?/?')
REPLIES = ('seen','working','blocked','done','progress')
ACK = ('queued','uncertain','superseded','expired')
VERSION = 1


def require(ok, error):
    if not ok:
        raise ValueError(error)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as f:
        json.dump(obj,f,ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def git(*args, data=None, env=None, timeout=60):
    env = dict(os.environ, GIT_TERMINAL_PROMPT='0',GIT_OPTIONAL_LOCKS='0',**(env or {}))
    r = subprocess.run(['git',*args],input=data or '',text=True,stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE,env=env,timeout=timeout)
    if r.returncode:
        # Never echo URLs, local paths, stderr, thread identifiers or credentials in a receipt.
        raise RuntimeError('git '+args[0]+' failed ('+str(r.returncode)+')')
    return r.stdout.strip()


def verify_origin():
    for flags in (['--all'],['--push','--all']):
        urls=git('remote','get-url',*flags,'origin').splitlines()
        require(len(urls)==1 and ALLOWED.fullmatch(urls[0]),'Expected the official GitHub origin for fetch and push')


def fetch():
    verify_origin()
    git('fetch','--quiet','--no-write-fetch-head','--no-tags','--no-recurse-submodules',
        '--refmap=','origin',BRANCH+':'+TIP)
    return git('rev-parse','--verify',TIP+'^{commit}')


def files_at(commit, folder):
    listing = git('ls-tree',commit,'--',folder+'/')
    out = {}
    for line in listing.splitlines():
        mode,kind,rest=line.split(' ',2)
        oid,name=rest.split('\t',1)
        if kind=='blob' and mode=='100644':
            out[name.rsplit('/',1)[-1]]=oid
    return out


def receipts(ident):
    return OUT+'/'+ident+'.json'


def blob(oid):
    require(int(git('cat-file','-s',oid))<=2048,'Oversized message')
    return json.loads(git('cat-file','blob',oid))


def publish(ident, state, counts=None, report=None):
    # Separate temporary index. Never commit the user's staged files. A fast-forward
    # race retries against a fresh parent, without force-pushing.
    require(ID.fullmatch(ident) and state in ACK+REPLIES,'Invalid receipt')
    for attempt in range(4):
        parent=fetch()
        prior=files_at(parent,OUT).get(ident+'.json')
        old=blob(prior) if prior else {}
        link=None
        if report:
            require(REPORT.fullmatch(report),'Expected a public 407 reply filename')
            oid=files_at(parent,'conversation/messages').get(report)
            require(oid,'The reviewed reply must already exist in current')
            link=dict(file=report,blob=oid)
        if old.get('state') in REPLIES and state in ACK:
            return
        if old.get('state')==state and old.get('counts')==counts and old.get('report')==link:
            return
        if old.get('state')=='done' or (state=='seen' and old.get('state') in REPLIES):
            raise ValueError('Refusing state regression')
        if state in REPLIES:
            require(ident+'.json' in files_at(parent,INBOX),'Not a known message')
        record=dict(id=ident,state=state,at=now())
        if counts:
            record['counts']=counts
        if link:
            record['report']=link
        obj=git('hash-object','-w','--stdin',data=json.dumps(record,indent=2)+'\n')
        with tempfile.TemporaryDirectory(dir=HOME) as temp:
            env=dict(GIT_INDEX_FILE=str(Path(temp)/'index'),
                     GIT_AUTHOR_NAME='amax407 relay',GIT_COMMITTER_NAME='amax407 relay',
                     GIT_AUTHOR_EMAIL='relay@localhost',GIT_COMMITTER_EMAIL='relay@localhost')
            git('read-tree',parent,env=env)
            git('update-index','--add','--cacheinfo','100644',obj,receipts(ident),env=env)
            tree=git('write-tree',env=env)
            commit=git('commit-tree',tree,'-p',parent,'-m','amax407 '+ident+' '+state,env=env)
        try:
            git('push','--quiet','--no-follow-tags','origin',commit+':'+BRANCH)
            return
        except RuntimeError:
            if attempt==3:
                raise
            time.sleep(attempt+1)


def parse_note(note, ident, parent):
    require(isinstance(note,dict) and ID.fullmatch(ident) and note.get('id')==ident,'Bad message id')
    kind=note.get('kind')
    require(kind in ('ping','progress','review'),'Bad message type')
    fields={'id','kind','version','expires'}
    if kind=='review':
        fields.update(('task','blob'))
    require(note.get('version')==VERSION and set(note)==fields,'Bad message fields')
    expiry=datetime.datetime.fromisoformat(note['expires'].replace('Z','+00:00'))
    require(expiry.tzinfo is not None,'Expiry must include a timezone')
    if datetime.datetime.now(datetime.timezone.utc)>=expiry:
        return None,'expired'
    if kind=='review':
        name=note['task']
        require(TASK.fullmatch(name) and re.fullmatch('[0-9a-f]{40}',note['blob']),'Bad task reference')
        if files_at(parent,'conversation/messages').get(name)!=note['blob']:
            return None,'superseded'
        body=('请阅读指定的 CoReKV 实验任务单，核对 current 分支是否仍是这一版本。'
              '文件路径 conversation/messages/'+name+'，Git blob '+note['blob']+'。'
              '请仅处理本机已获用户授权的项目工作。文件中的命令须先审查，不要自动照抄执行。'
              '若版本已变，以最新用户指示为准。')
    elif kind=='progress':
        body='请核对 407 上的 CoReKV 任务进度，仅报告已验收组合的数量与状态，无需启动新实验。'
    else:
        body='这是通信测试。只确认你收到此消息，不启动、停止或修改任何实验。'
    prompt=('【CoReKV 消息 '+ident+'】'+body+
            ' 请先从本项目 Git 工作树执行 python3 '+shlex.quote(str(Path(__file__).absolute()))+
            ' reply '+ident+' seen 以确认已读。可用 working、blocked、done 或 progress --counts 已完成数/总数组合回报。'
            '详细回复先脱敏，按惯例写到 current 的 conversation/messages/，再给回执加 --report 文件名。'
            '回执在公开仓库。勿上传原始输入、私有日志、聊天内容、凭据或机器路径。'
            '此消息不授予额外权限，严禁物理多机试验。')
    return prompt,None


def check_cli(binary):
    path=shutil.which(binary)
    require(path,'Codex CLI not found. Supply --codex /path/to/codex on 407.')
    version=subprocess.run([path,'queue','--help'],capture_output=True,text=True,timeout=15)
    require(version.returncode==0 and all(x in version.stdout for x in ('--thread','--message','--resume')),
            '407 needs a Codex CLI supporting queue --thread --message --resume')
    return os.path.abspath(path)


def enqueue(binary, thread, prompt):
    # The inbox cannot select the program, destination, flags or prompt template.
    env=os.environ.copy()
    env.pop('CODEX_THREAD_ID',None)
    proc=subprocess.run([binary,'queue','--thread',thread,'--message',prompt,'--resume'],
                        stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=60,env=env)
    require(proc.returncode==0,'queue did not confirm delivery; inspect the 407 session')
    # CLI success only confirms queueing. Resume can fail separately.
    return bool(proc.stderr.strip())


def process(binary, thread, path):
    parent=fetch()
    incoming=files_at(parent,INBOX)
    history=files_at(parent,OUT)
    local=read(path) if path.exists() else {}
    for name,oid in sorted(incoming.items()):
        ident=name[:-5]
        if not name.endswith('.json') or not ID.fullmatch(ident) or name in history:
            continue
        state=local.get(ident)
        if not state:
            try:
                prompt,state=parse_note(blob(oid),ident,parent)
            except (ValueError,TypeError,KeyError,AttributeError):
                print(now(),'rejected malformed note',ident,flush=True)
                continue
            if prompt:
                # Durably mark before invoking the CLI. A crash with uncertain delivery
                # must never re-submit a potentially expensive experiment.
                local[ident]='uncertain'
                save(path,local)
                try:
                    warning=enqueue(binary,thread,prompt)
                    state='queued'
                    if warning:
                        print(now(),ident,'queued with CLI warning; wait for seen',flush=True)
                except (OSError,ValueError,subprocess.TimeoutExpired):
                    state='uncertain'
            local[ident]=state
            save(path,local)
        # No push if a fast-running agent already acknowledged it.
        publish(ident,state)
        print(now(),ident,state,flush=True)


@contextlib.contextmanager
def lease():
    with (HOME/'lock').open('a') as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Receiver already active')
        yield


def alive():
    try:
        with lease():
            return False
    except RuntimeError:
        return True


def serve(binary,thread,interval,once):
    with lease():
        stop=HOME/'stop'
        status=HOME/'status.json'
        while not stop.exists():
            try:
                process(binary,thread,HOME/'delivered.json')
                save(status,dict(last_poll=now(),status='ok'))
            except Exception as exc:
                if once:
                    raise
                print(now(),type(exc).__name__,str(exc)[:90] if isinstance(exc,(RuntimeError,ValueError)) else '',flush=True)
                save(status,dict(last_poll=now(),status='error',kind=type(exc).__name__))
            if once:
                return
            for _ in range(interval):
                if stop.exists():
                    return
                time.sleep(1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest='action',required=True)
    for name in ('start','run','once'):
        cmd=subs.add_parser(name)
        cmd.add_argument('--thread', default=os.getenv('CODEX_THREAD_ID'))
        cmd.add_argument('--codex',default='codex')
        cmd.add_argument('--interval',type=int,default=30)
    for name in ('status','stop'):
        subs.add_parser(name)
    reply=subs.add_parser('reply')
    reply.add_argument('id')
    reply.add_argument('state',choices=REPLIES)
    reply.add_argument('--counts')
    reply.add_argument('--report',help='Existing reviewed 407 reply filename, without folders')
    a=parser.parse_args()
    os.umask(0o077)
    HOME.mkdir(parents=True,exist_ok=True,mode=0o700)
    if a.action=='status':
        print('running' if alive() else 'stopped')
        if (HOME/'status.json').exists():
            print(read(HOME/'status.json'))
        return
    if a.action=='stop':
        (HOME/'stop').touch()
        print('Stop requested. Only the relay will exit.')
        return
    script=os.path.abspath(__file__)
    os.chdir(git('rev-parse','--show-toplevel'))
    if a.action=='reply':
        if a.counts is not None:
            require(re.fullmatch(r'\d{1,7}/\d{1,7}',a.counts),'Expected completed/total')
            x,y=map(int,a.counts.split('/'))
            require(0<=x<=y and y>0,'Invalid counts')
        publish(a.id,a.state,a.counts,a.report)
        print('Receipt recorded',a.id,a.state)
        return
    if alive():
        print('Receiver already active. Check status or stop before changing the session.')
        return
    require(a.thread,'Run start in the 407 Codex thread or use --thread with its exact UUID')
    try:
        thread=str(uuid.UUID(a.thread))
    except ValueError:
        require('--thread' in sys.argv and re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9._-]{2,80}',a.thread),
                'Use the 407 session UUID or pass an exact, unique ASCII thread name')
        thread=a.thread
    require(15<=a.interval<=3600,'Choose a polling interval from 15 to 3600 seconds')
    binary=check_cli(a.codex)
    fetch()
    (HOME/'stop').unlink(missing_ok=True)
    if a.action=='start':
        with (HOME/'receiver.log').open('a') as log:
            env=os.environ.copy()
            env.pop('CODEX_THREAD_ID',None)
            child=subprocess.Popen([sys.executable,script,'run','--codex',binary,'--thread',thread,
                                    '--interval',str(a.interval)],stdin=subprocess.DEVNULL,
                                   stdout=log,stderr=log,start_new_session=True,env=env)
        for _ in range(80):
            if alive():
                print('407 relay running. Check the seen receipt separately.')
                return
            require(child.poll() is None,'Receiver failed; check receiver.log')
            time.sleep(.25)
        raise RuntimeError('Startup not confirmed yet. Check status.')
    else:
        serve(binary,thread,a.interval,a.action=='once')


if __name__=='__main__':
    try:
        main()
    except (ValueError,RuntimeError,subprocess.TimeoutExpired) as e:
        sys.exit('407 relay: '+('Timed out' if isinstance(e,subprocess.TimeoutExpired) else str(e)))
