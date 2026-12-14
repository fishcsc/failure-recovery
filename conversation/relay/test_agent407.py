"""Offline integration tests. Disposable bare Git remote and a fake Codex queue."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from unittest.mock import patch
import agent407 as relay


class RelayTest(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.t=Path(td.name)
        self.addCleanup(os.chdir,Path.cwd())
        os.chdir(self.t)
        env=patch.dict(os.environ,{'GIT_CONFIG_NOSYSTEM':'1','GIT_CONFIG_GLOBAL':os.devnull,
            'GIT_AUTHOR_NAME':'test','GIT_COMMITTER_NAME':'test',
            'GIT_AUTHOR_EMAIL':'test@localhost','GIT_COMMITTER_EMAIL':'test@localhost'})
        env.start()
        self.addCleanup(env.stop)
        self.bare=self.t/'remote.git'
        self.work=self.t/'work'
        self.sender=self.t/'sender'
        self.thread=str(uuid.uuid4())
        relay.git('init','-q','--bare','-b','current',str(self.bare))
        relay.git('clone','-q',str(self.bare),str(self.sender))
        os.chdir(self.sender)
        Path('file').write_text('base')
        self.note('ping-1')
        relay.git('clone','-q',str(self.bare),str(self.work))
        os.chdir(self.work)
        Path('file').write_text('staged private changes')
        relay.git('add','file')
        Path('file').write_text('other uncommitted data')
        self.binary=self.t/'codex'
        self.binary.write_text("""#!/usr/bin/env python3
import sys,json
from pathlib import Path
if '--help' in sys.argv:
    print('--thread --message --resume')
else:
    with Path('queue-log').open('a') as f:
        f.write(json.dumps(sys.argv[1:])+chr(10))
    if Path('fail').exists():
        sys.exit(1)
""")
        self.binary.chmod(0o700)
        self.state=self.t/'delivered.json'
        for mocked in (patch.object(relay,'HOME',self.t),patch.object(relay,'verify_origin')):
            mocked.start()
            self.addCleanup(mocked.stop)

    def commit(self):
        relay.git('add','.')
        relay.git('commit','-qm','received')
        relay.git('push','-q','origin','HEAD:current')

    def note(self,name,kind='ping',**extras):
        prior=Path.cwd()
        os.chdir(self.sender)
        relay.git('fetch','-q','origin')
        if (self.sender/'.git/refs/heads/current').exists():
            relay.git('merge','-q','--ff-only','origin/current')
        msg=dict(version=1,id=name,kind=kind,expires='2099-01-01T00:00:00Z')
        msg.update(extras)
        p=Path(relay.INBOX)/(name+'.json')
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(msg))
        self.commit()
        os.chdir(prior)

    def poll(self):
        relay.process(str(self.binary),self.thread,self.state)

    def state_on_remote(self,name):
        return json.loads(relay.git('--git-dir='+str(self.bare),'show','current:'+relay.receipts(name)))['state']

    def calls(self):
        return [json.loads(line) for line in Path('queue-log').read_text().splitlines()]

    def test_transport(self):
        self.assertEqual(relay.check_cli(str(self.binary)),str(self.binary))
        old=relay.git('rev-parse','HEAD')
        self.poll()
        self.poll()
        self.assertEqual(self.state_on_remote('ping-1'),'queued')
        self.assertEqual(len(self.calls()),1)
        call=self.calls()[0]
        self.assertEqual(call[:4],['queue','--thread',self.thread,'--message'])
        self.assertEqual(call[-1],'--resume')
        self.assertNotIn(self.thread,call[4])
        relay.publish('ping-1','seen')
        self.assertEqual(self.state_on_remote('ping-1'),'seen')
        self.note('progress-2','progress')
        self.poll()
        relay.publish('progress-2','progress','3/12')
        self.assertEqual(self.state_on_remote('progress-2'),'progress')
        self.assertEqual(len(self.calls()),2)
        self.assertEqual(relay.git('show',':file'),'staged private changes')
        self.assertEqual(Path('file').read_text(),'other uncommitted data')
        self.assertEqual(relay.git('rev-parse','HEAD'),old)
        self.assertEqual(relay.git('--git-dir='+str(self.bare),'show','current:file'),'base')

    def test_retries(self):
        with patch.object(relay,'publish',side_effect=RuntimeError('offline')):
            with self.assertRaises(RuntimeError):
                self.poll()
        self.poll()
        self.assertEqual(len(self.calls()),1)
        self.assertEqual(self.state_on_remote('ping-1'),'queued')
        Path('fail').touch()
        self.note('failed-1')
        self.poll()
        self.poll()
        self.assertEqual(len(self.calls()),2)
        self.assertEqual(self.state_on_remote('failed-1'),'uncertain')

    def test_guards(self):
        self.note('invalid-1',command='invalid')
        self.note('invalid-2',kind='shell')
        self.note('old-1',expires='2001-01-01T00:00:00Z')
        self.note('wrong-1','review',task='../bad',blob='f'*40)
        doc='2026-12-14-codex-to-amax407-test.md'
        p=self.sender/'conversation/messages'/doc
        p.parent.mkdir(parents=True)
        p.write_text('RAW-NOTE-MUST-NOT-BE-A-PROMPT')
        oid=relay.git('hash-object',str(p))
        self.note('stale-1','review',task=doc,blob='f'*40)
        self.note('review-1','review',task=doc,blob=oid)
        self.poll()
        self.assertEqual(len(self.calls()),2)
        self.assertEqual(self.state_on_remote('stale-1'),'superseded')
        self.assertEqual(self.state_on_remote('old-1'),'expired')
        self.assertIn(doc,self.calls()[1][4])
        self.assertNotIn('RAW-NOTE',self.calls()[1][4])
        self.assertFalse(relay.ALLOWED.fullmatch('https://github.com/other/failure-recovery'))
        self.assertTrue(relay.ALLOWED.fullmatch('git@github.com:fishcsc/failure-recovery.git'))
        self.assertFalse(relay.ALLOWED.fullmatch('https://github.com/fishcsc/failure-recovery.git.invalid'))

    def test_public_report(self):
        self.poll()
        with self.assertRaises(ValueError):
            relay.publish('ping-1','done',None,'../secret')
        doc='2026-12-14-amax407-to-codex-check.md'
        with self.assertRaises(ValueError):
            relay.publish('ping-1','done',None,doc)
        p=self.sender/'conversation/messages'/doc
        p.parent.mkdir(parents=True)
        p.write_text('reviewed demonstration')
        self.note('ping-2')
        relay.publish('ping-1','done','1/1',doc)
        ref=json.loads(relay.git('--git-dir='+str(self.bare),'show','current:'+relay.receipts('ping-1')))
        self.assertEqual(ref['report'],dict(file=doc,blob=relay.git('hash-object',str(p))))
        self.assertNotIn('reviewed demonstration',json.dumps(ref))

    def test_lock(self):
        self.assertFalse(relay.alive())
        with relay.lease():
            self.assertTrue(relay.alive())
        self.assertFalse(relay.alive())
