import asyncio
import base64
from collections import deque
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, Mock
from unittest.mock import patch
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from google.genai import types as gt
from pddbot.checkpoint import StateStore, StateError
from pddbot.github_state import GitHubState
from pddbot.ai import State, UserError
from pddbot.openrouter import OpenRouterEngine
from pddbot.rules import Rules
from pddbot.runtime import Runtime, Job
from pddbot.voice import WhisperTranscriber
from test_bot import FakeBot, FakeEngine, message, OWNER

KEY = base64.urlsafe_b64encode(bytes(range(32))).decode()


class Response:
    def __init__(self, status=200, data=None, binary=b''):
        self.status, self.data, self.binary = status, data, binary
        self.content = self
    async def __aenter__(self): return self
    async def __aexit__(self, *args): pass
    async def json(self): return self.data
    async def iter_chunked(self, size):
        for start in range(0, len(self.binary), size): yield self.binary[start:start+size]


class Session:
    def __init__(self, responses):
        self.responses, self.requests = deque(responses), []
    def request(self, method, url, **kwargs):
        self.requests.append((method, url, kwargs))
        return self.responses.popleft()
    def get(self, url, **kwargs): return self.request('GET', url, **kwargs)
    def post(self, url, **kwargs): return self.request('POST', url, **kwargs)
    def delete(self, url, **kwargs): return self.request('DELETE', url, **kwargs)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary.name) / 'state.enc'
        self.store = StateStore(self.path, KEY, OWNER)
    def tearDown(self): self.temporary.cleanup()
    def test_encrypted_roundtrip_and_unchanged_snapshot(self):
        data = {'history': [{'role': 'user', 'text': 'PRIVATE QUESTION'}]}
        self.store.save(data)
        binary = self.path.read_bytes()
        self.assertNotIn(b'PRIVATE QUESTION', binary)
        self.assertEqual(data, StateStore(self.path, KEY, OWNER).load())
        self.store.save(data)
        self.assertEqual(binary, self.path.read_bytes())
    def test_wrong_owner_key_and_corruption_fail_closed(self):
        self.store.save({'history': []}); before = self.path.read_bytes()
        for key, owner in [(KEY, OWNER+1), (base64.urlsafe_b64encode(b'x'*32).decode(), OWNER)]:
            with self.assertRaises(StateError): StateStore(self.path, key, owner).load()
        damaged=bytearray(before); damaged[-1]^=1
        with self.assertRaises(StateError): self.store.decode(bytes(damaged))
        self.assertEqual(before,self.path.read_bytes())
    def test_restore_preserves_revision_order(self):
        self.store.save({'x':1})
        another=StateStore(self.path,KEY,OWNER);another.load();another.save({'x':2})
        self.assertEqual(2,another.decode(self.path.read_bytes())['sequence'])


class ParentContextTests(unittest.TestCase):
    def test_stop_and_uturn_subpoints_keep_distinct_parent_context(self):
        rules=Rules(Path(__file__).resolve().parents[1]/'pdd_rb.txt')
        self.assertIn('разворот', ' '.join(rules.parent_context(rules.by_key['pdd:72.1'])).lower())
        self.assertIn('остановка', ' '.join(rules.parent_context(rules.by_key['pdd:143.3'])).lower())


class RuntimePersistenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_restore_history_buttons_and_media_references_without_bytes(self):
        bot, engine=FakeBot(),FakeEngine();r=Runtime(bot,engine,OWNER)
        r.state.history=[gt.Content(role='user',parts=[gt.Part.from_text(text='Почему?')])]
        r.state.images=[(b'RAW_IMAGE_SECRET','image/jpeg')]
        r.state.image_refs=[{'file_id':'photo','file_size':20}]
        r.state.image_time=time.monotonic();r.state.image_updated_at=time.time()
        r.last_inline=765
        data=r.snapshot()
        self.assertNotIn('RAW_IMAGE_SECRET',json.dumps(data))
        restored=Runtime(bot,engine,OWNER);restored.restore(data)
        self.assertEqual(765,restored.last_inline)
        self.assertEqual([],restored.state.images)
        self.assertEqual('photo',restored.state.image_refs[0]['file_id'])
        self.assertEqual('Почему?',restored.state.history[0].parts[0].text)
        await r.close();await restored.close()
    async def test_interrupted_job_is_restored(self):
        bot, engine=FakeBot(),FakeEngine();engine.delay=10
        r=Runtime(bot,engine,OWNER)
        await r.handle_message(message(text='вопрос'))
        await engine.started.wait()
        data=r.snapshot();await r.close()
        second=FakeEngine();restored=Runtime(bot,second,OWNER);restored.restore(data)
        restored.start_pending();await asyncio.wait_for(restored.queue.join(),2)
        self.assertEqual('вопрос',second.calls[0][1])
        await restored.close()
    async def test_local_voice_does_not_upload_audio(self):
        bot,engine=FakeBot(),FakeEngine();engine.provider='openrouter';bot.download_data=b'OggSsynthetic'
        transcriber=NS(transcribe=AsyncMock(return_value='Можно ли остановиться после перехода?'))
        r=Runtime(bot,engine,OWNER,transcriber=transcriber)
        from aiogram import types
        await r.handle_message(message(voice=types.Voice(file_id='v',file_unique_id='v',duration=10)))
        await asyncio.wait_for(r.queue.join(),2)
        self.assertIsNone(engine.calls[0][2]['media'])
        self.assertIn('Можно ли остановиться',engine.calls[0][1])
        await r.close()
    async def test_persistence_failure_stops_instead_of_silent_loss(self):
        def fail(data):raise OSError('disk full')
        r=Runtime(FakeBot(),FakeEngine(),OWNER,on_change=fail)
        r.changed();self.assertTrue(r.failed.is_set());await r.close()


class OpenRouterTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):cls.rules=Rules(Path(__file__).resolve().parents[1]/'pdd_rb.txt')
    def engine(self, responses, fallback=None):
        session=Session(responses)
        return OpenRouterEngine('test-key', 'nvidia/nemotron-3.5-super-vl:free', self.rules,
                                fallback=fallback,session=session),session
    async def test_paid_models_rejected(self):
        with self.assertRaises(ValueError):OpenRouterEngine('key','paid/model',self.rules)
    async def test_invalid_early_answer_gets_final_schema_without_tools(self):
        rule=self.rules.by_key['pdd:143.3']
        answer={'answer':'Запрещено','explanation':'10 метров меньше 15.','citations':[
                {'section':'pdd','point':'143.3','quote':rule.text}]}
        engine,session=self.engine([
            Response(data={'choices':[{'message':{'content':'Типичные ошибки: обычный текст'}}],'usage':{'cost':0}}),
            Response(data={'choices':[{'message':{'content':json.dumps(answer)}}],'usage':{'cost':0}})])
        state=State(history=[gt.Content(role='model',parts=[gt.Part.from_text(text=json.dumps(answer))])])
        await engine.answer(state,'Какие возможны ошибки в предыдущей задаче?',contextual=True)
        self.assertNotIn('response_format',session.requests[0][2]['json'])
        self.assertEqual('json_schema',session.requests[1][2]['json']['response_format']['type'])
        self.assertNotIn('tools',session.requests[1][2]['json'])
    async def test_free_routing_and_tool_call_roundtrip(self):
        rule=self.rules.by_key['pdd:143.3']
        answer={'answer':'Запрещено','explanation':'10 метров меньше 15.','citations':[
                {'section':'pdd','point':'143.3','quote':rule.text}]}
        engine,session=self.engine([
            Response(data={'choices':[{'message':{'tool_calls':[{'id':'call_1','function':{
                'name':'get_pdd_point','arguments':'{"point_number":"143.3"}'}}]}}],'usage':{'cost':0}}),
            Response(data={'choices':[{'message':{'content':json.dumps(answer)}}],'usage':{'cost':0}})])
        result=await engine.answer(State(),'Остановка в 10 м после перехода?')
        self.assertIn('<b>Ответ</b>\nЗапрещено',result)
        self.assertEqual(2,len(session.requests))
        payload=session.requests[1][2]['json']
        self.assertEqual({'prompt':0,'completion':0,'request':0},payload['provider']['max_price'])
        self.assertTrue(payload['reasoning']['enabled'])
        self.assertNotIn('response_format',session.requests[0][2]['json'])
        self.assertNotIn('response_format',payload)
        tool=next(m for m in payload['messages'] if m['role']=='tool')
        self.assertEqual('call_1',tool['tool_call_id'])
    async def test_quota_switches_to_free_fallback_only(self):
        engine,session=self.engine([Response(429,{'error':{'code':429}}),Response(data={
            'choices':[{'message':{'content':'{}'}}],'usage':{'cost':0}})],fallback=['google/gemma-4-31b-it:free'])
        await engine.generate([gt.Content(role='user',parts=[gt.Part.from_text(text='x')])],final=True)
        self.assertEqual(2,len(session.requests))
        self.assertTrue(all(r[2]['json']['model'].endswith(':free') for r in session.requests))
        self.assertEqual('json_object',session.requests[1][2]['json']['response_format']['type'])
    async def test_nonzero_cost_disables_future_requests(self):
        engine,_=self.engine([Response(data={'usage':{'cost':0.01}})])
        with self.assertRaises(UserError):await engine.generate([])
        self.assertFalse(engine.enabled)
    async def test_raw_audio_rejected_before_http(self):
        engine,session=self.engine([])
        with self.assertRaises(UserError):await engine.generate([gt.Content(role='user',parts=[
            gt.Part.from_bytes(data=b'OggSvoice',mime_type='audio/ogg')])])
        self.assertEqual([],session.requests)
    async def test_preflight_rejects_nonzero_catalog_price(self):
        engine,_=self.engine([Response(data={'data':[{'id':'nvidia/nemotron-3.5-super-vl:free',
            'pricing':{'prompt':'0.01','completion':'0'},'architecture':{'input_modalities':['text','image']}}]})])
        with self.assertRaises(UserError):await engine.preflight()


class ReleaseStateTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.path=Path(self.temporary.name)/'state.enc'
        self.store=StateStore(self.path,KEY,OWNER);self.store.save({'history':[]})
    async def asyncTearDown(self):self.temporary.cleanup()
    async def test_upload_failure_never_deletes_previous_snapshot(self):
        old={'id':1,'name':'state-00000000000000000001-aaaaaaaaaaaa.enc','size':100}
        session=Session([Response(data={'id':1,'assets':[old]}),Response(500,{})])
        remote=GitHubState('owner/repo','token',self.store,session)
        with self.assertRaises(StateError):await remote.publish()
        self.assertFalse(any(r[0]=='DELETE' for r in session.requests))
    async def test_publish_keeps_previous_generations(self):
        assets=[{'id':i,'name':f'state-{i:020d}-aaaaaaaaaaaa.enc','size':100} for i in range(1,5)]
        self.store.sequence=4;self.store.save({'history':[1]})
        session=Session([Response(data={'id':7,'assets':assets}),Response(201,{'size':len(self.path.read_bytes())}),
                         Response(204),Response(204)])
        remote=GitHubState('owner/repo','token',self.store,session);await remote.publish()
        self.assertEqual(['GET','POST','DELETE','DELETE'],[r[0] for r in session.requests])
        self.assertEqual(['/2','/1'],[r[1][-2:] for r in session.requests if r[0]=='DELETE'])
    async def test_restore_authenticates_before_writing(self):
        before=self.path.read_bytes()
        asset={'id':1,'name':'state-00000000000000000005-aaaaaaaaaaaa.enc','size':4}
        session=Session([Response(data={'assets':[asset]}),Response(binary=b'bad!')])
        with self.assertRaises(StateError):await GitHubState('owner/repo','token',self.store,session).restore()
        self.assertEqual(before,self.path.read_bytes())
    async def test_download_handles_multiple_chunks(self):
        self.store.save({'text':'x'*90000});encrypted=self.path.read_bytes();self.path.unlink()
        asset={'id':1,'name':'state-00000000000000000002-aaaaaaaaaaaa.enc','size':len(encrypted)}
        session=Session([Response(data={'assets':[asset]}),Response(binary=encrypted)])
        await GitHubState('owner/repo','token',self.store,session).restore()
        self.assertEqual(encrypted,self.path.read_bytes())
    async def test_dispatch_uses_new_workflow_run(self):
        session=Session([Response(204)])
        await GitHubState('owner/repo','token',self.store,session).next_shift('pddbot.yml','main')
        self.assertTrue(session.requests[0][1].endswith('/pddbot.yml/dispatches'))


class VoiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_model_receives_in_memory_audio_and_returns_text(self):
        def factory(*args,**kwargs):
            def transcribe(stream,**options):
                self.assertEqual(b'OggSsynthetic',stream.read())
                return iter([NS(text=' Вопрос по ПДД ')]),NS()
            return NS(transcribe=transcribe)
        transcriber=WhisperTranscriber(model_factory=factory)
        self.assertEqual('Вопрос по ПДД',await transcriber.transcribe(b'OggSsynthetic'))


class SupervisorTests(unittest.IsolatedAsyncioTestCase):
    async def test_corrupt_checkpoint_releases_startup_resources_before_polling(self):
        from pddbot import app
        engine = NS(close=AsyncMock())
        bot = NS(session=NS(close=AsyncMock()))
        lock = NS(close=Mock())
        config = {'TG_TOKEN': 'test', 'GEMINI_API_KEY': 'test', 'GEMINI_MODEL': 'test',
                  'ENABLE_AI_REQUESTS': False, 'STATE_KEY': KEY, 'STATE_FILE': Path('unused'),
                  'ALLOWED_USER_ID': OWNER}
        store = NS(load=Mock(side_effect=StateError('bad')))
        with patch.object(app, 'InstanceLock', return_value=lock), patch.object(app, 'Bot', return_value=bot), \
             patch.object(app, 'telegram_session'), patch.object(app, 'Engine', return_value=engine), \
             patch.object(app, 'StateStore', return_value=store):
            with self.assertRaises(StateError):
                await app.serve(config, None)
        engine.close.assert_awaited_once()
        bot.session.close.assert_awaited_once()
        lock.close.assert_called_once()

    async def test_real_child_process_restarts_after_failure_without_github_token(self):
        import importlib.util
        script=Path(__file__).resolve().parents[1]/'tools/github_shift.py'
        spec=importlib.util.spec_from_file_location('pilot_shift_test',script)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'bot.py').write_text("import os,sys\nfrom pathlib import Path\n"
                "assert 'GITHUB_TOKEN' not in os.environ\n"
                "p=Path('starts.txt'); n=int(p.read_text())+1 if p.exists() else 1\n"
                "p.write_text(str(n))\nsys.exit(1 if n==1 else 0)\n",encoding='utf-8')
            config={'TG_TOKEN':'test-token','OPENROUTER_API_KEY':'test-key','STATE_KEY':KEY,
                    'STATE_FILE':root/'state.enc','ALLOWED_USER_ID':OWNER,'MAX_RUN_SECONDS':60}
            remote=NS(restore=AsyncMock(),publish=AsyncMock(),next_shift=AsyncMock(),close=AsyncMock())
            with patch.object(module,'ROOT',root),patch.object(module,'settings',return_value=config), \
                 patch.object(module,'GitHubState',return_value=remote), \
                 patch.dict('os.environ',{'GITHUB_REPOSITORY':'owner/repo','GITHUB_TOKEN':'not-a-real-token'}):
                code=await asyncio.wait_for(module.run(),20)
            self.assertEqual(0,code)
            self.assertEqual('2',(root/'starts.txt').read_text())
            remote.next_shift.assert_awaited_once()


if __name__=='__main__':unittest.main()
