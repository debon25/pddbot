import asyncio
from datetime import datetime, timezone
from html.parser import HTMLParser
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch
from aiogram import types
from google.genai import types as gt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pddbot.rules import Rules, RulesUnavailable, normalize
from pddbot.ai import Engine, State, UserError
from pddbot.app import InstanceLock, SecretFormatter
from pddbot.formatting import html_chunks, utf16len
from pddbot.runtime import Runtime, dispatcher, Job, NEW, RANDOM, TOPICS

OWNER = 12345


class FakeBot:
    def __init__(self):
        self.sent, self.downloads = [], []
        self.download_data = b'\xff\xd8\xffimage'
        self.next_id = 5000
    async def send_message(self, **kwargs):
        self.sent.append(kwargs)
        self.next_id += 1
        return NS(message_id=self.next_id)
    async def edit_message_reply_markup(self, **kwargs):
        return True
    async def download(self, media, destination):
        self.downloads.append(media.file_id)
        destination.write(self.download_data)
    async def __call__(self, method, **kwargs):
        return True


class FakeEngine:
    def __init__(self):
        self.calls = []
        self.active, self.maximum = 0, 0
        self.delay, self.failure = 0, None
        self.started = asyncio.Event()
    async def answer(self, state, prompt, **kwargs):
        self.active += 1
        self.maximum = max(self.maximum, self.active)
        self.calls.append((state, prompt, kwargs))
        self.started.set()
        try:
            await asyncio.sleep(self.delay)
            if self.failure:
                raise self.failure
            state.history.append(prompt)
            return '<b>Ответ:</b> <tg-spoiler>Проверочный ответ</tg-spoiler>'
        finally:
            self.active -= 1


def message(mid=1, uid=OWNER, **kwargs):
    return types.Message(message_id=mid, date=datetime.now(timezone.utc),
        chat=types.Chat(id=uid, type='private'), from_user=types.User(id=uid, is_bot=False, first_name='Test'), **kwargs)


def callback(bot, code, mid):
    return types.CallbackQuery(id='cb'+uuid.uuid4().hex, from_user=types.User(id=OWNER, is_bot=False, first_name='Test'),
        chat_instance='test', data=code, message=message(mid=mid)).as_(bot)


class RulesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = Rules(ROOT / 'pdd_rb.txt')
    def test_complete_143_without_next_point(self):
        text = self.rules.point('143')
        for i in range(1, 18):
            self.assertIn(f'143.{i}.', text)
        self.assertEqual(18, len(self.rules.point_records('143')))
        self.assertNotIn('144.', text)
    def test_subpoint_does_not_match_similar_numbers(self):
        text = self.rules.point('143.1')
        self.assertIn('143.1.', text)
        self.assertNotIn('143.10.', text)
        self.assertNotIn('143.14.', text)
    def test_sections_do_not_mix(self):
        pdd, decree, signs = [self.rules.point('2', section) for section in ['pdd', 'decree', 'appendix_2']]
        self.assertIn('термины', pdd)
        self.assertIn('Установить', decree)
        self.assertIn('Знаки подразделяются', signs)
        self.assertNotIn('Установить', pdd)
    def test_superscripts_are_unambiguous(self):
        self.assertIn('велосипедный переезд', self.rules.point('2.6¹'))
        self.assertIn('стоянка транспортного средства', self.rules.point('2.61'))
        self.assertNotIn('велосипедный переезд', self.rules.point('2.61'))
        for key in ['pdd:57^1', 'pdd:148^1', 'pdd:156^1', 'pdd:156^2', 'pdd:207^1', 'appendix_4:47^1']:
            self.assertIn(key, self.rules.by_key)
    def test_missing_database_fails_closed(self):
        with self.assertRaises(RulesUnavailable):
            Rules(ROOT / 'missing-database.txt')
    def test_reference_is_not_definition(self):
        self.assertEqual('', self.rules.point('999'))
        self.assertEqual('143.17', self.rules.point_records('143.17')[0].number)
    def test_regression_tasks_match_local_rules(self):
        tasks = json.loads((ROOT / 'tests' / 'reference_cases.json').read_text(encoding='utf-8'))
        for case in tasks:
            with self.subTest(case=case['id']):
                self.assertIn(normalize(case['quote']), normalize(self.rules.point(case['point'], case['section'])))


class MarkupTests(unittest.TestCase):
    def test_long_spoiler_and_emoji_remain_hidden_in_all_chunks(self):
        class Check(HTMLParser):
            def __init__(self):
                super().__init__(); self.stack=[]; self.hidden=[]; self.size=0
            def handle_starttag(self,t,a): self.stack.append(t)
            def handle_endtag(self,t):
                self_outer.assertEqual(self.stack.pop(),t)
            def handle_data(self,s):
                self.size+=utf16len(s)
                if 'СЕКРЕТ' in s: self.hidden.append('tg-spoiler' in self.stack)
        self_outer=self
        chunks=html_chunks('<b>Заголовок</b><tg-spoiler>'+('СЕКРЕТ 😀 & < > ' * 1100).replace('&','&amp;').replace('<','&lt;').replace('>','&gt;')+'</tg-spoiler>')
        self.assertGreater(len(chunks),3)
        for chunk in chunks:
            check=Check();check.feed(chunk)
            self.assertFalse(check.stack)
            self.assertLessEqual(check.size,3800)
            self.assertTrue(all(check.hidden))
    def test_unclosed_spoiler_closed_safely(self):
        self.assertEqual(['<tg-spoiler>скрыто</tg-spoiler>'],html_chunks('<tg-spoiler>скрыто'))
    def test_instance_lock_rejects_second_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'lock'
            lock=InstanceLock(path)
            script='from pathlib import Path;from pddbot.app import InstanceLock;InstanceLock(Path('+repr(str(path))+'))'
            process=subprocess.run([sys.executable,'-c',script],cwd=ROOT,capture_output=True)
            self.assertNotEqual(0,process.returncode)
            lock.close()
            lock=InstanceLock(path);lock.close()
    def test_secret_formatter(self):
        import logging
        key='fake-secret-value-12345'
        record=logging.LogRecord('test',logging.WARNING,'',1,'value=%s',(key,),None)
        self.assertNotIn(key,SecretFormatter([key]).format(record))


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.bot, self.engine = FakeBot(), FakeEngine()
        self.runtime=Runtime(self.bot,self.engine,OWNER,album_delay=0.02)
    async def asyncTearDown(self):
        await self.runtime.close()
    async def drain(self):
        await asyncio.wait_for(self.runtime.queue.join(),2)
    async def test_text_and_followup_keep_same_state(self):
        await self.runtime.handle_message(message(text='Первый вопрос'))
        await self.runtime.handle_message(message(mid=2,text='Почему?'))
        await self.drain()
        self.assertEqual(2,len(self.engine.calls))
        self.assertIs(self.engine.calls[0][0],self.engine.calls[1][0])
    async def test_document_uses_original_message_and_actual_mime_once(self):
        self.bot.download_data=b'\x89PNG\r\n\x1a\nimage'
        await self.runtime.handle_message(message(document=types.Document(file_id='doc',file_unique_id='u',mime_type='image/png',file_size=20),caption='Вопрос'))
        await self.drain()
        self.assertEqual(['doc'],self.bot.downloads)
        self.assertEqual('image/png',self.engine.calls[0][2]['media'][0][1])
        self.assertEqual(OWNER,self.bot.sent[0]['chat_id'])
    async def test_photo_starts_new_state(self):
        await self.runtime.handle_message(message(text='старый'));await self.drain()
        old=self.runtime.state
        await self.runtime.handle_message(message(mid=2,photo=[types.PhotoSize(file_id='photo',file_unique_id='u',width=200,height=200)]))
        await self.drain()
        self.assertIsNot(old,self.runtime.state)
    async def test_album_keeps_order_and_combines_documents(self):
        for mid in [2,1]:
            await self.runtime.handle_message(message(mid=mid,media_group_id='album',document=types.Document(file_id=str(mid),file_unique_id=str(mid),mime_type='image/jpeg')))
        await self.runtime.handle_message(message(mid=3,text='Уточнение'))
        await self.drain()
        self.assertEqual(['1','2'],self.bot.downloads)
        self.assertEqual(2,len(self.engine.calls))
        self.assertEqual(2,len(self.engine.calls[0][2]['media']))
    async def test_voice(self):
        self.bot.download_data=b'OggSvoice'
        await self.runtime.handle_message(message(voice=types.Voice(file_id='voice',file_unique_id='v',duration=20)))
        await self.drain()
        self.assertEqual('audio/ogg',self.engine.calls[0][2]['media'][0][1])
    async def test_voice_limit_and_bad_image_do_not_call_api(self):
        await self.runtime.handle_message(message(voice=types.Voice(file_id='voice',file_unique_id='v',duration=121)))
        await self.drain()
        self.bot.download_data=b'not an image'
        await self.runtime.handle_message(message(mid=2,document=types.Document(file_id='doc',file_unique_id='u',mime_type='image/png')))
        await self.drain()
        self.assertEqual([],self.engine.calls)
    async def test_new_random_and_topics(self):
        await self.runtime.handle_message(message(text=RANDOM));await self.drain()
        self.assertIn('учебный',self.engine.calls[-1][1])
        await self.runtime.handle_message(message(mid=2,text=TOPICS))
        await self.runtime.handle_callback(callback(self.bot,'topic_parking',10));await self.drain()
        self.assertIn('Остановка и стоянка',self.engine.calls[-1][1])
        await self.runtime.handle_message(message(mid=3,text=NEW))
        self.assertEqual([],self.runtime.state.history)
    async def test_similar_recheck_and_stale_buttons(self):
        await self.runtime.handle_message(message(text='вопрос'));await self.drain()
        for code in ['qs_similar','qs_recheck']:
            await self.runtime.handle_callback(callback(self.bot,code,self.runtime.last_inline));await self.drain()
        self.assertTrue(self.engine.calls[-1][2]['recheck'])
        count=len(self.engine.calls)
        await self.runtime.handle_callback(callback(self.bot,'qs_simple',1));await self.drain()
        self.assertEqual(count,len(self.engine.calls))
    async def test_foreign_user_and_duplicate_message(self):
        await self.runtime.handle_message(message(uid=999,text='вопрос'))
        await self.runtime.handle_message(message(text='вопрос'))
        await self.runtime.handle_message(message(text='вопрос'))
        await self.drain()
        self.assertEqual(1,len(self.engine.calls))
    async def test_fast_messages_are_sequential(self):
        self.engine.delay=0.03
        await asyncio.gather(*(self.runtime.handle_message(message(mid=i,text=str(i))) for i in range(1,4)))
        await self.drain()
        self.assertEqual(1,self.engine.maximum)
        self.assertEqual(['1','2','3'],[c[1] for c in self.engine.calls])
    async def test_reset_cancels_active_and_pending_album(self):
        self.engine.delay=10
        await self.runtime.handle_message(message(text='старый'))
        await self.engine.started.wait()
        await self.runtime.handle_message(message(mid=2,media_group_id='old',photo=[types.PhotoSize(file_id='x',file_unique_id='u',width=1,height=1)]))
        await self.runtime.handle_message(message(mid=3,text=NEW))
        self.engine.delay=0
        await self.runtime.handle_message(message(mid=4,media_group_id='old',photo=[types.PhotoSize(file_id='y',file_unique_id='v',width=1,height=1)]))
        await self.runtime.handle_message(message(mid=5,text='новый'))
        await self.drain()
        self.assertEqual(['старый','новый'],[c[1] for c in self.engine.calls])
        self.assertEqual(2,len(self.bot.sent))  # reset acknowledgement and new answer only
    async def test_safe_api_error_and_no_raw_details(self):
        self.engine.failure=RuntimeError('KEY_SHOULD_NOT_APPEAR')
        await self.runtime.handle_message(message(text='вопрос'));await self.drain()
        self.assertNotIn('KEY_SHOULD_NOT_APPEAR',str(self.bot.sent))
    async def test_html_rejection_never_falls_back_to_plain_text(self):
        self.bot.send_message=AsyncMock(side_effect=RuntimeError('Telegram rejected markup'))
        await self.runtime.handle_message(message(text='вопрос'));await self.drain()
        calls=self.bot.send_message.call_args_list
        self.assertEqual('HTML',calls[0].kwargs['parse_mode'])
        self.assertNotIn('Проверочный ответ',calls[-1].kwargs['text'])
    async def test_restart_has_empty_history(self):
        await self.runtime.handle_message(message(text='вопрос'));await self.drain()
        other=Runtime(self.bot,self.engine,OWNER)
        self.assertEqual([],other.state.history)
        self.assertEqual([],other.state.images)
    async def test_queue_is_bounded(self):
        self.engine.delay=10
        await self.runtime.handle_message(message(text='активный'))
        await self.engine.started.wait()
        for mid in range(2,7):
            await self.runtime.handle_message(message(mid=mid,text='ожидающий'))
        self.assertEqual(4,self.runtime.queue.qsize())
        self.assertIn('уже 4 запроса',self.bot.sent[-1]['text'])
    async def test_dispatcher_routes_real_update(self):
        # Exercise actual aiogram dispatch, not just directly invoking a helper.
        from aiogram import Bot
        real_bot=Bot('123456789:'+'A'*35)
        dp=dispatcher(self.runtime)
        try:
            await dp.feed_update(real_bot,types.Update(update_id=1,message=message(text='через dispatcher')))
            await self.drain()
            self.assertEqual('через dispatcher',self.engine.calls[0][1])
        finally:
            await real_bot.session.close()


class EngineTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.rules=Rules(ROOT/'pdd_rb.txt')
        self.api=AsyncMock()
        self.client=NS(aio=NS(models=NS(generate_content=self.api),aclose=AsyncMock()))
        self.engine=Engine('', 'gemini-3.8-flash', self.rules,client=self.client,timeout=1)
        self.rule=self.rules.by_key['pdd:143.3']
        self.valid={'answer':'Запрещена','explanation':'Остановка ближе 15 метров запрещена.',
                    'citations':[{'section':'pdd','point':'143.3','quote':self.rule.text}]}
    @staticmethod
    def response(parts):
        return NS(candidates=[NS(content=gt.Content(role='model',parts=parts))])
    async def test_manual_tool_call_and_grounded_answer(self):
        self.api.side_effect=[self.response([gt.Part(function_call=gt.FunctionCall(name='get_pdd_point',args={'point_number':'143.3'}))]),
                              self.response([gt.Part.from_text(text=json.dumps(self.valid))])]
        state=State()
        result=await self.engine.answer(state,'Можно ли остановиться в 10 м от перехода?')
        self.assertIn('<tg-spoiler>Запрещена</tg-spoiler>',result)
        self.assertEqual(2,self.api.await_count)
        self.assertEqual(2,len(state.history))
    async def test_fabricated_citation_rejected(self):
        self.valid['citations'][0]['quote']='совершенно выдуманная формулировка правил'
        with self.assertRaises(UserError):self.engine.validate(json.dumps(self.valid),{self.rule.key:self.rule})
    async def test_uncited_confident_answer_rejected(self):
        with self.assertRaises(UserError):self.engine.validate(json.dumps({'answer':'Да','explanation':'Потому что да'}),{})
    async def test_uncertain_image_does_not_return_guess(self):
        result,_=self.engine.validate(json.dumps({'uncertain':True,'answer':'Предположение','observation':'Не видно знака','explanation':'Пришлите знак крупнее'}),{})
        self.assertEqual('',result.answer)
    async def test_quota_cooldown_and_no_fallback_model(self):
        exc=RuntimeError('SECRET');exc.code=429
        self.api.side_effect=exc
        with self.assertRaises(UserError):await self.engine.answer(State(),'вопрос')
        with self.assertRaises(UserError):await self.engine.answer(State(),'вопрос')
        self.assertEqual(1,self.api.await_count)
    async def test_unavailable_model_not_retried(self):
        exc=RuntimeError('SECRET');exc.code=404;self.api.side_effect=exc
        with self.assertRaises(UserError):await self.engine.answer(State(),'вопрос')
        self.assertEqual(1,self.api.await_count)
    async def test_overload_has_single_retry(self):
        exc=RuntimeError('SECRET');exc.code=503;self.api.side_effect=exc
        with patch('pddbot.ai.asyncio.sleep',new=AsyncMock()):
            with self.assertRaises(UserError):await self.engine.generate([gt.Content(role='user',parts=[gt.Part.from_text(text='x')])])
        self.assertEqual(2,self.api.await_count)
    async def test_timeout_does_not_mutate_history(self):
        async def slow(**kwargs):await asyncio.sleep(1)
        self.api.side_effect=slow;self.engine.timeout=0.01;state=State()
        with self.assertRaises(UserError):await self.engine.answer(state,'вопрос')
        self.assertEqual([],state.history)
    async def test_recheck_without_photo(self):
        with self.assertRaises(UserError):await self.engine.answer(State(),'перепроверь',recheck=True)
        self.assertEqual(0,self.api.await_count)
    async def test_expired_media_removed(self):
        state=State(images=[(b'img','image/jpeg')],image_time=time.monotonic()-601)
        state.expire();self.assertEqual([],state.images)
    async def test_disabled_ai_never_calls_api(self):
        self.engine.enabled=False
        with self.assertRaises(UserError):await self.engine.answer(State(),'вопрос')
        self.assertEqual(0,self.api.await_count)


class LifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_conflicting_poller_stops_and_releases_resources(self):
        from pddbot.app import serve
        from aiogram.exceptions import TelegramConflictError
        from aiogram.methods import GetUpdates
        class Session:
            def middleware(self):
                def register(function):self.function=function;return function
                return register
            close=AsyncMock()
        session=Session()
        bot=NS(session=session,get_webhook_info=AsyncMock(return_value=NS(url='')),get_me=AsyncMock())
        stopped=asyncio.Event()
        async def poll(*args,**kwargs):
            method=GetUpdates()
            async def request(*args):raise TelegramConflictError(method=method,message='conflict')
            try:await session.function(request,bot,method)
            except TelegramConflictError:pass
            await stopped.wait()
        async def stop():stopped.set()
        dp=NS(start_polling=poll,stop_polling=stop)
        engine=NS(model='mock',close=AsyncMock())
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict('os.environ',{'PDD_RUNTIME_DIR':tmp}), patch('pddbot.app.Bot',return_value=bot), \
                 patch('pddbot.app.Engine',return_value=engine),patch('pddbot.app.dispatcher',return_value=dp):
                config={'TG_TOKEN':'fake','GEMINI_API_KEY':'fake','GEMINI_MODEL':'mock','ENABLE_AI_REQUESTS':False,'ALLOWED_USER_ID':OWNER}
                code=await asyncio.wait_for(serve(config,NS(records=[])),2)
                self.assertEqual(78,code)
                engine.close.assert_awaited_once()
                session.close.assert_awaited_once()
                lock=InstanceLock(Path(tmp)/'polling.lock');lock.close()


if __name__=='__main__':unittest.main()
