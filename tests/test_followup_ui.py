import asyncio
import json
import time
from html.parser import HTMLParser
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock
from google.genai import types as gt
from test_bot import FakeBot, FakeEngine, message, callback, OWNER, ROOT
from pddbot.ai import Engine, State, AnswerFormatError, UserError
from pddbot.rules import Rules
from pddbot.runtime import Runtime, SUGGESTIONS, Job
from pddbot.formatting import render_answer, html_chunks, readable_explanation


class FollowupTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.rules = Rules(ROOT / 'pdd_rb.txt')
        self.rule = self.rules.by_key['pdd:143.3']
        self.valid = {'observation': 'Автомобиль в 10 м после перехода.', 'answer': 'Остановка запрещена.',
            'explanation': 'Можно ошибочно считать, что запрет действует только перед переходом.\n'
                           'Нужно учитывать 15 метров с обеих сторон перехода.',
            'citations': [{'section': 'pdd', 'point': '143.3', 'quote': self.rule.text}]}
        self.api = AsyncMock()
        self.engine = Engine('', 'test', self.rules, client=NS(aio=NS(
            models=NS(generate_content=self.api), aclose=AsyncMock())), timeout=2)
        self.state = State(history=[gt.Content(role='user', parts=[gt.Part.from_text(text='Можно остановиться?')]),
            gt.Content(role='model', parts=[gt.Part.from_text(text=json.dumps(self.valid))])])

    @staticmethod
    def response(text):
        return NS(candidates=[NS(content=gt.Content(role='model', parts=[gt.Part.from_text(text=text)]))])

    async def test_typical_errors_callback_repairs_format_and_keeps_previous_rules(self):
        self.api.side_effect = [self.response('Типичные ошибки: считать запрет односторонним.'),
                                self.response(json.dumps(self.valid))]
        bot = FakeBot()
        runtime = Runtime(bot, self.engine, OWNER)
        runtime.state, runtime.last_inline = self.state, 50
        try:
            await runtime.handle_callback(callback(bot, 'qs_traps', 50))
            await asyncio.wait_for(runtime.queue.join(), 3)
            self.assertEqual(2, self.api.await_count)
            self.assertIn('<b>Разбор</b>', bot.sent[-1]['text'])
            self.assertIn('143.3', bot.sent[-1]['text'])
            self.assertIn('10 м после перехода', bot.sent[-1]['text'])
            self.assertNotIn('Не удалось', bot.sent[-1]['text'])
            config = self.api.await_args_list[1].kwargs['config']
            self.assertEqual('application/json', config.response_mime_type)
            self.assertIsNone(config.tools)
        finally:
            await runtime.close()

    async def test_repair_is_bounded_and_does_not_add_invalid_history(self):
        self.api.return_value = self.response('не JSON')
        with self.assertRaises(AnswerFormatError):
            await self.engine.answer(self.state, SUGGESTIONS['qs_traps'], contextual=True)
        self.assertEqual(2, self.api.await_count)
        self.assertEqual(2, len(self.state.history))

    async def test_wrong_citation_is_not_accepted_or_repaired_as_format(self):
        self.valid['citations'][0]['quote'] = 'Полностью выдуманная цитата из неизвестного источника.'
        self.api.return_value = self.response(json.dumps(self.valid))
        with self.assertRaises(UserError):
            await self.engine.answer(self.state, SUGGESTIONS['qs_traps'], contextual=True)
        self.assertEqual(1, self.api.await_count)
        self.assertEqual(2, len(self.state.history))

    async def test_empty_planning_object_requires_one_complete_final_answer(self):
        self.api.side_effect = [self.response(json.dumps({'answer': '', 'explanation': '', 'citations': []})),
                                self.response(json.dumps(self.valid))]
        result = await self.engine.answer(self.state, SUGGESTIONS['qs_traps'], contextual=True)
        self.assertIn('Остановка запрещена', result)
        self.assertEqual(2, self.api.await_count)

    async def test_plain_text_question_does_not_show_model_invented_recognition(self):
        self.api.return_value = self.response(json.dumps(self.valid))
        result = await self.engine.answer(self.state, 'Остановка в 10 метрах после перехода?')
        self.assertNotIn('Распознано — проверьте', result)

    async def test_voice_shows_exact_transcription_instead_of_model_paraphrase(self):
        self.valid['observation'] = 'Модель изменила вопрос'
        self.api.return_value = self.response(json.dumps(self.valid))
        rendered = await self.engine.answer(self.state, 'Остановка после перехода?', contextual=True,
                                            recognized_text='Можно ли остановиться в десяти метрах?')
        self.assertIn('Можно ли остановиться в десяти метрах?', rendered)
        self.assertNotIn('Модель изменила вопрос', rendered)

    async def test_similar_question_does_not_inherit_old_photo_or_recognition(self):
        self.valid.update(question='Новый учебный вопрос', options=['Да', 'Нет'])
        self.state.images = [(b'photo', 'image/png')]
        self.state.image_refs = [{'file_id': 'photo'}]
        self.state.image_time = time.monotonic()
        self.api.return_value = self.response(json.dumps(self.valid))
        rendered = await self.engine.answer(self.state, SUGGESTIONS['qs_similar'], contextual=True)
        self.assertNotIn('Распознано — проверьте', rendered)
        self.assertEqual([], self.state.images)
        self.assertEqual([], self.state.image_refs)

    async def test_photo_button_is_only_shown_after_photo(self):
        bot = FakeBot()
        runtime = Runtime(bot, FakeEngine(), OWNER)
        try:
            await runtime.handle_message(message(text='Вопрос'))
            await runtime.queue.join()
            codes = lambda: [b.callback_data for row in bot.sent[-1]['reply_markup'].inline_keyboard for b in row]
            self.assertNotIn('qs_recheck', codes())
            from aiogram import types
            await runtime.handle_message(message(mid=2, photo=[types.PhotoSize(
                file_id='photo', file_unique_id='unique', width=100, height=100)]))
            await runtime.queue.join()
            self.assertIn('qs_recheck', codes())
        finally:
            await runtime.close()


class ReadabilityTests(unittest.TestCase):
    def result(self, **kwargs):
        return {'answer': 'Остановка запрещена.', 'explanation': 'Переход находится в 10 метрах.\n'
                'Пункт 143.3 требует расстояния не меньше 15 метров.',
                'observation': 'На схеме автомобиль и переход. <текст> & знак.', **kwargs}

    def test_visible_answer_then_readable_explanation_then_escaped_observation(self):
        text = render_answer(self.result(), [], 'Статус источника')
        self.assertTrue(text.startswith('<b>Ответ</b>\nОстановка запрещена.'))
        self.assertNotIn('tg-spoiler', text)
        self.assertIn('1. Переход находится в 10 метрах.\n\n2. Пункт 143.3', text)
        self.assertGreater(text.index('Распознано — проверьте'), text.index('Статус источника'))
        self.assertTrue(text.endswith('&lt;текст&gt; &amp; знак.</blockquote>'))

    def test_generated_quiz_keeps_hidden_answer(self):
        text = render_answer(self.result(question='Разрешена остановка?', options=['Да', 'Нет']), [], '')
        self.assertIn('<tg-spoiler>Остановка запрещена.</tg-spoiler>', text)

    def test_long_quotes_stay_expandable_and_balanced_after_splitting(self):
        class Check(HTMLParser):
            def __init__(self): super().__init__(); self.stack=[]; self.expandable=False
            def handle_starttag(self, tag, attrs):
                self.stack.append(tag)
                if tag == 'blockquote': self.expandable = ('expandable', None) in attrs
            def handle_endtag(self, tag): self_outer.assertEqual(tag, self.stack.pop())
            def handle_data(self, value):
                if 'ЦИТАТА' in value: self_outer.assertTrue(self.expandable)
        self_outer = self
        text = '<b>Правило</b><blockquote expandable>' + 'ЦИТАТА 😀 &amp; ' * 1500 + '</blockquote>'
        for chunk in html_chunks(text):
            parser = Check(); parser.feed(chunk)
            self.assertEqual([], parser.stack)

    def test_long_model_paragraph_is_split_without_losing_numbers_or_words(self):
        source = ('Сначала проверьте расстояние 15 метров по пункту 143.3. ' * 30).strip()
        text = readable_explanation(source)
        self.assertGreater(len(text.split('\n\n')), 2)
        self.assertEqual(30, text.count('15 метров'))
        self.assertEqual(30, text.count('143.3'))
        self.assertIn('143. Остановка', readable_explanation('143. Остановка и стоянка запрещаются.'))


if __name__ == '__main__': unittest.main()
