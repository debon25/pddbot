"""One bounded FIFO worker; reset cancels pending work and clears in-memory state."""
import asyncio
from dataclasses import dataclass, field
from io import BytesIO
import logging
import time
import uuid
from types import SimpleNamespace
from google.genai import types as gt
from aiogram import Bot, Dispatcher, types
from aiogram.types import KeyboardButton, ReplyKeyboardMarkup, InlineKeyboardButton, InlineKeyboardMarkup
from .ai import State, UserError
from .formatting import html_chunks

log = logging.getLogger(__name__)
NEW = '🔄 Новый вопрос'
RANDOM = '🎯 Случайный вопрос'
TOPICS = '📚 Вопрос по теме'
TOPICS_MAP = {
    'topic_traffic_lights': 'Регулировщик и светофоры',
    'topic_intersections': 'Проезд перекрестков',
    'topic_signs': 'Знаки и разметка',
    'topic_overtaking': 'Обгон и опережение',
    'topic_parking': 'Остановка и стоянка',
    'topic_priority': 'Приоритет и трамваи',
}
SUGGESTIONS = {
    'qs_simple': 'Объясни предыдущую ситуацию проще, как для новичка.',
    'qs_traps': 'Нажата кнопка «Типичные ошибки». Не повторяй обычный ответ на предыдущий вопрос. В answer дай короткий вывод об ошибках; в explanation перечисли 2–3 возможные ошибки ученика именно в предыдущей ситуации. Каждый отдельный абзац: «Ошибка: ... Правильно: ...». Не меняй условия задачи, обоснуй исправления найденными правилами и верни обычный JSON с citations. Это возможные ошибки, не статистика экзамена.',
    'qs_why_not': 'Объясни, почему остальные варианты ответа в этой задаче не подходят.',
    'qs_similar': 'Создай один новый учебный вопрос по той же теме, с 3–4 вариантами. Это задание ИИ, не официальный билет.',
    'qs_recheck': 'Повторно распознай фото. Отдельно проверь знаки, таблички, сигналы, поворотники и разметку. Затем заново обоснуй решение правилами. Не угадывай невидимое.',
}
MAIN_KB = ReplyKeyboardMarkup(keyboard=[
    [KeyboardButton(text=NEW), KeyboardButton(text=RANDOM)], [KeyboardButton(text=TOPICS)]], resize_keyboard=True)
QUICK_KB = InlineKeyboardMarkup(inline_keyboard=[
    [InlineKeyboardButton(text=text, callback_data=code)] for code, text in [
        ('qs_simple', '💡 Объяснить проще'), ('qs_traps', '⚠️ Типичные ошибки'),
        ('qs_why_not', '❓ Почему другие варианты неверны?'), ('qs_similar', '🔁 Похожий вопрос'),
        ('qs_recheck', '🔍 Перепроверить детали фото')]])
TOPICS_KB = InlineKeyboardMarkup(inline_keyboard=[
    [InlineKeyboardButton(text=name, callback_data=code)] for code, name in TOPICS_MAP.items()])


def quick_keyboard(has_image):
    buttons = {button.callback_data: button for row in QUICK_KB.inline_keyboard for button in row}
    rows = [[buttons['qs_simple'], buttons['qs_traps']],
            [buttons['qs_why_not']], [buttons['qs_similar']]]
    if has_image:
        rows.append([buttons['qs_recheck']])
    return InlineKeyboardMarkup(inline_keyboard=rows)


@dataclass
class Job:
    message: types.Message
    prompt: str = ''
    messages: list = field(default_factory=list)
    fresh: bool = False
    recheck: bool = False
    contextual: bool = False
    album_id: str = ''
    last_arrival: float = field(default_factory=time.monotonic)
    arrival: float = field(default_factory=time.monotonic)
    expired: bool = False
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created_at: float = field(default_factory=time.time)


class LimitedBuffer(BytesIO):
    def write(self, data):
        if self.tell() + len(data) > 5 * 1024 * 1024:
            raise UserError('Файл слишком большой. Отправьте изображение или голос до 5 МБ.')
        return super().write(data)


class Runtime:
    def __init__(self, bot: Bot, engine, allowed_id: int, *, album_delay=1.2, transcriber=None, on_change=None):
        self.bot, self.engine, self.allowed_id = bot, engine, allowed_id
        self.state = State()
        self.queue = asyncio.Queue(maxsize=5)  # restore may include one interrupted + four queued jobs
        self.worker = None
        self.albums = {}
        self.closed_albums = {}
        self.last_inline = None
        self.album_delay = album_delay
        self.reset_lock = asyncio.Lock()
        self.seen = {}  # deduplicate re-delivered Telegram updates; bounded and in memory
        self.pending = {}
        self.transcriber, self.on_change = transcriber, on_change
        self.failed = asyncio.Event()

    def changed(self):
        if self.on_change:
            try:
                self.on_change(self.snapshot())
            except Exception as exc:
                log.error('checkpoint_failed type=%s', type(exc).__name__)
                self.failed.set()

    def snapshot(self):
        history = [{'role': item.role, 'text': ''.join(p.text or '' for p in item.parts or [])}
                   for item in self.state.history]
        jobs = [{'id': job.id, 'created_at': job.created_at,
                 'message': job.message.model_dump(mode='json', exclude_none=True),
                 'messages': [m.model_dump(mode='json', exclude_none=True) for m in job.messages],
                 'prompt': job.prompt, 'fresh': job.fresh, 'recheck': job.recheck, 'contextual': job.contextual, 'album_id': job.album_id}
                for job in self.pending.values()]
        return {'history': history, 'updated_at': self.state.updated_at,
                'image_refs': self.state.image_refs, 'image_updated_at': self.state.image_updated_at,
                'last_inline': self.last_inline, 'seen': [list(k) for k in self.seen], 'pending': jobs}

    def restore(self, data):
        if not data:
            return
        history = data.get('history', [])
        if len(history) > 12 or sum(len(v.get('text', '')) for v in history) > 20000:
            raise ValueError('Invalid history size')
        self.state.history = [gt.Content(role=v['role'], parts=[gt.Part.from_text(text=v['text'])]) for v in history
                              if v['role'] in ('user', 'model')]
        self.state.updated_at = float(data['updated_at'])
        self.state.last_used = time.monotonic() - max(0, time.time() - self.state.updated_at)
        self.state.image_refs = data.get('image_refs', [])[:10]
        self.state.image_updated_at = float(data.get('image_updated_at', 0))
        self.state.image_time = time.monotonic() - max(0, time.time() - self.state.image_updated_at)
        self.state.expire()
        self.last_inline = data.get('last_inline')
        self.seen = {tuple(key): time.monotonic() for key in data.get('seen', [])[-1000:]}
        for raw in data.get('pending', [])[:5]:
            job = Job(message=types.Message.model_validate(raw['message']),
                      messages=[types.Message.model_validate(m) for m in raw['messages']],
                      prompt=raw['prompt'], fresh=raw['fresh'], recheck=raw['recheck'],
                      contextual=raw.get('contextual', False),
                      album_id=raw['album_id'], id=raw['id'], created_at=float(raw['created_at']))
            job.arrival = time.monotonic() - max(0, time.time() - job.created_at)
            if job.message.chat.id != self.allowed_id:
                raise ValueError('Snapshot job has unexpected owner')
            self.pending[job.id] = job
            # One active plus four queued jobs can be restored before the worker starts.
            self.queue.put_nowait(job)

    def start_pending(self):
        if not self.queue.empty() and (not self.worker or self.worker.done()):
            self.worker = asyncio.create_task(self.run(), name='pdd-user-worker')

    def allowed(self, user, chat):
        return bool(user and user.id == self.allowed_id and chat.type == 'private' and chat.id == self.allowed_id)

    async def remove_buttons(self, chat_id):
        if self.last_inline:
            previous, self.last_inline = self.last_inline, None
            try:
                await self.bot.edit_message_reply_markup(chat_id=chat_id, message_id=previous, reply_markup=None)
            except Exception:
                log.info('old_keyboard_unavailable')

    async def reset(self, message, *, start=False):
        async with self.reset_lock:
            if self.worker and not self.worker.done():
                self.worker.cancel()
                try:
                    await self.worker
                except asyncio.CancelledError:
                    pass
            self.worker = None
            while not self.queue.empty():
                self.queue.get_nowait()
                self.queue.task_done()
            now = time.monotonic()
            for album_id in self.albums:
                self.closed_albums[album_id] = now
            self.albums.clear()
            self.pending.clear()
            self.state = State()
            await self.remove_buttons(message.chat.id)
            self.changed()
            text = ('Готов. Пришлите текст, фото, альбом или голос. Новое фото начинает новый разбор. '
                    'Кнопка «Новый вопрос» отменяет незавершённый разбор. '
                    'Учебные задания создаёт ИИ; это не официальные билеты.'
                    if start else 'Незавершённые запросы отменены, контекст сброшен. Пришлите новый вопрос.')
            await self.bot.send_message(chat_id=message.chat.id, text=text, reply_markup=MAIN_KB)

    async def enqueue(self, job):
        if job.album_id:
            self.closed_albums = {k: v for k, v in self.closed_albums.items() if time.monotonic() - v < 60}
            if job.album_id in self.closed_albums:
                return
            if job.album_id in self.albums:
                current = self.albums[job.album_id]
                if len(current.messages) < 10:
                    current.messages.extend(job.messages)
                    current.last_arrival = time.monotonic()
                    self.changed()
                return
        if self.queue.qsize() >= 4:
            await self.bot.send_message(chat_id=job.message.chat.id,
                                        text='В очереди уже 4 запроса. Дождитесь ответа или нажмите «Новый вопрос».')
            return
        if job.album_id:
            self.albums[job.album_id] = job
        self.queue.put_nowait(job)
        self.pending[job.id] = job
        self.changed()
        if not self.worker or self.worker.done():
            self.worker = asyncio.create_task(self.run(), name='pdd-user-worker')

    async def run(self):
        while not self.queue.empty():
            job = self.queue.get_nowait()
            try:
                if time.monotonic() - job.arrival > 180:
                    raise UserError('Этот запрос слишком долго ждал в очереди. Пришлите его повторно.')
                if job.album_id:
                    while time.monotonic() - job.last_arrival < self.album_delay:
                        await asyncio.sleep(min(self.album_delay, 0.1))
                        if time.monotonic() - job.arrival > 4:
                            break
                    self.albums.pop(job.album_id, None)
                    self.closed_albums[job.album_id] = time.monotonic()
                async with asyncio.timeout(110):
                    await self.process(job)
            except asyncio.CancelledError:
                raise
            except (UserError, TimeoutError) as exc:
                text = str(exc) if isinstance(exc, UserError) else 'Запрос остановлен по времени. Попробуйте ещё раз.'
                try:
                    await self.bot.send_message(chat_id=job.message.chat.id, text=text)
                except Exception as send_exc:
                    log.warning('error_delivery_failed type=%s', type(send_exc).__name__)
            except Exception as exc:
                log.error('job_failed type=%s', type(exc).__name__)
                try:
                    await self.bot.send_message(chat_id=job.message.chat.id,
                                                text='Не удалось обработать запрос. Попробуйте позже.')
                except Exception as send_exc:
                    log.warning('error_delivery_failed type=%s', type(send_exc).__name__)
            finally:
                self.queue.task_done()
                if not asyncio.current_task().cancelling():
                    self.pending.pop(job.id, None)
                    self.changed()

    async def download(self, media):
        if getattr(media, 'file_size', 0) and media.file_size > 5 * 1024 * 1024:
            raise UserError('Файл слишком большой. Максимум 5 МБ на изображение или голос.')
        buf = LimitedBuffer()
        try:
            async with asyncio.timeout(20):
                await self.bot.download(media, destination=buf)
            data = buf.getvalue()
        finally:
            buf.close()
        return data

    @staticmethod
    def image_mime(data):
        if data.startswith(b'\xff\xd8\xff'):
            return 'image/jpeg'
        if data.startswith(b'\x89PNG\r\n\x1a\n'):
            return 'image/png'
        if data.startswith(b'RIFF') and data[8:12] == b'WEBP':
            return 'image/webp'
        raise UserError('Поддерживаются JPEG, PNG и WebP. Пришлите изображение в одном из этих форматов.')

    async def process(self, job):
        if job.fresh:
            self.state = State()
        media = []
        image_refs = []
        captions = []
        transcription = ''
        for message in sorted(job.messages, key=lambda m: m.message_id):
            if message.caption:
                captions.append(message.caption)
            if message.photo or message.document:
                source = message.photo[-1] if message.photo else message.document
                data = await self.download(source)
                media.append((data, self.image_mime(data)))
                image_refs.append({'file_id': source.file_id, 'file_size': source.file_size})
            elif message.voice:
                if message.voice.duration > 120:
                    raise UserError('Голосовой вопрос должен быть не длиннее двух минут.')
                data = await self.download(message.voice)
                if not data.startswith(b'OggS'):
                    raise UserError('Не удалось прочитать голосовое сообщение. Пришлите его повторно.')
                if self.transcriber:
                    transcription = await self.transcriber.transcribe(data)
                elif getattr(self.engine, 'provider', '') == 'openrouter':
                    raise UserError('Локальное распознавание голоса не настроено. Напишите вопрос текстом.')
                else:
                    media.append((data, 'audio/ogg'))
        if sum(len(data) for data, _ in media) > 10 * 1024 * 1024:
            raise UserError('Суммарный размер альбома больше 10 МБ. Пришлите меньше изображений.')
        prompt = '\n'.join(captions) or job.prompt or 'Разберите дорожную ситуацию строго по ПДД Республики Беларусь.'
        if transcription:
            prompt = 'Распознано из голосового вопроса (покажи текст ученику в observation): ' + transcription
        self.state.expire()
        if job.recheck and not self.state.images and self.state.image_refs:
            restored = []
            for ref in self.state.image_refs:
                data = await self.download(SimpleNamespace(**ref))
                restored.append((data, self.image_mime(data)))
            self.state.images = restored
        if len(prompt) > 6000:
            raise UserError('Вопрос слишком длинный. Сократите его до 6000 символов.')
        text = await self.engine.answer(self.state, prompt, media=media or None, recheck=job.recheck,
                                        contextual=job.contextual, recognized_text=transcription or None)
        if image_refs:
            self.state.image_refs = image_refs
        await self.remove_buttons(job.message.chat.id)
        chunks = html_chunks(text)
        for index, chunk in enumerate(chunks):
            # No plain-text fallback: it would expose spoiler contents.
            sent = await self.bot.send_message(chat_id=job.message.chat.id, text=chunk, parse_mode='HTML',
                                               reply_markup=quick_keyboard(bool(self.state.images or self.state.image_refs)) if index == len(chunks) - 1 else None)
            if index == len(chunks) - 1:
                self.last_inline = sent.message_id

    async def handle_message(self, message: types.Message):
        if not self.allowed(message.from_user, message.chat):
            return
        # The handler returns after enqueueing; only the worker calls Gemini.
        async with self.reset_lock:
            key = ('message', message.message_id)
            if key in self.seen:
                return
            self.seen[key] = time.monotonic()
            if len(self.seen) > 1000:
                self.seen.pop(next(iter(self.seen)))
        text = message.text or ''
        command = text.split()[0].split('@')[0] if text else ''
        if command in ('/start', '/reset') or text == NEW:
            await self.reset(message, start=text.startswith('/start'))
            return
        async with self.reset_lock:
            if text == TOPICS:
                await self.bot.send_message(chat_id=message.chat.id, text='Выберите тему учебного вопроса:', reply_markup=TOPICS_KB)
            elif text == RANDOM:
                await self.enqueue(Job(message, 'Создай один учебный вопрос по случайной теме ПДД РБ с 3–4 вариантами ответа. Это задание ИИ, не официальный билет.', fresh=True))
            elif message.photo or (message.document and (message.document.mime_type or '').startswith('image/')):
                await self.enqueue(Job(message, messages=[message], fresh=True, album_id=message.media_group_id or ''))
            elif message.voice:
                await self.enqueue(Job(message, 'Расшифруй голосовой вопрос в observation и ответь по проверенным правилам. Если неразборчиво, попроси уточнение.', messages=[message]))
            elif text:
                await self.enqueue(Job(message, text))
            else:
                await self.bot.send_message(chat_id=message.chat.id, text='Пришлите текст, фото, изображение документом или голос.')

    async def handle_callback(self, callback: types.CallbackQuery):
        message = callback.message
        if not isinstance(message, types.Message) or not self.allowed(callback.from_user, message.chat):
            await callback.answer()
            return
        await callback.answer(text='Готовлю ответ…' if callback.data in SUGGESTIONS or callback.data in TOPICS_MAP else None)
        async with self.reset_lock:
            key = ('callback', callback.id)
            if key in self.seen:
                return
            self.seen[key] = time.monotonic()
            if len(self.seen) > 1000:
                self.seen.pop(next(iter(self.seen)))
            if callback.data in TOPICS_MAP:
                prompt = 'Создай один учебный вопрос по теме «' + TOPICS_MAP[callback.data] + '» с 3–4 вариантами ответа. Это задание ИИ, не официальный билет.'
                await self.enqueue(Job(message, prompt, fresh=True))
            elif callback.data in SUGGESTIONS:
                self.state.expire()
                if message.message_id != self.last_inline:
                    await self.bot.send_message(chat_id=message.chat.id, text='Эта кнопка устарела. Используйте кнопки под последним ответом.')
                    return
                if not self.state.history:
                    await self.bot.send_message(chat_id=message.chat.id, text='Сначала пришлите вопрос или фото.')
                    return
                await self.enqueue(Job(message, SUGGESTIONS[callback.data], recheck=callback.data == 'qs_recheck', contextual=True))
            else:
                await self.bot.send_message(chat_id=message.chat.id, text='Эта кнопка больше не поддерживается. Используйте меню под последним ответом.')

    async def maintenance(self):
        while True:
            await asyncio.sleep(30)
            self.state.expire()
            self.changed()

    async def drain(self, timeout=600):
        async with asyncio.timeout(timeout):
            await self.queue.join()

    async def close(self):
        if self.worker and not self.worker.done():
            self.worker.cancel()
            try:
                await self.worker
            except asyncio.CancelledError:
                pass
        self.state = State()


def dispatcher(runtime):
    dp = Dispatcher()
    dp.message.register(runtime.handle_message)
    dp.callback_query.register(runtime.handle_callback)
    return dp
