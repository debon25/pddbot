import argparse
import asyncio
from contextlib import AsyncExitStack
import logging
import os
from pathlib import Path
import re
import socket
import sys
from aiogram import Bot
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.exceptions import TelegramConflictError
from aiogram.methods import GetUpdates
from dotenv import load_dotenv
from .ai import Engine
from .rules import Rules, RulesUnavailable
from .runtime import Runtime, dispatcher
from .checkpoint import StateStore, StateError

ROOT = Path(__file__).resolve().parent.parent


class ConfigurationError(RuntimeError):
    pass


def telegram_session():
    session = AiohttpSession(timeout=25)
    # On this Windows network aiogram's automatic family times out while IPv4
    # succeeds. aiogram 3.31 has no public connector-family parameter; keep the
    # original, verified setting with the dependency pinned.
    session._connector_init['family'] = socket.AF_INET
    return session


class SecretFormatter(logging.Formatter):
    def __init__(self, secrets):
        super().__init__('%(asctime)s %(levelname)s %(name)s %(message)s')
        self.secrets = [v for v in secrets if v and len(v) > 8]

    def format(self, record):
        text = super().format(record)
        for value in self.secrets:
            text = text.replace(value, '[REDACTED]')
        return re.sub(r'\b\d{6,}:[A-Za-z0-9_-]{25,}|AIza[A-Za-z0-9_-]{25,}', '[REDACTED]', text)


class InstanceLock:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open('a+b')
        self.file.seek(0)
        if not self.file.read(1):
            self.file.write(b'0')
            self.file.flush()
        self.file.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.file.close()
            raise ConfigurationError('Другой экземпляр бота уже запущен в этой папке.') from None

    def close(self):
        self.file.close()


def settings():
    load_dotenv(ROOT / '.env', override=False)
    values = {key: os.getenv(key, '') for key in ('TG_TOKEN', 'GEMINI_API_KEY', 'OPENROUTER_API_KEY', 'ALLOWED_USER_ID', 'STATE_KEY')}
    if not values['TG_TOKEN'] or not values['ALLOWED_USER_ID'].isdigit() or int(values['ALLOWED_USER_ID']) <= 0:
        raise ConfigurationError('Заполните TG_TOKEN и положительный ALLOWED_USER_ID в окружении.')
    values['ALLOWED_USER_ID'] = int(values['ALLOWED_USER_ID'])
    values['GEMINI_MODEL'] = os.getenv('GEMINI_MODEL', 'gemini-3.8-flash')
    values['ENABLE_AI_REQUESTS'] = os.getenv('ENABLE_AI_REQUESTS', 'false').lower() == 'true'
    values['AI_PROVIDER'] = os.getenv('AI_PROVIDER', 'openrouter')
    if values['AI_PROVIDER'] not in ('openrouter', 'gemini'):
        raise ConfigurationError('AI_PROVIDER должен быть openrouter или gemini.')
    required_key = 'OPENROUTER_API_KEY' if values['AI_PROVIDER'] == 'openrouter' else 'GEMINI_API_KEY'
    if not values[required_key]:
        raise ConfigurationError('Не задан ключ выбранного поставщика ИИ.')
    values['OPENROUTER_MODEL'] = os.getenv('OPENROUTER_MODEL', 'nvidia/nemotron-3.5-super-vl:free')
    values['OPENROUTER_FALLBACK'] = os.getenv('OPENROUTER_FALLBACK', 'google/gemma-4-31b-it:free')
    if values['AI_PROVIDER'] == 'openrouter' and any(not m.endswith(':free') for m in
            [values['OPENROUTER_MODEL'], *([values['OPENROUTER_FALLBACK']] if values['OPENROUTER_FALLBACK'] else [])]):
        raise ConfigurationError('Для бесплатного запуска разрешены только модели с суффиксом :free.')
    values['STATE_FILE'] = Path(os.getenv('PDD_STATE_PATH', str(ROOT / '.runtime' / 'state.enc')))
    values['MAX_RUN_SECONDS'] = int(os.getenv('MAX_RUN_SECONDS', '0'))
    values['WHISPER_MODEL'] = os.getenv('WHISPER_MODEL', 'small')
    if not 0 <= values['MAX_RUN_SECONDS'] <= 19800:
        raise ConfigurationError('MAX_RUN_SECONDS должен быть от 0 до 19800.')
    if not values['STATE_KEY']:
        raise ConfigurationError('Не задан STATE_KEY. Для локального запуска выполните tools/init_local_state.py.')
    if not re.fullmatch(r'[a-zA-Z0-9._-]+', values['GEMINI_MODEL']):
        raise ConfigurationError('Некорректное имя модели.')
    return values


async def serve(config, rules):
    # Startup failures must release resources too, before polling is created.
    async with AsyncExitStack() as resources:
        return await prepare_and_serve(config, rules, resources)


async def prepare_and_serve(config, rules, resources):
    lock = InstanceLock(Path(os.getenv('PDD_RUNTIME_DIR', str(ROOT / '.runtime'))) / 'polling.lock')
    resources.callback(lock.close)
    bot = Bot(token=config['TG_TOKEN'], session=telegram_session())
    resources.push_async_callback(bot.session.close)
    transcriber = None
    if config.get('AI_PROVIDER', 'gemini') == 'openrouter':
        from .openrouter import OpenRouterEngine
        from .voice import WhisperTranscriber
        engine = OpenRouterEngine(config['OPENROUTER_API_KEY'], config['OPENROUTER_MODEL'], rules,
            fallback=[config['OPENROUTER_FALLBACK']] if config['OPENROUTER_FALLBACK'] else [], enabled=config['ENABLE_AI_REQUESTS'])
        transcriber = WhisperTranscriber(config['WHISPER_MODEL'])
    else:
        engine = Engine(config['GEMINI_API_KEY'], config['GEMINI_MODEL'], rules, enabled=config['ENABLE_AI_REQUESTS'])
    resources.push_async_callback(engine.close)
    store = StateStore(config['STATE_FILE'], config['STATE_KEY'], config['ALLOWED_USER_ID']) if config.get('STATE_KEY') else None
    runtime = Runtime(bot, engine, config['ALLOWED_USER_ID'], transcriber=transcriber)
    resources.push_async_callback(runtime.close)
    if store:
        try:
            runtime.restore(store.load())
        except (ValueError, KeyError, TypeError):
            raise StateError('Снимок памяти имеет неподдерживаемую структуру. Перезапись остановлена.') from None
        runtime.on_change = store.save
    dp = dispatcher(runtime)
    conflict = asyncio.Event()

    @bot.session.middleware()
    async def detect_conflict(make_request, bot, method):
        try:
            return await make_request(bot, method)
        except TelegramConflictError:
            if isinstance(method, GetUpdates):
                conflict.set()
            raise

    tasks = []
    result, drain = 0, False
    try:
        info = await bot.get_webhook_info()
        if info.url:
            raise ConfigurationError('Для токена установлен webhook. Сначала отключите его явно.')
        # Never drop pending updates on restart. No delete_webhook side effects at startup.
        await bot.get_me()
        if hasattr(engine, 'preflight'):
            await engine.preflight()
        runtime.start_pending()
        runtime.changed()
        logging.getLogger(__name__).info('startup model=%s rules=%d encrypted_state=%s', engine.model, len(rules.records), bool(store))
        tasks = [asyncio.create_task(dp.start_polling(bot, polling_timeout=20,
                    close_bot_session=False, tasks_concurrency_limit=16)),
                 asyncio.create_task(conflict.wait()), asyncio.create_task(runtime.maintenance()),
                 asyncio.create_task(runtime.failed.wait())]
        if config.get('MAX_RUN_SECONDS'):
            tasks.append(asyncio.create_task(asyncio.sleep(config['MAX_RUN_SECONDS'])))
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        if conflict.is_set():
            logging.getLogger(__name__).error('polling_conflict: stopping; another host uses this token')
            await dp.stop_polling()
            result = 78
        elif runtime.failed.is_set():
            await dp.stop_polling()
            result = 1
        elif len(tasks) == 5 and tasks[4] in done:
            logging.getLogger(__name__).info('planned_rotation: draining requests')
            await dp.stop_polling()
            drain = True
        else:
            await tasks[0]
            drain = True
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if drain:
            try:
                await runtime.drain()
            except TimeoutError:
                logging.getLogger(__name__).warning('drain_timeout: pending jobs saved for next start')
        runtime.changed()
        if runtime.failed.is_set():
            result = 1
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--validate', action='store_true', help='Offline configuration and database check; no polling')
    args = parser.parse_args()
    config = None
    try:
        config = settings()
        handler = logging.StreamHandler()
        handler.setFormatter(SecretFormatter([v for k, v in config.items() if k.endswith(('KEY', 'TOKEN'))] +
                                            [os.getenv('GH_TOKEN'), os.getenv('GITHUB_TOKEN')]))
        logging.basicConfig(level=logging.WARNING, handlers=[handler], force=True)
        logging.getLogger('pddbot').setLevel(logging.INFO)
        rules = Rules(ROOT / 'pdd_rb.txt')
        if args.validate:
            StateStore(config['STATE_FILE'], config['STATE_KEY'], config['ALLOWED_USER_ID']).load()
            print(f'OK: rules={len(rules.records)}, sha256={rules.sha256}, provider={config["AI_PROVIDER"]}, ai_enabled={config["ENABLE_AI_REQUESTS"]}; no network or polling')
            return 0
        return asyncio.run(serve(config, rules))
    except (ConfigurationError, RulesUnavailable, StateError) as exc:
        logging.getLogger(__name__).error('startup_configuration_error: %s', exc)
        return 78
    except ValueError:
        logging.getLogger(__name__).error('startup_configuration_error: проверьте формат переменных окружения')
        return 78
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        logging.getLogger(__name__).error('startup_failed type=%s', type(exc).__name__)
        return 1
