"""First-deployment check: no polling; one known question sent to the owner."""
import asyncio
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aiogram import Bot
from pddbot.app import settings, telegram_session, ROOT
from pddbot.ai import State, UserError
from pddbot.openrouter import OpenRouterEngine
from pddbot.rules import Rules
from pddbot.runtime import SUGGESTIONS


async def main():
    config = settings()
    bot = Bot(config['TG_TOKEN'], session=telegram_session())
    engine = OpenRouterEngine(config['OPENROUTER_API_KEY'], config['OPENROUTER_MODEL'],
                             Rules(ROOT / 'pdd_rb.txt'), fallback=[], enabled=True)
    try:
        await bot.get_me()
        await engine.preflight()
        state = State()
        result = await engine.answer(state,
            'Можно ли преднамеренно остановиться на дороге в 10 метрах после пешеходного перехода?')
        if '143.3' not in result or 'запрещ' not in result.lower():
            print('server_ai_probe: answer_requires_review')
            notice = 'Проверка первого запуска: GitHub работает, ответ ИИ требует дополнительной проверки.'
        else:
            print('server_ai_probe: grounded_text_answer_ok')
            notice = 'Проверка первого запуска с GitHub. Ниже ответ на контрольный вопрос об остановке в 10 м после перехода.\n\n' + result
        from pddbot.formatting import html_chunks
        for chunk in html_chunks(notice):
            await bot.send_message(chat_id=config['ALLOWED_USER_ID'], text=chunk, parse_mode='HTML')
        print('server_telegram_probe: delivered_to_owner')
        result = await engine.answer(state, SUGGESTIONS['qs_traps'], contextual=True)
        for chunk in html_chunks('Проверка кнопки «Типичные ошибки» с GitHub.\n\n' + result):
            await bot.send_message(chat_id=config['ALLOWED_USER_ID'], text=chunk, parse_mode='HTML')
        print('server_followup_probe: typical_errors_delivered_to_owner')
    except UserError as exc:
        print('server_ai_probe: controlled_failure reason=' + str(exc))
        await bot.send_message(chat_id=config['ALLOWED_USER_ID'], text=
            'Проверка первого запуска: Telegram с GitHub доступен. Бесплатный ИИ сейчас не завершил контрольный ответ; запуск бота продолжается.')
        print('server_telegram_probe: delivered_status_to_owner')
    except Exception as exc:
        print('server_probe_failed type=' + type(exc).__name__)
        raise SystemExit(1) from None
    finally:
        await engine.close()
        await bot.session.close()


if __name__ == '__main__':
    asyncio.run(main())
