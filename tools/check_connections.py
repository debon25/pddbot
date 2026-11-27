"""Free metadata checks only: no generation, polling, webhook mutations or messages."""
import asyncio
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aiogram import Bot
from pddbot.app import settings, telegram_session
from pddbot.rules import Rules
from dotenv import load_dotenv


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--env-file', type=Path)
    args = parser.parse_args()
    if args.env_file:
        load_dotenv(args.env_file, override=False)
    config = settings()
    rules = Rules(Path(__file__).resolve().parents[1] / 'pdd_rb.txt')
    print('Configuration/database valid; rules=' + str(len(rules.records)) + '; provider=' + config['AI_PROVIDER'])
    bot = Bot(config['TG_TOKEN'], session=telegram_session())
    engine = None
    try:
        async with asyncio.timeout(45):
            await bot.get_me()
            info = await bot.get_webhook_info()
            print('Telegram: token valid; webhook set=' + str(bool(info.url)))
            if info.url:
                print('Existing webhook must be reviewed before polling.')
                return 1
            if config['AI_PROVIDER'] == 'openrouter':
                from pddbot.openrouter import OpenRouterEngine
                engine = OpenRouterEngine(config['OPENROUTER_API_KEY'], config['OPENROUTER_MODEL'], rules,
                    fallback=[config['OPENROUTER_FALLBACK']] if config['OPENROUTER_FALLBACK'] else [], enabled=False)
                await engine.preflight()
                session = await engine.http()
                async with session.get('https://openrouter.ai/api/v1/key',
                        headers={'Authorization': 'Bearer ' + config['OPENROUTER_API_KEY']}) as response:
                    if response.status != 200:
                        print('OpenRouter key metadata: HTTP ' + str(response.status))
                        return 1
                    data = (await response.json()).get('data', {})
                print('OpenRouter: free image/tool models verified; key valid; free_tier=' + str(data.get('is_free_tier')))
            else:
                from google import genai
                from google.genai import types as gt
                client = genai.Client(api_key=config['GEMINI_API_KEY'], http_options=gt.HttpOptions(timeout=15000))
                try:
                    model = await client.aio.models.get(model=config['GEMINI_MODEL'])
                    print('Gemini model metadata: ' + str(model.name))
                finally:
                    await client.aio.aclose()
            print('No generation, polling or messages requested. Free capacity is not guaranteed.')
    except Exception as exc:
        print('Connection check failed: ' + type(exc).__name__)
        return 1
    finally:
        await bot.session.close()
        if engine:
            await engine.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main()))
