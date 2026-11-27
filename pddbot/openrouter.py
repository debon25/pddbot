"""Free-only OpenRouter transport, using the same grounding checks as Gemini."""
import asyncio
import base64
import json
import logging
import time
from types import SimpleNamespace as NS
import aiohttp
from google.genai import types as gt
from .ai import Engine, SYSTEM, TOOLS, Answer, UserError

log = logging.getLogger(__name__)
DEFAULT_MODELS = ('nvidia/nemotron-3.5-super-vl:free', 'google/gemma-4-31b-it:free')


def strict_answer_schema():
    schema = Answer.model_json_schema()
    def visit(value):
        if isinstance(value, dict):
            value.pop('default', None)
            if 'properties' in value:
                value['required'] = list(value['properties'])
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
    visit(schema)
    return schema


class OpenRouterEngine(Engine):
    provider = 'openrouter'

    def __init__(self, key, model, rules, *, fallback=None, session=None, **kwargs):
        models = list(dict.fromkeys([model, *(fallback or [])]))
        if not key or not all(m.endswith(':free') for m in models):
            raise ValueError('OpenRouter requires a key and explicit :free models.')
        super().__init__('', model, rules, client=NS(aio=NS(aclose=None)), **kwargs)
        self.models, self.key = models, key
        self.session = session
        self.owns_session = session is None
        self.model_cooldowns = {}
        self.schema_models = {DEFAULT_MODELS[0]}

    async def http(self):
        if self.session is None:
            self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=55))
        return self.session

    async def close(self):
        if self.session is not None and self.owns_session:
            await self.session.close()

    async def preflight(self):
        session = await self.http()
        async with session.get('https://openrouter.ai/api/v1/models') as response:
            if response.status != 200:
                raise UserError('Не удалось проверить бесплатные модели OpenRouter.')
            catalog = {m['id']: m for m in (await response.json()).get('data', [])}
        for name in self.models:
            model = catalog.get(name)
            pricing = (model or {}).get('pricing', {})
            if not model or any(float(pricing.get(k, 1)) != 0 for k in ('prompt', 'completion')):
                raise UserError('Настроенная модель отсутствует в бесплатном каталоге OpenRouter.')
            if 'image' not in model.get('architecture', {}).get('input_modalities', []):
                raise UserError('Настроенная модель не принимает изображения.')
            if 'tools' not in model.get('supported_parameters', []):
                raise UserError('Настроенная модель не поддерживает инструменты проверки ПДД.')
            if 'response_format' not in model.get('supported_parameters', []):
                raise UserError('Настроенная модель не поддерживает нужный формат ответов.')
            if 'structured_outputs' in model.get('supported_parameters', []):
                self.schema_models.add(name)
            else:
                self.schema_models.discard(name)

    @staticmethod
    def messages(contents):
        messages = [{'role': 'system', 'content': SYSTEM}]
        for content in contents:
            text_parts, calls, tool_results = [], [], []
            for part in content.parts or []:
                if part.thought:
                    continue
                if part.text:
                    text_parts.append({'type': 'text', 'text': part.text})
                if part.inline_data:
                    if not part.inline_data.mime_type.startswith('image/'):
                        raise UserError('Для этой модели голос сначала нужно распознать локально.')
                    data = base64.b64encode(part.inline_data.data).decode('ascii')
                    text_parts.append({'type': 'image_url', 'image_url': {
                        'url': f'data:{part.inline_data.mime_type};base64,{data}'}})
                if part.function_call:
                    call = part.function_call
                    calls.append({'id': call.id, 'type': 'function', 'function': {
                        'name': call.name, 'arguments': json.dumps(call.args or {}, ensure_ascii=False)}})
                if part.function_response:
                    result = part.function_response
                    tool_results.append({'role': 'tool', 'tool_call_id': result.id,
                                         'content': json.dumps(result.response, ensure_ascii=False)})
            if text_parts or calls:
                message = {'role': 'assistant' if content.role == 'model' else 'user',
                           'content': text_parts or None}
                if calls:
                    message['tool_calls'] = calls
                messages.append(message)
            messages.extend(tool_results)
        return messages

    async def generate(self, contents, *, final=False):
        candidates = [m for m in [self.model, *self.models] if
                      self.model_cooldowns.get(m, 0) <= time.monotonic()]
        candidates = list(dict.fromkeys(candidates))[:2]
        if not candidates:
            raise UserError('Бесплатные модели временно недоступны. Повторите позже.')
        session = await self.http()
        for model in candidates:
            payload = {'model': model, 'messages': self.messages(contents), 'temperature': 0.2,
                       'max_tokens': 5000, 'reasoning': {'enabled': True, 'max_tokens': 1024},
                       'provider': {'max_price': {'prompt': 0, 'completion': 0, 'request': 0}}}
            # Retrieval must remain able to emit tool calls; enforce the answer
            # schema only when finalizing or repairing an early malformed answer.
            if final:
                payload['response_format'] = {'type': 'json_schema', 'json_schema': {
                    'name': 'pdd_answer', 'strict': True, 'schema': strict_answer_schema()}} if model in self.schema_models else {'type': 'json_object'}
            else:
                payload['tools'] = [{'type': 'function', 'function': {
                    'name': t.name, 'description': t.description,
                    'parameters': t.parameters_json_schema}} for t in TOOLS.function_declarations]
            try:
                async with session.post('https://openrouter.ai/api/v1/chat/completions',
                        headers={'Authorization': 'Bearer ' + self.key}, json=payload) as response:
                    status = response.status
                    data = await response.json()
            except (aiohttp.ClientError, ValueError, TimeoutError) as exc:
                log.warning('openrouter_network_error type=%s', type(exc).__name__)
                continue
            code = (data.get('error') or {}).get('code', status)
            if status >= 400 or data.get('error'):
                log.warning('openrouter_request_failed model=%s code=%s', model, code)
                if code in (429, 500, 502, 503, 504):
                    self.model_cooldowns[model] = time.monotonic() + 65
                    continue
                if code in (401, 403):
                    raise UserError('OpenRouter отклонил доступ. Нужна проверка ключа и настроек.')
                if code == 402:
                    raise UserError('Бесплатный запрос отклонён. Автоматическая оплата отключена.')
                if code == 404:
                    self.model_cooldowns[model] = time.monotonic() + 86400
                    continue
                raise UserError('Сервис ответов не смог обработать запрос. Попробуйте позже.')
            # All requests explicitly reject paid routing. Also check returned usage.
            if float((data.get('usage') or {}).get('cost') or 0) != 0:
                self.enabled = False
                raise UserError('Сервис сообщил ненулевую стоимость. Дальнейшие обращения отключены.')
            choice = (data.get('choices') or [{}])[0]
            message = choice.get('message') or {}
            parts = []
            if isinstance(message.get('content'), str):
                parts.append(gt.Part.from_text(text=message['content']))
            for index, call in enumerate(message.get('tool_calls') or []):
                try:
                    args = json.loads(call['function']['arguments'])
                    if not isinstance(args, dict):
                        raise ValueError()
                    parts.append(gt.Part(function_call=gt.FunctionCall(
                        id=call.get('id') or f'call_{index}', name=call['function']['name'], args=args)))
                except (KeyError, TypeError, ValueError):
                    raise UserError('Модель вернула некорректное обращение к базе. Повторите вопрос.') from None
            self.model = model
            return NS(candidates=[NS(content=gt.Content(role='model', parts=parts))])
        raise UserError('Бесплатные модели перегружены или достигнут лимит. Повторите позже.')
