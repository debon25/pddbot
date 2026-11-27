"""Split escaped Telegram HTML, retaining spoilers at every boundary."""
from html import escape
from html.parser import HTMLParser
import re
import textwrap


def utf16len(text):
    return len(text.encode('utf-16-le')) // 2


class Splitter(HTMLParser):
    def __init__(self, limit):
        super().__init__(convert_charrefs=True)
        self.limit, self.stack, self.chunks, self.current, self.size = limit, [], [], '', 0

    def finish_chunk(self):
        if self.size:
            self.chunks.append(self.current + ''.join(f'</{t}>' for t, _ in reversed(self.stack)))
        self.current = ''.join(opening for _, opening in self.stack)
        self.size = 0

    def handle_starttag(self, tag, attrs):
        if tag in ('b', 'i', 'tg-spoiler', 'blockquote'):
            opening = '<blockquote expandable>' if tag == 'blockquote' and any(k == 'expandable' for k, _ in attrs) else f'<{tag}>'
            self.stack.append((tag, opening))
            self.current += opening

    def handle_endtag(self, tag):
        # Malformed markup must never prematurely close a spoiler.
        if self.stack and self.stack[-1][0] == tag:
            self.stack.pop()
            self.current += f'</{tag}>'

    def handle_data(self, data):
        for char in data:
            length = utf16len(char)
            if self.size + length > self.limit:
                self.finish_chunk()
            self.current += escape(char, quote=False)
            self.size += length


def html_chunks(text: str, limit=3800) -> list[str]:
    parser = Splitter(limit)
    parser.feed(text)
    parser.close()
    parser.finish_chunk()
    return parser.chunks


def readable_explanation(text):
    """Keep every word, separating long model paragraphs at sentence/word boundaries."""
    paragraphs = []
    for line in text.splitlines():
        line = re.sub(r'^\s*(?:[-•*]\s+|[1-9][.)]\s+)', '', line).strip()
        if not line:
            continue
        current = ''
        for sentence in re.split(r'(?<=[.!?])\s+(?=[А-ЯЁA-Z«])', line):
            if current and len(current) + len(sentence) + 1 > 180:
                paragraphs.extend(textwrap.wrap(current, width=240, break_long_words=False, break_on_hyphens=False))
                current = ''
            current = (current + ' ' + sentence).strip()
        if current:
            paragraphs.extend(textwrap.wrap(current, width=240, break_long_words=False, break_on_hyphens=False))
    return '\n\n'.join(f'{index}. {paragraph}' for index, paragraph in enumerate(paragraphs, 1))


def render_answer(result: dict, citations: list, source_status: str) -> str:
    esc = lambda value: escape(str(value), quote=False)
    parts = []
    if result.get('question'):
        parts.append('<b>Учебный вопрос, созданный ИИ:</b> ' + esc(result['question']))
    if result.get('options'):
        parts.append('\n'.join(f'{i}. {esc(v)}' for i, v in enumerate(result['options'], 1)))
    if result.get('uncertain'):
        parts.append('<b>Нужно уточнение</b>\n' + esc(readable_explanation(result['explanation'])))
    else:
        answer = esc(result['answer'])
        if result.get('question'):
            answer = '<tg-spoiler>' + answer + '</tg-spoiler>'
        parts.append('<b>Ответ</b>\n' + answer)
        parts.append('<b>Разбор</b>\n' + esc(readable_explanation(result['explanation'])))
    quotes = []
    for citation, rule in citations:
        context = '\n'.join(citation.get('context', []))
        quotes.append(esc(rule.label) + '\n' + (esc(context) + '\n' if context else '') + esc(citation['quote']))
    if quotes:
        parts.append('<b>Основание по ПДД</b>\n<blockquote expandable>' + '\n\n'.join(quotes) + '</blockquote>')
    parts.append('<i>' + esc(source_status) + '</i>')
    if result.get('observation'):
        parts.append('<b>Распознано — проверьте</b>\n<blockquote>' + esc(result['observation']) + '</blockquote>')
    return '\n\n'.join(parts)
