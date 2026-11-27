"""Split escaped Telegram HTML, retaining spoilers at every boundary."""
from html import escape
from html.parser import HTMLParser


def utf16len(text):
    return len(text.encode('utf-16-le')) // 2


class Splitter(HTMLParser):
    def __init__(self, limit):
        super().__init__(convert_charrefs=True)
        self.limit, self.stack, self.chunks, self.current, self.size = limit, [], [], '', 0

    def finish_chunk(self):
        if self.size:
            self.chunks.append(self.current + ''.join(f'</{t}>' for t in reversed(self.stack)))
        self.current = ''.join(f'<{t}>' for t in self.stack)
        self.size = 0

    def handle_starttag(self, tag, attrs):
        if tag in ('b', 'i', 'tg-spoiler'):
            self.stack.append(tag)
            self.current += f'<{tag}>'

    def handle_endtag(self, tag):
        # Malformed markup must never prematurely close a spoiler.
        if self.stack and self.stack[-1] == tag:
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


def render_answer(result: dict, citations: list, source_status: str) -> str:
    esc = lambda value: escape(str(value), quote=False)
    parts = []
    if result.get('observation'):
        parts.append('<b>Распознано:</b> ' + esc(result['observation']))
    if result.get('question'):
        parts.append('<b>Учебный вопрос, созданный ИИ:</b> ' + esc(result['question']))
    if result.get('options'):
        parts.append('\n'.join(f'{i}. {esc(v)}' for i, v in enumerate(result['options'], 1)))
    if result.get('uncertain'):
        parts.append('<b>Нужно уточнение:</b> ' + esc(result['explanation']))
    else:
        parts.append('<b>Ответ:</b> <tg-spoiler>' + esc(result['answer']) + '</tg-spoiler>')
        parts.append('<b>Объяснение:</b> ' + esc(result['explanation']))
    for citation, rule in citations:
        context = '\n'.join(citation.get('context', []))
        parts.append('<b>' + esc(rule.label) + ':</b> ' +
                     (esc(context) + '\n' if context else '') + '<i>' + esc(citation['quote']) + '</i>')
    parts.append('<i>' + esc(source_status) + '</i>')
    return '\n\n'.join(parts)
