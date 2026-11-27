"""Local rules with section-aware, complete point retrieval."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import re
import snowballstemmer
from rank_bm25 import BM25Okapi

# Plain-text export lost superscripts. Match both the raw number and definition,
# never reinterpret the genuine 2.61 (parking). Original corpus stays unchanged.
# Editorial restoration and evidence are recorded in docs/RULES_SOURCE.md.
RESTORED = {
    ('pdd', '2.61', 'велосипедный переезд'): '2.6^1',
    ('pdd', '2.211', 'зона с'): '2.21^1',
    ('pdd', '2.221', 'комбинированное'): '2.22^1',
    ('pdd', '2.401', 'оставление'): '2.40^1',
    ('pdd', '2.601', 'средство персональной'): '2.60^1',
    ('pdd', '2.681', 'транспортная развязка'): '2.68^1',
    ('pdd', '2.771', 'шасси'): '2.77^1',
    ('pdd', '2.772', 'электромобиль'): '2.77^2',
    ('pdd', '571', 'При въезде'): '57^1',
    ('pdd', '1481', 'Движение велосипедистов'): '148^1',
    ('pdd', '1561', 'Водителю средства'): '156^1',
    ('pdd', '1562', 'Водителю средства'): '156^2',
    ('pdd', '2071', 'При участии'): '207^1',
    ('appendix_4', '471', 'Временный номерной'): '47^1',
}


def normalize(text: str) -> str:
    return ' '.join(text.replace('ё', 'е').lower().split())


@dataclass(frozen=True)
class Rule:
    section: str
    number: str
    chapter: str
    text: str

    @property
    def key(self):
        return f'{self.section}:{self.number}'

    @property
    def label(self):
        section = {'pdd': 'ПДД', 'decree': 'Указ'}.get(
            self.section, self.section.replace('appendix_', 'Приложение '))
        display = self.number.replace('^1', '¹').replace('^2', '²')
        return f'{section}, пункт {display}'


class RulesUnavailable(RuntimeError):
    pass


class Rules:
    def __init__(self, path: Path):
        try:
            raw = path.read_text(encoding='utf-8-sig')
        except (OSError, UnicodeError) as exc:
            raise RulesUnavailable('База ПДД недоступна; ответы отключены.') from exc
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        self.records = []
        section, chapter, current, lines = 'decree', '', None, []

        def flush():
            nonlocal current, lines
            if current:
                self.records.append(Rule(section, current, chapter, '\n'.join(lines).strip()))
            current, lines = None, []

        for line in raw.splitlines():
            if re.match(r'^ПРАВИЛА\s*$', line):
                flush()
                section, chapter = 'pdd', ''
            match = re.match(r'^Приложение\s+(\d+)\s*$', line, re.I)
            if match:
                flush()
                section, chapter = f'appendix_{match[1]}', ''
            match = re.match(r'^ГЛАВА\s+(\d+)', line)
            if match:
                flush()
                chapter = match[1]
            match = re.match(r'^(\d+(?:\.\d+)*)\.\s+', line)
            if match:
                flush()
                current = match[1]
                definition = line[match.end():]
                for (scope, raw_number, prefix), canonical in RESTORED.items():
                    if scope == section and current == raw_number and definition.startswith(prefix):
                        current = canonical
                        line = canonical + line[len(raw_number):]
                        break
            if current:
                lines.append(line)
        flush()
        self.by_key = {r.key: r for r in self.records}
        if len(self.by_key) != len(self.records):
            from collections import Counter
            duplicates = [k for k, n in Counter(r.key for r in self.records).items() if n > 1]
            raise RulesUnavailable('Повторяющиеся номера в одном разделе базы: ' + ', '.join(duplicates))
        if 'pdd:143.17' not in self.by_key or 'pdd:194' not in self.by_key:
            raise RulesUnavailable('База ПДД неполна; ответы отключены.')
        self.stemmer = snowballstemmer.stemmer('russian')
        self.index = BM25Okapi([self.tokens(r.text) for r in self.records])

    def tokens(self, text):
        return self.stemmer.stemWords(re.findall(r'[а-яёa-z0-9]+', text.lower()))

    def point_records(self, number: str, section: str = 'pdd') -> list[Rule]:
        number = str(number).strip().rstrip('.')
        number = number.replace('¹', '^1').replace('²', '^2')
        if not re.fullmatch(r'\d+(?:\.\d+)*(?:\^[12])?', number):
            return []
        # A reference occurring in another rule never counts as its definition.
        return [r for r in self.records if r.section == section and
                (r.number == number or r.number.startswith(number + '.'))]

    def point(self, number: str, section: str = 'pdd') -> str:
        return '\n\n'.join(r.text for r in self.point_records(number, section))

    def parent_context(self, rule: Rule) -> list[str]:
        numbers = rule.number.split('.')
        result = []
        for length in range(1, len(numbers)):
            parent = self.by_key.get(rule.section + ':' + '.'.join(numbers[:length]))
            if parent:
                result.append(parent.text)
        return result

    def search(self, query: str, limit: int = 5) -> list[Rule]:
        tokens = self.tokens(query)
        if not tokens:
            return []
        scores = self.index.get_scores(tokens)
        return [self.records[i] for i in sorted(range(len(scores)),
                key=lambda i: scores[i], reverse=True)[:limit] if scores[i] > 0]
