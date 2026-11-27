"""Append a local state key without displaying it. Existing tokens remain untouched."""
from pathlib import Path
import base64
import secrets

path = Path(__file__).resolve().parents[1] / '.env'
text = path.read_text(encoding='utf-8-sig') if path.exists() else ''
keys = {line.split('=', 1)[0].strip() for line in text.splitlines() if '=' in line}
add = []
if 'STATE_KEY' not in keys:
    add.append('STATE_KEY=' + base64.urlsafe_b64encode(secrets.token_bytes(32)).decode())
if 'AI_PROVIDER' not in keys:
    add.append('AI_PROVIDER=openrouter')
if add:
    with path.open('a', encoding='utf-8', newline='\n') as stream:
        stream.write('\n' + '\n'.join(add) + '\n')
print('Local state configuration prepared. Secret values are not displayed.')
