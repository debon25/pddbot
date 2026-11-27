"""Scan tracked/staged blobs without printing possible secret values."""
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args])


def scan(staged=False):
    secrets = []
    env = ROOT / '.env'
    if env.exists():
        for line in env.read_text(encoding='utf-8-sig').splitlines():
            if '=' not in line:
                continue
            key, value = line.split('=', 1)
            value = value.strip().strip('\"\'')
            if ('KEY' in key or 'TOKEN' in key) and len(value) > 8:
                secrets.append(value.encode())
    patterns = [rb'\b\d{6,}:[A-Za-z0-9_-]{25,}', rb'AIza[A-Za-z0-9_-]{25,}',
                rb'-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----', rb'sk-or-v1-[a-f0-9]{40,}']
    names = git('diff', '--cached', '--name-only', '--diff-filter=ACMR', '-z') if staged else git('ls-files', '-z')
    bad = []
    for name in names.split(b'\0'):
        if not name:
            continue
        path = name.decode('utf-8')
        if Path(path).name.startswith('.env') and Path(path).name != '.env.example':
            bad.append(path)
            continue
        content = git('show', ':' + path) if staged else (ROOT / path).read_bytes()
        if any(secret in content for secret in secrets) or any(re.search(pattern, content) for pattern in patterns):
            bad.append(path)
    if bad:
        print('Secret scan failed in files: ' + ', '.join(bad))
        return 1
    print('Secret scan passed; values are not displayed.')
    return 0


if __name__ == '__main__':
    raise SystemExit(scan('--staged' in sys.argv))
