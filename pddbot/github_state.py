"""GitHub Release stores authenticated ciphertext, keeping the previous snapshot."""
import hashlib
import logging
from pathlib import Path
import re
import time
import uuid
import aiohttp
from .checkpoint import StateError, MAX_BYTES

log = logging.getLogger(__name__)


class GitHubState:
    TAG = 'pddbot-state'

    def __init__(self, repo, token, store, session=None):
        if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repo) or not token:
            raise StateError('Нужны GITHUB_REPOSITORY и временный GITHUB_TOKEN.')
        self.repo, self.token, self.store = repo, token, store
        self.session = session
        self.owns_session = session is None
        self.last_digest = None

    async def http(self):
        if self.session is None:
            self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=25), headers={
                'Authorization': 'Bearer ' + self.token, 'Accept': 'application/vnd.github+json',
                'X-GitHub-Api-Version': '2022-11-28', 'User-Agent': 'pddbot-state'})
        return self.session

    async def close(self):
        if self.session and self.owns_session:
            await self.session.close()

    async def release(self, create=False):
        session = await self.http()
        async with session.get(f'https://api.github.com/repos/{self.repo}/releases/tags/{self.TAG}') as response:
            if response.status == 200:
                return await response.json()
            if response.status != 404:
                raise StateError(f'GitHub state metadata failed: HTTP {response.status}')
        if not create:
            return None
        async with session.post(f'https://api.github.com/repos/{self.repo}/releases', json={
                'tag_name': self.TAG, 'name': 'Encrypted bot state', 'prerelease': True,
                'body': 'Authenticated encrypted snapshots. No plain text history or user media.'}) as response:
            if response.status != 201:
                raise StateError(f'GitHub state initialization failed: HTTP {response.status}')
            return await response.json()

    @staticmethod
    def assets(release):
        return sorted((a for a in (release or {}).get('assets', []) if
                      re.fullmatch(r'state-\d{20}-[a-f0-9]{12}\.enc', a['name'])),
                      key=lambda a: a['name'], reverse=True)

    async def restore(self):
        release = await self.release()
        assets = self.assets(release)
        if not assets:
            if self.store.path.exists():
                self.store.load()
            return
        latest = assets[0]
        if latest['size'] > MAX_BYTES:
            raise StateError('Remote snapshot too large; overwrite stopped.')
        session = await self.http()
        async with session.get(f'https://api.github.com/repos/{self.repo}/releases/assets/{latest["id"]}',
                               headers={'Accept': 'application/octet-stream'}) as response:
            if response.status != 200:
                raise StateError(f'GitHub state download failed: HTTP {response.status}')
            chunks = bytearray()
            async for chunk in response.content.iter_chunked(65536):
                chunks.extend(chunk)
                if len(chunks) > MAX_BYTES:
                    raise StateError('Remote snapshot exceeds size limit.')
            data = bytes(chunks)
        remote = self.store.decode(data)  # fail closed: never replace a bad restore with empty memory
        if self.store.path.exists():
            local = self.store.decode(self.store.path.read_bytes())
            if local['sequence'] > remote['sequence']:
                self.store.load()
                return
        self.store.write_bytes(data)
        self.store.load()
        self.last_digest = hashlib.sha256(data).digest()
        log.info('state_restored sequence=%d bytes=%d', remote['sequence'], len(data))

    async def publish(self):
        if not self.store.path.exists():
            return
        data = self.store.path.read_bytes()
        payload = self.store.decode(data)
        digest = hashlib.sha256(data).digest()
        if digest == self.last_digest:
            return
        release = await self.release(create=True)
        assets = self.assets(release)
        if assets:
            highest = int(assets[0]['name'].split('-')[1])
            if highest > payload['sequence']:
                raise StateError('Remote state is newer; overwrite stopped.')
        name = f'state-{payload["sequence"]:020d}-{uuid.uuid4().hex[:12]}.enc'
        session = await self.http()
        # Upload a new asset first. Never delete the last good snapshot before success.
        async with session.post(f'https://uploads.github.com/repos/{self.repo}/releases/{release["id"]}/assets',
                params={'name': name}, data=data, headers={'Content-Type': 'application/octet-stream'}) as response:
            if response.status != 201:
                raise StateError(f'GitHub state upload failed: HTTP {response.status}')
            asset = await response.json()
        if asset.get('size') != len(data):
            raise StateError('Snapshot upload size mismatch; previous state retained.')
        reported = asset.get('digest')
        if reported and reported != 'sha256:' + hashlib.sha256(data).hexdigest():
            raise StateError('Snapshot digest mismatch; previous state retained.')
        self.last_digest = digest
        # Keep the new snapshot and two older ones. Cleanup failure does not lose state.
        for old in assets[2:]:
            try:
                async with session.delete(f'https://api.github.com/repos/{self.repo}/releases/assets/{old["id"]}') as response:
                    if response.status != 204:
                        log.warning('old_snapshot_cleanup_failed code=%d', response.status)
            except aiohttp.ClientError:
                log.warning('old_snapshot_cleanup_network_error')
        log.info('state_uploaded sequence=%d bytes=%d', payload['sequence'], len(data))

    async def next_shift(self, workflow, ref):
        if not re.fullmatch(r'[A-Za-z0-9_.-]+\.ya?ml', workflow):
            raise StateError('Invalid workflow filename')
        session = await self.http()
        async with session.post(f'https://api.github.com/repos/{self.repo}/actions/workflows/{workflow}/dispatches',
                                json={'ref': ref}) as response:
            if response.status != 204:
                raise StateError(f'Next shift dispatch failed: HTTP {response.status}')
