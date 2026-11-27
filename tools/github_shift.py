"""One finite development/pilot shift. The workflow serializes all shifts."""
import asyncio
import logging
import os
from pathlib import Path
import signal
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pddbot.app import settings, SecretFormatter, InstanceLock, ROOT, ConfigurationError
from pddbot.checkpoint import StateStore, StateError
from pddbot.github_state import GitHubState

log = logging.getLogger('pddbot.shift')


async def run():
    config = settings()
    handler = logging.StreamHandler()
    handler.setFormatter(SecretFormatter([config['TG_TOKEN'], config['OPENROUTER_API_KEY'], config['STATE_KEY'],
                                         os.getenv('GITHUB_TOKEN')]))
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
    lock = InstanceLock(ROOT / '.runtime' / 'shift.lock')
    store = StateStore(config['STATE_FILE'], config['STATE_KEY'], config['ALLOWED_USER_ID'])
    remote = GitHubState(os.environ['GITHUB_REPOSITORY'], os.environ['GITHUB_TOKEN'], store)
    stopping = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(signum, stopping.set)
        except NotImplementedError:
            pass
    child = None
    stop_wait = asyncio.create_task(stopping.wait())
    try:
        await remote.restore()
        deadline = time.monotonic() + (config['MAX_RUN_SECONDS'] or 19800)
        crashes = 0
        code = 1
        verify_restart = os.getenv('PDD_VERIFY_RESTART') == 'true'
        while not stopping.is_set() and deadline - time.monotonic() > 5:
            child_env = {k: v for k, v in os.environ.items() if k not in
                         ('GITHUB_TOKEN', 'GH_TOKEN', 'ACTIONS_RUNTIME_TOKEN', 'ACTIONS_ID_TOKEN_REQUEST_TOKEN')}
            child_env['MAX_RUN_SECONDS'] = str(max(1, int(deadline - time.monotonic())))
            child_env['PDD_STATE_PATH'] = str(config['STATE_FILE'])
            child = await asyncio.create_subprocess_exec(sys.executable, '-u', str(ROOT / 'bot.py'),
                                                         cwd=ROOT, env=child_env)
            log.info('worker_started pid=%d', child.pid)
            started = time.monotonic()
            wait = asyncio.create_task(child.wait())
            while not wait.done():
                done, _ = await asyncio.wait([wait, stop_wait], timeout=30, return_when=asyncio.FIRST_COMPLETED)
                if stopping.is_set() and child.returncode is None:
                    if os.name == 'nt':
                        child.terminate()
                    else:
                        child.send_signal(signal.SIGINT)
                    await wait
                if verify_restart and child.returncode is None and time.monotonic() - started >= 45:
                    # Explicit, one-time acceptance check selected on manual dispatch.
                    verify_restart = False
                    log.warning('restart_probe: terminating child pid=%d once', child.pid)
                    child.kill()
                try:
                    await remote.publish()
                except (StateError, OSError) as exc:
                    log.warning('checkpoint_sync_failed type=%s', type(exc).__name__)
                except Exception as exc:
                    log.warning('checkpoint_network_failed type=%s', type(exc).__name__)
            code = wait.result()
            if code in (0, 78) or stopping.is_set():
                break
            crashes += 1
            log.warning('process_crashed code=%d restart=%d/5', code, crashes)
            if crashes >= 5:
                break
            await asyncio.sleep(min(3 * (2 ** (crashes - 1)), 60))
        # Do not dispatch a new worker until the final snapshot is uploaded.
        for attempt in range(3):
            try:
                await remote.publish()
                break
            except Exception as exc:
                log.warning('final_sync_failed type=%s attempt=%d', type(exc).__name__, attempt + 1)
                if attempt == 2:
                    return 1
                await asyncio.sleep(3)
        if code == 0 and not stopping.is_set():
            await remote.next_shift('pddbot.yml', os.getenv('GITHUB_REF_NAME', 'main'))
            log.info('next_shift_requested')
        return code
    finally:
        stop_wait.cancel()
        await asyncio.gather(stop_wait, return_exceptions=True)
        if child and child.returncode is None:
            child.terminate()
            await child.wait()
        await remote.close()
        lock.close()


if __name__ == '__main__':
    try:
        raise SystemExit(asyncio.run(run()))
    except (StateError, KeyError, ValueError, ConfigurationError) as exc:
        print('GitHub shift configuration/state error: ' + type(exc).__name__)
        raise SystemExit(78)
    except Exception as exc:
        print('GitHub shift failed: ' + type(exc).__name__)
        raise SystemExit(1)
