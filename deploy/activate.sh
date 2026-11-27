#!/bin/sh
# Atomic release selection after validation. Must explicitly confirm the old poller is stopped.
set -eu
if [ "$(id -u)" -ne 0 ]; then echo 'Run as root.' >&2; exit 1; fi
if [ "${LOCAL_POLLER_STOPPED:-}" != 'yes' ]; then
    echo 'Stop the local bot, then set LOCAL_POLLER_STOPPED=yes.' >&2
    exit 1
fi
if [ "$#" -ne 1 ]; then echo 'Usage: activate.sh /opt/pddbot/releases/<version>' >&2; exit 1; fi
release=$(CDPATH= cd -- "$1" && pwd -P)
case "$release" in /opt/pddbot/releases/*) ;; *) echo 'Invalid release path.' >&2; exit 1 ;; esac
if [ ! -x "$release/.venv/bin/python" ] || [ ! -f "$release/bot.py" ]; then
    echo 'Prepare the release with deploy/install.sh first.' >&2; exit 1
fi
"$release/.venv/bin/python" "$release/tools/check_connections.py" --env-file /etc/pddbot.env
systemctl stop pddbot.service
previous=$(readlink -f /opt/pddbot/current 2>/dev/null || true)
if [ -n "$previous" ] && [ "$previous" != "$release" ]; then
    ln -sfn "$previous" /opt/pddbot/previous
fi
ln -sfn "$release" /opt/pddbot/current.next
mv -Tf /opt/pddbot/current.next /opt/pddbot/current
systemctl enable pddbot.service
systemctl reset-failed pddbot.service
systemctl start pddbot.service
echo 'Process requested. Confirm active status, logs, Telegram response and restart recovery before accepting deployment.'
