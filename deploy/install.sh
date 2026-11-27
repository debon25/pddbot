#!/bin/sh
# Debian 12, root. Prepare a release; never starts polling by itself.
set -eu
if [ "$(id -u)" -ne 0 ]; then
    echo 'Run as root on the selected server.' >&2
    exit 1
fi
release=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)
case "$release" in
    /opt/pddbot/releases/*) ;;
    *) echo 'Unpack the release under /opt/pddbot/releases/<version> first.' >&2; exit 1 ;;
esac
if [ ! -f /etc/debian_version ]; then
    echo 'This installer targets Debian 12.' >&2
    exit 1
fi
case "$(cat /etc/debian_version)" in
    12*) ;;
    *) echo 'Choose Debian 12 for this tested Python 3.11 environment.' >&2; exit 1 ;;
esac
apt-get update
apt-get install -y python3 python3-venv ca-certificates
if ! id pddbot >/dev/null 2>&1; then
    useradd --system --home-dir /var/lib/pddbot --shell /usr/sbin/nologin pddbot
fi
install -d -m 0750 -o pddbot -g pddbot /var/lib/pddbot
python3 -m venv "$release/.venv"
"$release/.venv/bin/python" -m pip install --disable-pip-version-check -r "$release/requirements.lock"
"$release/.venv/bin/python" -m pip check
"$release/.venv/bin/python" -m unittest discover -s "$release/tests" -q
install -m 0644 "$release/deploy/pddbot.service" /etc/systemd/system/pddbot.service
if [ ! -e /etc/pddbot.env ]; then
    install -m 0600 "$release/.env.example" /etc/pddbot.env
fi
chown -R root:root "$release"
chmod -R go-w "$release"
systemctl daemon-reload
echo 'Release prepared. Fill /etc/pddbot.env securely; no polling process has been started.'
