#!/usr/bin/env bash
# Run in WSL. Windows pi05_client can use its localhost forwarding.
# Pin to the configured project destination. No key copy, credential
# changes, device connection or automatic model acceptance.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --check ) ]]; then
    echo 'Usage: bash scripts/start_tunnel_wsl.sh [--check]' >&2
    exit 2
fi
python3 -B - <<'PY'
import json, subprocess
from pathlib import Path
cfg = json.loads(Path('configs/deployment.json').read_text(encoding='utf-8'))
cloud = cfg['cloud']
resolved = subprocess.check_output(['ssh', '-G', 'autodl'], text=True,
                                   stdin=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
settings = dict(line.split(' ', 1) for line in resolved.splitlines() if ' ' in line)
for key, expected in [('hostname', cloud['host']), ('port', str(cloud['ssh_port'])), ('user', cloud['user'])]:
    if settings.get(key) != expected:
        raise SystemExit('WSL autodl alias and deployment.json disagree on ' + key)
if cloud['local_port'] != 8000 or cloud['remote_port'] != 8000 or cfg['policy']['uri'] != 'ws://127.0.0.1:8000':
    raise SystemExit('Unexpected inference endpoint. Check deployment.json.')
print('WSL autodl SSH port', cloud['ssh_port'], '  127.0.0.1:8000 -> remote 127.0.0.1:8000')
PY
if [[ ${1:-} == --check ]]; then exit 0; fi
echo 'Keep this terminal open during use. Ctrl+C closes this forwarding session.'
exec ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8 \
         -o ExitOnForwardFailure=yes -o ForwardAgent=no -o ControlMaster=no -o ControlPath=none \
         -NT -L 127.0.0.1:8000:127.0.0.1:8000 autodl
