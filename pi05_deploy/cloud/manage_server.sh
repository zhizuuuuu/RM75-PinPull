#!/usr/bin/env bash
# Manage only a process created by this entry point. No robot commands are sent.
set -euo pipefail
PI05_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PI05_PYTHON="${PI05_PYTHON:-/root/autodl-tmp/conda/envs/pi_real/bin/python}"
exec "$PI05_PYTHON" - "$PI05_SCRIPT_DIR" "$@" <<'PY'
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

script_dir = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(script_dir.parent))
from shared.checkpoints import CHECKPOINTS, DEFAULT_STEP, selected_checkpoint

p = argparse.ArgumentParser(description='Start, inspect, or stop the managed AutoDL pi0.5 server.')
p.add_argument('command', choices=('start', 'status', 'stop'))
p.add_argument('--project-root', type=Path, default=Path('/root/autodl-tmp/pi_real'))
p.add_argument('--checkpoint-step', type=int, choices=tuple(CHECKPOINTS), default=DEFAULT_STEP)
p.add_argument('--checkpoint', type=Path, help='Override the directory only, keeping the selected identity')
p.add_argument('--runtime-dir', type=Path, default=script_dir.parent / 'runtime/cloud')
p.add_argument('--port', type=int)
p.add_argument('--warmup-observation', type=Path)
args = p.parse_args(sys.argv[2:])
runtime = args.runtime_dir.resolve()
runtime.mkdir(parents=True, exist_ok=True)
pid_path = runtime / 'process.json'
ready_path = runtime / 'ready.json'

def read_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}

def proc_identity(pid):
    try:
        root = Path('/proc') / str(pid)
        # comm may contain spaces or parentheses, so split after its final ')'.
        stat = (root / 'stat').read_text().rsplit(')', 1)[1].split()
        if stat[0] == 'Z':
            return None
        return {'start_ticks': int(stat[19]),
                'argv': (root / 'cmdline').read_bytes().decode().strip('\0').split('\0')}
    except (OSError, ValueError, IndexError):
        return None

def open_pidfd(pid):
    # Some x86-64 Linux Conda builds expose signal.pidfd_send_signal but
    # omit os.pidfd_open. Retain a kernel process descriptor in both cases.
    if not hasattr(signal, "pidfd_send_signal"):
        raise SystemExit("pidfd signalling unavailable. No signal sent.")
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    if (sys.platform != "linux" or os.uname().machine != "x86_64"
            or sys.maxsize != 2**63 - 1):
        raise SystemExit("pidfd_open unavailable on this platform. No signal sent.")
    import ctypes
    import re
    header = Path("/usr/include/x86_64-linux-gnu/asm/unistd_64.h")
    if not header.is_file() or not re.search(
            r"^#define[ \t]+__NR_pidfd_open[ \t]+434[ \t]*$", header.read_text(), re.M):
        raise SystemExit("Cannot verify local pidfd_open syscall number. No signal sent.")
    syscall = ctypes.CDLL(None, use_errno=True).syscall
    syscall.restype = ctypes.c_long
    fd = syscall(ctypes.c_long(434), ctypes.c_int(pid), ctypes.c_uint(0))
    if fd < 0:
        err = ctypes.get_errno()
        raise SystemExit("pidfd_open failed. No signal sent. " + os.strerror(err))
    return fd

def is_owned(record):
    pid = record.get('pid')
    if type(pid) is not int or pid <= 1:
        return False
    identity = proc_identity(pid)
    if not identity or identity['start_ticks'] != record.get('start_ticks'):
        return False
    argv = identity['argv']
    script = str(script_dir / 'serve_pi05.py')
    try:
        token = argv[argv.index('--instance-id') + 1]
    except (ValueError, IndexError):
        return False
    return script in argv and token == record.get('instance_id') and record.get('script') == script

def write_json(path, value):
    temp = path.with_name('.' + path.name + '.' + str(os.getpid()) + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(temp, path)

with (runtime / 'manager.lock').open('a+') as lock:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    record = read_json(pid_path)
    owned = is_owned(record)
    if args.command == 'status':
        ready = read_json(ready_path)
        same = ready.get('instance_id') == record.get('instance_id')
        state = ready.get('status', 'starting') if owned and same else ('starting' if owned else 'not_running')
        print(json.dumps({'status': state, 'running': owned, 'process': record,
                          'server': ready if same else {}, 'log': str(runtime / 'server.log')},
                         ensure_ascii=False, indent=2))
    elif args.command == 'stop':
        if not owned:
            print('No matching managed pi0.5 server is running; no signal sent.')
            raise SystemExit(0)
        descriptor = open_pidfd(record['pid'])
        try:
            if not is_owned(record):
                raise SystemExit('Process identity changed; no signal sent.')
            signal.pidfd_send_signal(descriptor, signal.SIGTERM)
        finally:
            os.close(descriptor)
        deadline = time.monotonic() + 15
        while is_owned(record) and time.monotonic() < deadline:
            time.sleep(0.2)
        if is_owned(record):
            raise SystemExit('SIGTERM sent, but shutdown is still pending. Inspect server.log; no forced kill was sent.')
        ready = read_json(ready_path)
        if ready.get('instance_id') == record.get('instance_id') and ready.get('status') != 'stopped':
            write_json(ready_path, {**ready, 'status': 'stopped', 'stopped_by_manager': True,
                                   'stopped_at_utc': datetime.now(timezone.utc).isoformat()})
        print('Managed pi0.5 server stopped.')
    else:
        if owned:
            raise SystemExit('Managed pi0.5 server is already running; inspect status before starting another.')
        if args.port is None or not 1 <= args.port <= 65535 or args.warmup_observation is None:
            p.error('start requires --port 1..65535 and --warmup-observation <recorded.npz>')
        observation = args.warmup_observation.resolve(strict=True)
        project = args.project_root.resolve(strict=True)
        selected = selected_checkpoint(args.checkpoint_step)
        checkpoint = (args.checkpoint or selected.path_in(project)).resolve(strict=True)
        instance = uuid.uuid4().hex
        script = script_dir / 'serve_pi05.py'
        command = [sys.executable, '-u', str(script), '--project-root', str(project),
                   '--checkpoint', str(checkpoint), '--port', str(args.port),
                   '--checkpoint-step', str(selected.step),
                   '--warmup-observation', str(observation), '--runtime-dir', str(runtime),
                   '--instance-id', instance]
        environment = os.environ.copy()
        environment.setdefault('JAX_PLATFORMS', 'cpu')
        with (runtime / 'server.log').open('ab', buffering=0) as logfile:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=logfile, stderr=subprocess.STDOUT,
                                       cwd=project, env=environment, start_new_session=True, close_fds=True)
        # /proc exists immediately for a live child. Wait briefly only for an
        # early launch error; readiness is reported separately, never assumed.
        time.sleep(0.1)
        identity = proc_identity(process.pid)
        if process.poll() is not None or identity is None:
            raise SystemExit('Server exited during launch; inspect ' + str(runtime / 'server.log'))
        record = {'pid': process.pid, 'start_ticks': identity['start_ticks'], 'instance_id': instance,
                  'script': str(script), 'started_at_utc': datetime.now(timezone.utc).isoformat(),
                  'project_root': str(project), 'checkpoint': str(checkpoint), 'port': args.port,
                  'checkpoint_step': selected.step}
        write_json(pid_path, record)
        print(json.dumps({'status': 'starting', 'process': record, 'log': str(runtime / 'server.log'),
                          'note': 'Detached from SSH. Check status until server.status is ready.'},
                         ensure_ascii=False, indent=2))
PY
