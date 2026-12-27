#!/usr/bin/env python3
"""Run one bounded acceptance command and persist its log and resource observations."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import time


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True)
    parser.add_argument('--root', type=Path, default=Path('/root/autodl-tmp/pi_real'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command or Path(args.stage).name != args.stage or args.stage in ('.', '..'):
        parser.error('A safe stage name and command after -- are required')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / f'{args.stage}.json'
    log_path = args.output_dir / f'{args.stage}.log'
    if report_path.exists() or log_path.exists():
        raise FileExistsError('Use a new stage name; existing results are preserved')
    report = {'stage': args.stage, 'command': command, 'started_at': now(), 'state': 'starting',
              'gpu_sampled_peak_used_MiB': 0, 'resource_poll_seconds': 2,
              'gpu_peak_scope': 'nvidia-smi sampled device usage; not exact allocator peak'}
    def save():
        temporary = report_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(report, indent=2) + '\n')
        temporary.replace(report_path)
    with (args.root / 'outputs/rm75_gpu_acceptance.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save()
        start = time.monotonic()
        try:
            with log_path.open('w') as log:
                process = subprocess.Popen(command, cwd=args.root, stdout=log, stderr=subprocess.STDOUT)
                report.update(state='running', pid=process.pid)
                save()
                while process.poll() is None:
                    usage = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                                           capture_output=True, text=True, timeout=10)
                    if usage.returncode == 0:
                        observed = [int(line.strip()) for line in usage.stdout.splitlines() if line.strip()]
                        report['gpu_sampled_peak_used_MiB'] = max([report['gpu_sampled_peak_used_MiB'], *observed])
                    report['elapsed_seconds'] = round(time.monotonic() - start, 2)
                    save()
                    time.sleep(2)
            report.update(state='passed' if process.returncode == 0 else 'failed', exit_code=process.returncode,
                          completed_at=now(), elapsed_seconds=round(time.monotonic() - start, 2))
            save()
            print(json.dumps(report, indent=2))
            return process.returncode
        except BaseException as exc:
            if 'process' in locals() and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            report.update(state='failed', error=f'{type(exc).__name__}: {exc}', completed_at=now())
            save()
            raise


if __name__ == '__main__':
    raise SystemExit(main())
