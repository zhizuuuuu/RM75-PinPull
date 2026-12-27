#!/usr/bin/env python3
"""Remove only the explicitly authorized, accepted RM75 step-20 pilot checkpoint."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


ROOT = Path('/root/autodl-tmp/pi_real')
TARGET = ROOT / 'checkpoints/pi05_rm75_pilot/rm75_four_tasks_gpucheck_20261128/20'
OUTPUT = ROOT / 'outputs/rm75_gpu_acceptance_20261128'
EXPECTED = {'model.safetensors', 'optimizer.pt', 'metadata.pt', 'assets/rm75/norm_stats.json'}


def fingerprint(path):
    value = path.stat()
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', help='Execute the user-authorized cleanup after all checks')
    args = parser.parse_args()
    with (ROOT / 'outputs/rm75_gpu_acceptance.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt_path = OUTPUT / 'cleanup_receipt.json'
        if receipt_path.exists():
            raise FileExistsError('A cleanup receipt already exists; inspect it instead of repeating deletion')
        summary = json.loads((OUTPUT / 'acceptance_summary.json').read_text())
        inventory = json.loads((OUTPUT / 'final_inventory.json').read_text())
        assert summary['status'] == 'passed'
        assert summary['pilot']['completed_steps'] == 20
        assert summary['resume']['completed_step'] == 21
        assert summary['four_task_inference']['all_passed'] is True
        assert inventory['checkpoint'] == str(TARGET) and TARGET.resolve() == TARGET
        assert TARGET.is_dir() and not TARGET.is_symlink()
        assert set(inventory['files']) == EXPECTED
        entries = list(TARGET.rglob('*'))
        assert not any(path.is_symlink() for path in entries)
        assert {path.relative_to(TARGET).as_posix() for path in entries if path.is_file()} == EXPECTED
        assert {path.relative_to(TARGET).as_posix() for path in entries if path.is_dir()} == {'assets', 'assets/rm75'}
        gpu_processes = subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'], text=True).strip()
        assert not gpu_processes, 'GPU work is active; do not remove a checkpoint in use'
        protected = [ROOT / 'models/pi05_base/params/manifest.ocdbt',
                     ROOT / 'models/pi05_base_pytorch/model.safetensors',
                     ROOT / 'assets/pi05_rm75_multitask/rm75/norm_stats.json',
                     TARGET.parent / 'rm75_recipe.json']
        protected += [ROOT / 'data/rm75_lerobot' / task / 'meta/info.json'
                      for task in ('pull_out_ld', 'pull_out_lu', 'pull_out_rd', 'pull_out_ru')]
        protected_before = {str(path): fingerprint(path) for path in protected}
        snapshots = {}
        for name in sorted(EXPECTED):
            path = TARGET / name
            before = fingerprint(path)
            assert before[2] == inventory['files'][name]['bytes'], name
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                while block := stream.read(4 * 1024 * 1024):
                    digest.update(block)
            assert fingerprint(path) == before, name
            assert digest.hexdigest() == inventory['files'][name]['sha256'], name
            snapshots[name] = before
        if not args.execute:
            print(json.dumps({'status': 'verified_only', 'target': str(TARGET), 'bytes': inventory['total_bytes']}))
            return
        free_before = shutil.disk_usage(ROOT).free
        report = {'status': 'deleting', 'target': str(TARGET),
                  'authorization': 'User explicitly requested deletion after successful pilot acceptance',
                  'files': inventory['files'], 'logical_bytes': inventory['total_bytes'],
                  'sha256_checked_immediately_before_deletion': True, 'deleted_files': [],
                  'started_at_utc': datetime.now(timezone.utc).isoformat(), 'free_before_bytes': free_before}
        def save():
            temporary = receipt_path.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(report, indent=2) + '\n')
            temporary.replace(receipt_path)
        save()
        try:
            for name in sorted(EXPECTED):
                path = TARGET / name
                assert not path.is_symlink() and fingerprint(path) == snapshots[name], name
                path.unlink()
                report['deleted_files'].append(name)
                save()
            for directory in (TARGET / 'assets/rm75', TARGET / 'assets', TARGET):
                directory.rmdir()
            assert not TARGET.exists()
            assert {str(path): fingerprint(path) for path in protected} == protected_before
            free_after = shutil.disk_usage(ROOT).free
            report.update(status='complete', completed_at_utc=datetime.now(timezone.utc).isoformat(),
                          target_absent=True, protected_files_unchanged=True,
                          free_after_bytes=free_after, free_increase_bytes=free_after-free_before)
            save()
            print(json.dumps(report, indent=2))
        except BaseException as exc:
            report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
            save()
            raise


if __name__ == '__main__':
    main()
